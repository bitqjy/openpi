"""Adaptive per-episode exclusion of training anchors at episode ends.

LeRobot builds an action chunk by clamping indices to the episode, so the last
action_horizon - 1 anchors of every episode are trained on a repeated final action,
i.e. "stop". Expert planners also include a final settle window after releasing the
object. A model trained on those motionless tail anchors learns to stand still in
end-of-stage states that visually resemble the start state of the next stage.

When enabled, the first keep[e] anchors of episode e are sampled, where keep[e] is:
  - the anchors whose chunk ends by the arm's active end: the last frame whose
    commanded arm speed (median-filtered over `smooth_frames`) is at least
    `speed_ratio` times the episode's median speed;
  - extended to every anchor up to `gripper_margin_frames` after the final gripper
    command change, so the final release is supervised from every state leading to it;
  - never including an anchor whose chunk would need padding.
Only a suffix of each episode's anchors is dropped. Frames themselves are not
removed: they remain chunk targets for earlier anchors.
"""

import bisect
import concurrent.futures
import dataclasses
import itertools
import logging
from typing import SupportsIndex

import numpy as np
import pyarrow.parquet as pq
import torch


@dataclasses.dataclass(frozen=True)
class TailTrimConfig:
    # False = normal loading (every frame is an anchor); on the CLI: `--data.tail-trim.no-enabled`.
    enabled: bool = True
    # Arm active end = last frame whose smoothed commanded arm speed >= speed_ratio * episode median speed.
    speed_ratio: float = 0.5
    # Median-filter width (frames) applied to the per-frame arm speed.
    smooth_frames: int = 9
    # Arm joint positions in the 16-D kitchen action vector (left 0-6, right 8-14).
    arm_indices: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)
    # Gripper command channels in the 16-D kitchen action vector (left 7, right 15).
    gripper_indices: tuple[int, ...] = (7, 15)
    gripper_change_threshold: float = 0.02
    # Anchors up to this many frames after the final gripper command change are always kept.
    gripper_margin_frames: int = 9
    # Upper bound on the adaptive part of the trim, on top of the action_horizon - 1 padded anchors.
    max_trim_seconds: float = 2.2


def _median_filter(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or len(x) < width:
        return x
    padded = np.pad(x, width // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, width), axis=-1)


def arm_active_end(actions: np.ndarray, config: TailTrimConfig) -> int:
    """Index of the last frame of the commanded arm motion's active part."""
    if len(actions) < 2:
        return len(actions) - 1
    arm = actions[:, list(config.arm_indices)]
    speed = _median_filter(np.abs(np.diff(arm, axis=0)).max(axis=1), config.smooth_frames)
    # The absolute floor matters when most of an episode is static: a zero median would
    # otherwise make every still frame count as "active".
    threshold = max(config.speed_ratio * float(np.median(speed)), 1e-6)
    active = np.flatnonzero(speed > threshold)
    return int(active[-1]) + 1 if len(active) else len(actions) - 1


def last_gripper_change(actions: np.ndarray, config: TailTrimConfig) -> int | None:
    """Frame t of the final gripper command change (between frames t and t + 1)."""
    if not config.gripper_indices:
        return None
    gripper = actions[:, list(config.gripper_indices)]
    changes = np.flatnonzero(np.abs(np.diff(gripper, axis=0)).max(axis=1) > config.gripper_change_threshold)
    return int(changes[-1]) if len(changes) else None


def kept_anchors(actions: np.ndarray, config: TailTrimConfig, action_horizon: int, fps: float) -> tuple[int, bool]:
    """Number of leading anchors to sample, and whether the max_trim_seconds cap applied."""
    full = len(actions) - action_horizon + 1  # anchors whose chunk needs no padding
    keep = arm_active_end(actions, config) - action_horizon + 2
    change = last_gripper_change(actions, config)
    if change is not None:
        keep = max(keep, change + 2 + config.gripper_margin_frames)
    keep = min(keep, full)
    floor = full - round(config.max_trim_seconds * fps)
    return int(max(1, keep, floor)), floor > keep


class TailTrimmedDataset(torch.utils.data.Dataset):
    """Exposes only the first keep[e] anchors of every episode e, in the original order.

    The lookup uses plain Python ints, not numpy arrays: this object is pickled into every
    DataLoader worker, and ints cannot alias a buffer that the worker does not own.
    """

    def __init__(self, dataset, episode_from: np.ndarray, episode_lengths: np.ndarray, keep: np.ndarray):
        self._dataset = dataset
        self.episode_from = np.asarray(episode_from, dtype=np.int64)
        self.episode_lengths = np.asarray(episode_lengths, dtype=np.int64)
        self.keep = np.asarray(keep, dtype=np.int64)
        self._episode_from = [int(x) for x in self.episode_from]
        self._keep = [int(x) for x in self.keep]
        self._offsets = [0, *itertools.accumulate(self._keep)]

    def __len__(self) -> int:
        return self._offsets[-1]

    def source_index(self, index: SupportsIndex) -> int:
        i = index.__index__()
        if not 0 <= i < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self._offsets, i) - 1
        source = self._episode_from[episode] + i - self._offsets[episode]
        if not 0 <= source < len(self._dataset):
            raise RuntimeError(
                f"tail_trim mapped anchor {i} to {source}, outside the dataset (len {len(self._dataset)}); "
                f"episode {episode}, episode_from {self._episode_from[episode]}, offset {self._offsets[episode]}, "
                f"{len(self._keep)} episodes, {len(self)} anchors"
            )
        return source

    def __getitem__(self, index: SupportsIndex):
        return self._dataset[self.source_index(index)]


def compute_kept_anchors(
    lerobot_dataset, config: TailTrimConfig, action_horizon: int, action_key: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (starts, lengths, keep) per episode by scanning the parquet action column."""
    meta = lerobot_dataset.meta
    episodes = list(lerobot_dataset.episodes) if lerobot_dataset.episodes is not None else list(meta.episodes)
    starts = lerobot_dataset.episode_data_index["from"].numpy()
    lengths = lerobot_dataset.episode_data_index["to"].numpy() - starts
    if len(episodes) != len(starts):
        raise ValueError(f"{len(episodes)} episodes but {len(starts)} index ranges")

    def load(episode: int) -> np.ndarray:
        column = pq.read_table(lerobot_dataset.root / meta.get_data_file_path(episode), columns=[action_key])
        column = column.column(action_key).combine_chunks()
        return column.flatten().to_numpy().reshape(len(column), -1)

    keep = np.zeros(len(episodes), dtype=np.int64)
    capped = 0
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        for k, actions in enumerate(pool.map(load, episodes)):
            if len(actions) != lengths[k]:
                raise ValueError(f"episode {episodes[k]}: {len(actions)} rows, index says {lengths[k]}")
            keep[k], was_capped = kept_anchors(actions, config, action_horizon, meta.fps)
            capped += was_capped
    removed_s = (lengths - keep) / meta.fps
    logging.info(
        "Tail trim: kept %d of %d anchors (%.2f%% removed) over %d episodes; removed per episode "
        "p50 %.2f s, p90 %.2f s, max %.2f s; %d episodes hit the max_trim_seconds cap",
        keep.sum(),
        lengths.sum(),
        100 * (1 - keep.sum() / lengths.sum()),
        len(episodes),
        np.percentile(removed_s, 50),
        np.percentile(removed_s, 90),
        removed_s.max(),
        capped,
    )
    return starts, lengths, keep


def trim_lerobot_dataset(
    dataset, lerobot_dataset, config: TailTrimConfig, action_horizon: int, action_key: str
) -> TailTrimmedDataset:
    """Wrap `dataset` (indexed like `lerobot_dataset`) so only the kept anchors are sampled."""
    starts, lengths, keep = compute_kept_anchors(lerobot_dataset, config, action_horizon, action_key)
    return TailTrimmedDataset(dataset, starts, lengths, keep)
