"""Compute exact full-dataset quantile norm_stats.json from parquet without decoding H.264 videos.

Matches `scripts/compute_norm_stats.py` semantics for `LeRobotKitchenBCIDataConfig`:
- Applies `tail_trim` per-episode anchor counts when enabled in the TrainConfig;
- Applies `episode_repeats` from `meta/kitchen_bci.json` when enabled;
- Applies `DeltaActions` to joint channels if `use_delta_joint_actions=True`;
- Feeds all kept states and action chunks (`action_horizon`) into `openpi.shared.normalize.RunningStats`
  and writes `<dataset>/norm_stats.json` via `openpi.shared.normalize.save`.
"""

import dataclasses
import json
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tyro

from openpi.shared import normalize
from openpi.training import config as _config
from openpi.training import tail_trim as _tail_trim


@dataclasses.dataclass
class Args:
    config_name: str = "pi05_kitchen_bci_v4_b300"
    repo_id: str | None = None


def _read_matrix(table: pa.Table, column_name: str) -> np.ndarray:
    col = table.column(column_name).combine_chunks()
    return col.flatten().to_numpy().reshape(len(col), -1).astype(np.float32, copy=False)


def main(args: Args) -> None:
    cfg = _config.get_config(args.config_name)
    data_factory = cfg.data
    if args.repo_id is not None:
        data_factory = dataclasses.replace(data_factory, repo_id=args.repo_id)
    data_cfg = data_factory.create(cfg.assets_dirs, cfg.model)
    if data_cfg.repo_id is None:
        raise ValueError("Data config has no repo_id")
    root = pathlib.Path(data_cfg.repo_id).resolve()
    info = json.loads((root / "meta" / "info.json").read_text())
    num_episodes = int(info["total_episodes"])
    chunk_size = int(info["chunks_size"])
    fps = float(info["fps"])
    horizon = int(cfg.model.action_horizon)
    repeats = list(data_cfg.episode_repeats) if data_cfg.episode_repeats is not None else [1] * num_episodes
    if len(repeats) != num_episodes:
        raise ValueError(f"episode_repeats length {len(repeats)} != total_episodes {num_episodes}")

    use_delta = bool(getattr(data_factory, "use_delta_joint_actions", False))
    delta_idx = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14], dtype=np.int64)

    state_stats = normalize.RunningStats()
    action_stats = normalize.RunningStats()
    total_anchors = 0
    total_raw_frames = 0
    offsets = np.arange(horizon, dtype=np.int64)[None, :]

    for ep in range(num_episodes):
        parquet = root / f"data/chunk-{ep // chunk_size:03d}/episode_{ep:06d}.parquet"
        table = pq.read_table(parquet, columns=["observation.state", "action"])
        state = _read_matrix(table, "observation.state")
        action = _read_matrix(table, "action")
        length = len(state)
        total_raw_frames += length
        if data_cfg.tail_trim is not None and data_cfg.tail_trim.enabled:
            keep, _ = _tail_trim.kept_anchors(action, data_cfg.tail_trim, horizon, fps)
        else:
            keep = length
        anchors = np.arange(keep, dtype=np.int64)[:, None]
        chunk_idx = np.minimum(anchors + offsets, length - 1)
        kept_state = state[:keep]
        action_chunks = action[chunk_idx]  # (keep, horizon, 16)
        if use_delta:
            action_chunks = action_chunks.copy()
            action_chunks[:, :, delta_idx] -= kept_state[:, None, delta_idx]

        rep = int(repeats[ep])
        total_anchors += keep * rep
        for _ in range(rep):
            state_stats.update(kept_state)
            action_stats.update(action_chunks)

        if (ep + 1) % 500 == 0 or (ep + 1) == num_episodes:
            print(
                json.dumps(
                    {
                        "episodes_processed": ep + 1,
                        "total_episodes": num_episodes,
                        "weighted_anchors": total_anchors,
                    }
                ),
                flush=True,
            )

    norm_stats = {
        "state": state_stats.get_statistics(),
        "actions": action_stats.get_statistics(),
    }
    normalize.save(root, norm_stats)
    print(
        json.dumps(
            {
                "output": str(root / "norm_stats.json"),
                "episodes": num_episodes,
                "raw_frames": total_raw_frames,
                "weighted_anchors": total_anchors,
                "state_dim": int(norm_stats["state"].mean.shape[0]),
                "action_dim": int(norm_stats["actions"].mean.shape[0]),
                "tail_trim_enabled": bool(data_cfg.tail_trim is not None and data_cfg.tail_trim.enabled),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
