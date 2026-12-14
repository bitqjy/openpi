from types import SimpleNamespace

import numpy as np
import pytest

from openpi.training import data_loader
from openpi.training import tail_trim


def test_kept_anchors_trims_motionless_settle_tail_and_keeps_gripper_release():
    # 150 frames at 25 Hz (6.0 s):
    # - frames 0..99: active arm motion (0.02 rad/frame)
    # - frame 95 -> 96: final gripper open release (channel 7 jumps 0.0 -> 1.0)
    # - frames 100..149: 2.0 s motionless settle_quality tail
    actions = np.zeros((150, 16), dtype=np.float32)
    t = np.minimum(np.arange(150, dtype=np.float32), 100.0)
    actions[:, 0] = 0.02 * t
    actions[96:, 7] = 1.0

    cfg = tail_trim.TailTrimConfig(
        enabled=True,
        arm_indices=(0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14),
        gripper_indices=(7, 15),
        gripper_change_threshold=0.02,
        gripper_margin_frames=9,
        max_trim_seconds=2.2,
    )
    keep, capped = tail_trim.kept_anchors(actions, cfg, action_horizon=50, fps=25.0)
    # full unpadded anchors = 150 - 50 + 1 = 101.
    # arm_active_end = 100 -> 100 - 50 + 2 = 52; gripper change at 95 -> 95 + 2 + 9 = 106 -> clamped to full = 101.
    assert keep == 101
    assert not capped

    # If gripper release happened earlier (frame 40), motionless 2s tail drops anchors past active chunk end.
    actions_early_release = np.zeros((150, 16), dtype=np.float32)
    actions_early_release[:, 0] = 0.02 * np.minimum(np.arange(150, dtype=np.float32), 80.0)
    actions_early_release[40:, 7] = 1.0
    keep2, capped2 = tail_trim.kept_anchors(actions_early_release, cfg, action_horizon=50, fps=25.0)
    # full = 101, floor = 101 - round(2.2 * 25) = 46; arm_active_end ~= 80 -> 80 - 50 + 2 = 32, gripper -> 51 => 51!
    assert 46 <= keep2 < 101
    assert not capped2


def test_tail_trimmed_and_repeated_episodes_composition():
    raw_items = [{"frame": i} for i in range(20)]

    class DummyLeRobot:
        episode_data_index = {"from": np.array([0, 10]), "to": np.array([10, 20])}

        def __len__(self):
            return len(raw_items)

        def __getitem__(self, idx):
            return raw_items[idx]

    ds = DummyLeRobot()
    keep = np.array([6, 4], dtype=np.int64)

    trimmed = tail_trim.TailTrimmedDataset(ds, np.array([0, 10]), np.array([10, 10]), keep)
    assert len(trimmed) == 10
    assert [trimmed[i]["frame"] for i in range(len(trimmed))] == [0, 1, 2, 3, 4, 5, 10, 11, 12, 13]
    with pytest.raises(IndexError):
        _ = trimmed[10]

    repeated = data_loader.RepeatedEpisodesDataset(ds, repeats=(2, 3), keep=keep)
    assert len(repeated) == 6 * 2 + 4 * 3
    assert [repeated[i]["frame"] for i in range(len(repeated))] == (
        [0, 1, 2, 3, 4, 5] * 2 + [10, 11, 12, 13] * 3
    )
