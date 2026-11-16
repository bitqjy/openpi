import numpy as np
import pytest

from openpi.models import model as _model
from openpi.policies import kitchen_bci_policy


def _sample(fine_task_index: int, frames_to_stage_end: int) -> dict:
    return {
        "task_index": np.int64(0),
        "fine_task_index": np.int64(fine_task_index),
        "frames_to_stage_end": np.int64(frames_to_stage_end),
        "action": np.arange(10, dtype=np.float32)[:, None].repeat(16, axis=1),
    }


def test_fine_instruction_holds_the_chunk_at_the_stage_end():
    transform = kitchen_bci_policy.InstructionGranularity({0: "coarse", 1: "fine"}, fine_probability=1.0)
    result = transform(_sample(1, 3))
    assert result["prompt"] == "fine"
    np.testing.assert_array_equal(result["action"][:, 0], [0, 1, 2, 2, 2, 2, 2, 2, 2, 2])


def test_coarse_instruction_keeps_the_chunk_across_stages():
    transform = kitchen_bci_policy.InstructionGranularity({0: "coarse", 1: "fine"}, fine_probability=0.0)
    result = transform(_sample(1, 3))
    assert result["prompt"] == "coarse"
    np.testing.assert_array_equal(result["action"][:, 0], np.arange(10))


def test_single_stage_tasks_always_use_their_instruction():
    transform = kitchen_bci_policy.InstructionGranularity({0: "only"}, fine_probability=1.0)
    result = transform(_sample(0, 2))
    assert result["prompt"] == "only"
    np.testing.assert_array_equal(result["action"][:, 0], np.arange(10))


def test_stage_end_must_be_positive():
    transform = kitchen_bci_policy.InstructionGranularity({0: "a", 1: "b"}, fine_probability=1.0)
    with pytest.raises(ValueError):
        transform(_sample(1, 0))


def test_inputs_map_three_cameras_and_outputs_keep_sixteen_dims():
    example = kitchen_bci_policy.make_kitchen_bci_example()
    inputs = kitchen_bci_policy.KitchenBCIInputs(model_type=_model.ModelType.PI05)(example)
    assert set(inputs["image"]) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert all(inputs["image_mask"].values())
    outputs = kitchen_bci_policy.KitchenBCIOutputs()({"actions": np.zeros((50, 32))})
    assert outputs["actions"].shape == (50, 16)
