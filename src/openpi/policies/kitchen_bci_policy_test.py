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


def _v2_sample(
    *,
    coarse: int = 0,
    seq_coarse: int = 1,
    fine: int = 2,
    frames_to_stage_end: int = 6,
    atomic: int = 3,
    frames_to_atomic_end: int = 2,
    rem_subgoal: int = 4,
    rem_atomic: int = 5,
) -> dict:
    return {
        "task_index": np.int64(coarse),
        "seq_coarse_task_index": np.int64(seq_coarse),
        "fine_task_index": np.int64(fine),
        "frames_to_stage_end": np.int64(frames_to_stage_end),
        "atomic_task_index": np.int64(atomic),
        "frames_to_atomic_end": np.int64(frames_to_atomic_end),
        "rem_subgoal_task_index": np.int64(rem_subgoal),
        "rem_atomic_task_index": np.int64(rem_atomic),
        "action": np.arange(10, dtype=np.float32)[:, None].repeat(16, axis=1),
    }


def test_v2_four_views_hold_only_on_atomic_or_subgoal():
    tasks = {
        0: "Wash apple. Heat burger. Deliver tray.",
        1: "First, wash apple. Then, heat burger. Finally, deliver tray.",
        2: "Heat the hamburger and place it on the serving tray.",
        3: "Open the microwave door.",
        4: "First, heat the hamburger and place it on the serving tray. Then, deliver tray.",
        5: "First, open the microwave door. Then, put burger in microwave.",
    }
    # Atomic-only weight -> holds at frames_to_atomic_end=2 (repeats action[1]).
    atomic_tf = kitchen_bci_policy.InstructionGranularity(
        tasks, coarse_weight=0.0, atomic_weight=1.0, bridge_weight=0.0, remaining_weight=0.0, subgoal_share_in_atomic=0.0
    )
    res_atomic = atomic_tf(_v2_sample())
    assert res_atomic["prompt"] == "Open the microwave door."
    np.testing.assert_array_equal(res_atomic["action"][:, 0], [0, 1, 1, 1, 1, 1, 1, 1, 1, 1])

    # Subgoal share=1.0 inside HEAT -> holds at frames_to_stage_end=6 (repeats action[5]).
    subgoal_tf = kitchen_bci_policy.InstructionGranularity(
        tasks, coarse_weight=0.0, atomic_weight=1.0, bridge_weight=0.0, remaining_weight=0.0, subgoal_share_in_atomic=1.0
    )
    res_subgoal = subgoal_tf(_v2_sample())
    assert res_subgoal["prompt"] == "Heat the hamburger and place it on the serving tray."
    np.testing.assert_array_equal(res_subgoal["action"][:, 0], [0, 1, 2, 3, 4, 5, 5, 5, 5, 5])

    # Bridge-only weight -> composes Task + Current step and keeps continuous cross-stage actions.
    bridge_tf = kitchen_bci_policy.InstructionGranularity(
        tasks, coarse_weight=0.0, atomic_weight=0.0, bridge_weight=1.0, remaining_weight=0.0
    )
    res_bridge = bridge_tf(_v2_sample())
    assert res_bridge["prompt"] == (
        "First, wash apple. Then, heat burger. Finally, deliver tray. Current step: Open the microwave door."
    )
    np.testing.assert_array_equal(res_bridge["action"][:, 0], np.arange(10))

    # Remaining-only weight -> picks Markov suffix prompt and keeps continuous cross-stage actions.
    rem_tf = kitchen_bci_policy.InstructionGranularity(
        tasks, coarse_weight=0.0, atomic_weight=0.0, bridge_weight=0.0, remaining_weight=1.0
    )
    res_rem = rem_tf(_v2_sample())
    assert res_rem["prompt"] in {tasks[4], tasks[5]}
    np.testing.assert_array_equal(res_rem["action"][:, 0], np.arange(10))


def test_v2_canonical_coarse_share_preserves_eval_prompt_budget():
    tasks = {
        0: "Place the apple directly on the serving tray. Then, deliver the serving tray to the user with both arms.",
        1: "First, place the apple directly on the serving tray. Then, deliver the serving tray to the user with both arms.",
        2: "Place the apple directly on the serving tray.",
        3: "Place the apple directly on the serving tray.",
        4: "First, deliver the serving tray to the user with both arms.",
        5: "Deliver the serving tray to the user with both arms.",
    }
    variants = {
        1: (
            tasks[1],
            "Multi-step task: first, put the apple straight onto the wooden serving tray.",
            "In sequence, first move the unwashed red apple.",
            "Complete all steps: first, pick up the apple.",
            tasks[0],
        )
    }
    tf = kitchen_bci_policy.InstructionGranularity(
        tasks,
        coarse_weight=1.0,
        atomic_weight=0.0,
        bridge_weight=0.0,
        remaining_weight=0.0,
        canonical_coarse_share=0.50,
        task_variants=variants,
        paraphrase_probability=0.75,
    )
    import random
    random.seed(0)
    prompts = [tf(_v2_sample())["prompt"] for _ in range(400)]
    canonical_rate = sum(p == tasks[0] for p in prompts) / len(prompts)
    # 50% pinned + 50% * (0.75 / 5) = 57.5% (well above the old 15% starvation).
    assert canonical_rate > 0.45


def test_v2_motionless_internal_stage_tail_falls_through_to_continuous_transition():
    tasks = {
        0: "Place apple. Then, deliver tray.",
        1: "First, place apple. Then, deliver tray.",
        2: "Place apple.",
        3: "Place apple.",
        4: "Deliver tray.",
        5: "Deliver tray.",
    }
    sample = _v2_sample(frames_to_atomic_end=3, frames_to_stage_end=3)
    # First 3 frames are pure post-release settle dwell (static), followed by active transition to stage 2.
    act = np.zeros((10, 16), dtype=np.float32)
    act[3:] = np.arange(1, 8, dtype=np.float32)[:, None]
    sample["action"] = act
    tf = kitchen_bci_policy.InstructionGranularity(
        tasks,
        coarse_weight=0.0,
        atomic_weight=1.0,
        bridge_weight=0.0,
        remaining_weight=0.0,
        canonical_coarse_share=1.0,
    )
    res = tf(sample)
    # Must NOT clamp action[3:] to 0; must fall through to continuous cross-stage coarse prompt.
    assert res["prompt"] == tasks[0]
    np.testing.assert_array_equal(res["action"][:, 0], act[:, 0])


def test_v2_paraphrase_sampling_and_single_stage_atomic():
    tasks = {0: "Open the microwave door."}
    variants = {0: ("Open the microwave door.", "Pull the microwave door open.", "Swing open the closed microwave door.")}
    tf = kitchen_bci_policy.InstructionGranularity(tasks, task_variants=variants, paraphrase_probability=1.0)
    sample = _v2_sample(coarse=0, seq_coarse=0, fine=0, atomic=0, rem_subgoal=0, rem_atomic=0)
    seen = {tf(sample)["prompt"] for _ in range(80)}
    assert len(seen) >= 2
    assert seen.issubset(set(variants[0]))
