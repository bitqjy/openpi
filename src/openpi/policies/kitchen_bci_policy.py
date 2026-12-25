"""FR3/UMI bimanual kitchen policy inputs/outputs (BCI project, MuJoCo simulation).

Dataset: LeRobot v2.1 built by ``examples/kitchen_bci/build_lerobot.py``.

* ``observation.state`` (16): left 7 joints [rad], left gripper width [m],
  right 7 joints [rad], right gripper width [m] (measured).
* ``action`` (16): absolute joint targets [rad] with gripper opening ratios
  (0 closed, 1 open) in the same order. Gripper channels never use deltas
  because state and action grippers have different units.
* ``observation.images.camera1/2/3``: 224x224 global (letterboxed), left wrist
  and right wrist cameras -> ``base_0_rgb`` / ``left_wrist_0_rgb`` /
  ``right_wrist_0_rgb``.
* Every frame stores its episode (coarse) instruction ``task_index``, its
  current stage (fine) instruction ``fine_task_index`` and
  ``frames_to_stage_end`` (frames left in that stage, including this one).
"""

import dataclasses
import random

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

# Model image slot -> dataset camera name.
CAMERAS = {"base_0_rgb": "camera1", "left_wrist_0_rgb": "camera2", "right_wrist_0_rgb": "camera3"}
STATE_DIM = ACTION_DIM = 16


def make_kitchen_bci_example() -> dict:
    """Creates a random input example for the kitchen policy."""
    return {
        "observation/state": np.random.rand(STATE_DIM).astype(np.float32),
        **{
            f"observation/images/{camera}": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8)
            for camera in CAMERAS.values()
        },
        "prompt": "Place the apple directly on the serving tray.",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class KitchenBCIInputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (STATE_DIM,):
            raise ValueError(f"Expected {STATE_DIM}-D kitchen state, got {state.shape}")
        images = {name: _parse_image(data[f"observation/images/{camera}"]) for name, camera in CAMERAS.items()}
        inputs = {
            "state": state,
            "image": images,
            "image_mask": {name: np.True_ for name in images},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class KitchenBCIOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ACTION_DIM])}


BRIDGE_FORMATS: tuple[str, ...] = (
    "{coarse} Current step: {step}",
    "Overall goal: {coarse} Active stage: {step}",
    "Full plan: {coarse} Now execute: {step}",
    "Goal: {coarse} Current action: {step}",
)


def _hold_at_stage_end(actions: np.ndarray, remaining: int) -> np.ndarray:
    if remaining < 1:
        raise ValueError("frames_to_stage_end must be >= 1")
    out = np.array(actions, copy=True)
    if remaining < len(out):
        out[remaining:] = out[remaining - 1]
    return out


def _is_motionless_internal_tail(actions: np.ndarray, remaining: int, *, eps: float = 1e-4) -> bool:
    """True when an internal stage's remaining prefix is pure settle dwell before later motion.

    Supervising such anchors with ``_hold_at_stage_end`` turns a cross-stage settle window into
    an all-static freeze chunk; skipping hold supervision there prevents early stage-1 stopping.
    """
    arr = np.asarray(actions)
    if remaining >= len(arr) or remaining < 1:
        return False
    prefix_still = remaining == 1 or float(np.max(np.abs(np.diff(arr[:remaining], axis=0)))) < eps
    if not prefix_still:
        return False
    future_moves = float(np.max(np.abs(arr[remaining:] - arr[remaining - 1]))) >= eps
    return future_moves


@dataclasses.dataclass(frozen=True)
class InstructionGranularity(transforms.DataTransformFn):
    """Train-time hierarchical prompt & paraphrase mixing on raw LeRobot samples.

    Supports both:
    1. Legacy v1 2-level datasets (``task_index``, ``fine_task_index``, ``frames_to_stage_end``):
       with probability ``fine_probability`` (when ``fine != coarse``), uses the stage prompt
       and holds actions after ``frames_to_stage_end``; otherwise uses the coarse prompt.
    2. v2 4-view hierarchical datasets (adding ``seq_coarse_task_index``, ``atomic_task_index``,
       ``frames_to_atomic_end``, ``rem_subgoal_task_index``, ``rem_atomic_task_index`` and
       optional ``task_variants`` in ``meta/kitchen_bci.json``):
       - Coarse view (``coarse_weight``, default 50%): splits ``canonical_coarse_share`` (default
         50%) directly onto the exact canonical evaluation prompt ``tasks[task_index]`` so default
         eval prompts receive >=25% weight (vs 5.25% when buried inside 5 seq paraphrases), and the
         rest onto prefix-disambiguated ``seq_coarse`` + paraphrases; continuous cross-stage chunk.
       - Atomic/Subgoal view (``atomic_weight``, default 25%): primitive skill prompt holding
         cleanly at ``frames_to_atomic_end`` (plus ``subgoal_share_in_atomic`` on ``HEAT``
         holding at ``frames_to_stage_end`` when ``fine != atomic``). Pure motionless internal
         stage settle tails automatically fall through to continuous coarse supervision so the
         policy does not learn to freeze between stages.
       - Hierarchical bridge view (``bridge_weight``, default 15%): ``"<coarse> Current step: <atomic>"``
         aligning global task and active primitive representations with continuous actions.
       - Markov remaining-plan view (``remaining_weight``, default 10%): suffix prompt for the
         uncompleted remainder of the episode with continuous actions.
    """

    # LeRobot meta.tasks: task_index -> canonical instruction.
    tasks: dict[int, str]
    fine_probability: float = 0.5
    action_key: str = "action"
    # 4-view weights on v2 multi-stage episodes:
    coarse_weight: float = 0.50
    atomic_weight: float = 0.25
    bridge_weight: float = 0.15
    remaining_weight: float = 0.10
    subgoal_share_in_atomic: float = 0.20
    # Fraction of coarse-view draws pinned to exact canonical eval prompt `tasks[task_index]`.
    canonical_coarse_share: float = 0.50
    # Optional controlled paraphrases: task_index -> tuple of phrasings (index 0 canonical).
    task_variants: dict[int, tuple[str, ...]] | None = None
    paraphrase_probability: float = 0.75

    def _pick_prompt(self, task_id: int) -> str:
        variants = self.task_variants.get(task_id) if self.task_variants else None
        if not variants:
            return self.tasks[task_id]
        if len(variants) > 1 and self.paraphrase_probability > 0.0 and random.random() < self.paraphrase_probability:
            return variants[random.randrange(len(variants))]
        return variants[0]

    def _pick_coarse(self, coarse: int, seq_coarse: int) -> str:
        if self.canonical_coarse_share > 0.0 and random.random() < self.canonical_coarse_share:
            return self.tasks[coarse]
        return self._pick_prompt(seq_coarse)

    def __call__(self, data: dict) -> dict:
        coarse, fine = int(data["task_index"]), int(data["fine_task_index"])
        actions = data[self.action_key]

        # Legacy v1 2-column dataset compatibility.
        if "atomic_task_index" not in data:
            if fine != coarse and random.random() < self.fine_probability:
                held = _hold_at_stage_end(actions, int(data["frames_to_stage_end"]))
                return {**data, self.action_key: held, "prompt": self._pick_prompt(fine)}
            return {**data, "prompt": self._pick_prompt(coarse)}

        seq_coarse = int(data.get("seq_coarse_task_index", coarse))
        atomic = int(data["atomic_task_index"])

        # Single-stage atomic episodes (or explicit coarse-only override fine_probability <= 0).
        if (atomic == coarse and fine == coarse) or self.fine_probability <= 0.0:
            if self.canonical_coarse_share > 0.0 and random.random() < self.canonical_coarse_share:
                return {**data, "prompt": self.tasks[coarse]}
            return {**data, "prompt": self._pick_prompt(seq_coarse)}

        total_w = self.coarse_weight + self.atomic_weight + self.bridge_weight + self.remaining_weight
        if total_w <= 0.0:
            return {**data, "prompt": self._pick_coarse(coarse, seq_coarse)}

        # random is reseeded per DataLoader worker by torch, unlike numpy.
        draw = random.random() * total_w
        if draw < self.coarse_weight:
            return {**data, "prompt": self._pick_coarse(coarse, seq_coarse)}

        draw -= self.coarse_weight
        if draw < self.atomic_weight:
            if fine != atomic and fine != coarse and random.random() < self.subgoal_share_in_atomic:
                rem = int(data["frames_to_stage_end"])
                if not _is_motionless_internal_tail(actions, rem):
                    held = _hold_at_stage_end(actions, rem)
                    return {**data, self.action_key: held, "prompt": self._pick_prompt(fine)}
                return {**data, "prompt": self._pick_coarse(coarse, seq_coarse)}
            rem = int(data["frames_to_atomic_end"])
            if not _is_motionless_internal_tail(actions, rem):
                held = _hold_at_stage_end(actions, rem)
                return {**data, self.action_key: held, "prompt": self._pick_prompt(atomic)}
            return {**data, "prompt": self._pick_coarse(coarse, seq_coarse)}

        draw -= self.atomic_weight
        if draw < self.bridge_weight:
            coarse_text = self._pick_prompt(seq_coarse)
            step_text = self._pick_prompt(atomic)
            if self.task_variants and self.paraphrase_probability > 0.0 and random.random() < self.paraphrase_probability:
                fmt = BRIDGE_FORMATS[random.randrange(len(BRIDGE_FORMATS))]
            else:
                fmt = BRIDGE_FORMATS[0]
            return {**data, "prompt": fmt.format(coarse=coarse_text, step=step_text)}

        rem_sub = int(data.get("rem_subgoal_task_index", fine))
        rem_atom = int(data.get("rem_atomic_task_index", atomic))
        rem_id = rem_atom if random.random() < 0.5 else rem_sub
        return {**data, "prompt": self._pick_prompt(rem_id)}
