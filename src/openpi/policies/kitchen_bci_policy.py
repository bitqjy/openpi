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


@dataclasses.dataclass(frozen=True)
class InstructionGranularity(transforms.DataTransformFn):
    """Train-time coarse/fine instruction mixing on raw LeRobot samples.

    With probability ``fine_probability`` (only where the stage instruction differs
    from the episode instruction) the prompt is the current stage's fine instruction
    and actions past the end of that stage repeat the stage's last action. This is
    what a stage exported as its own episode would give (LeRobot pads past an
    episode end by repeating its last frame): after a fine instruction the policy
    holds and waits for the next one. Otherwise the coarse instruction is used and
    the action chunk continues across stage boundaries.
    """

    # LeRobot meta.tasks: task_index -> instruction.
    tasks: dict
    fine_probability: float = 0.5
    action_key: str = "action"

    def __call__(self, data: dict) -> dict:
        coarse, fine = int(data["task_index"]), int(data["fine_task_index"])
        actions = data[self.action_key]
        # random is reseeded per DataLoader worker by torch, unlike numpy.
        if fine != coarse and random.random() < self.fine_probability:
            remaining = int(data["frames_to_stage_end"])
            if remaining < 1:
                raise ValueError("frames_to_stage_end must be >= 1")
            actions = np.array(actions, copy=True)
            if remaining < len(actions):
                actions[remaining:] = actions[remaining - 1]
            return {**data, self.action_key: actions, "prompt": self.tasks[fine]}
        return {**data, "prompt": self.tasks[coarse]}
