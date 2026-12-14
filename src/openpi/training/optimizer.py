import dataclasses
import logging
import re
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import optax

import openpi.shared.array_typing as at


@runtime_checkable
class LRScheduleConfig(Protocol):
    def create(self) -> optax.Schedule: ...


@dataclasses.dataclass(frozen=True)
class CosineDecaySchedule(LRScheduleConfig):
    """Cosine decay schedule with warmup."""

    warmup_steps: int = 1_000
    peak_lr: float = 2.5e-5
    decay_steps: int = 30_000
    decay_lr: float = 2.5e-6

    def create(self) -> optax.Schedule:
        return optax.warmup_cosine_decay_schedule(
            init_value=self.peak_lr / (self.warmup_steps + 1),
            peak_value=self.peak_lr,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
            end_value=self.decay_lr,
        )


@dataclasses.dataclass(frozen=True)
class RsqrtDecaySchedule(LRScheduleConfig):
    """Inverse square root decay schedule with warmup."""

    warmup_steps: int = 1_000
    peak_lr: float = 5e-5
    timescale: float = 10_000

    def create(self) -> optax.Schedule:
        return optax.join_schedules(
            [
                optax.linear_schedule(
                    init_value=self.peak_lr / (self.warmup_steps + 1),
                    end_value=self.peak_lr,
                    transition_steps=self.warmup_steps,
                ),
                lambda step: self.peak_lr / jnp.sqrt((self.timescale + step) / self.timescale),
            ],
            [self.warmup_steps],
        )


@runtime_checkable
class OptimizerConfig(Protocol):
    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation: ...


def _keypath_to_str(keypath: tuple[Any, ...]) -> str:
    parts = []
    for key in keypath:
        if hasattr(key, "key"):
            parts.append(str(key.key))
        elif hasattr(key, "name"):
            parts.append(str(key.name))
        elif hasattr(key, "idx"):
            parts.append(str(key.idx))
        else:
            parts.append(str(key))
    return "/".join(parts)


def is_vlm_backbone_path(path_str: str) -> bool:
    """True for pretrained PaliGemma VLM backbone (SigLIP `img/` + Gemma 2B `llm/`),
    False for Gemma 300M Action Expert (`llm/..._1...`), action/time projections, and LoRA adapters."""
    if re.search(r"(?:^|/)[^/]*lora", path_str):
        return False
    if re.search(r"(?:^|/)img(?:/|$)", path_str):
        return True
    if re.search(r"(?:^|/)llm(?:/|$)", path_str):
        return re.search(r"(?:^|/)llm/.*_1(?:/|$)", path_str) is None
    return False


def _scale_by_vlm_differential_lr(
    lr: optax.ScalarOrSchedule,
    *,
    vlm_lr_scale: float,
    vlm_freeze_steps: int,
) -> optax.GradientTransformation:
    """Learning-rate scaling step that insulates the pretrained VLM backbone against forgetting.

    Uses the exact same `optax.ScaleByScheduleState` as `optax.scale_by_learning_rate`, keeping
    optimizer memory and Orbax checkpoint structure identical to standard `optax.adamw`.
    """

    def init_fn(params):
        vlm_count = 0
        action_count = 0

        def _count(kp, _):
            nonlocal vlm_count, action_count
            if is_vlm_backbone_path(_keypath_to_str(kp)):
                vlm_count += 1
            else:
                action_count += 1

        jax.tree_util.tree_map_with_path(_count, params)
        logging.info(
            "Differential LR enabled: %d VLM backbone tensors (scale=%.3f, freeze_steps=%d), "
            "%d action-expert/head tensors (scale=1.0)",
            vlm_count,
            vlm_lr_scale,
            vlm_freeze_steps,
            action_count,
        )
        return optax.ScaleByScheduleState(count=jnp.zeros([], jnp.int32))

    def update_fn(updates, state, params=None):
        del params
        base_lr = lr(state.count) if callable(lr) else jnp.asarray(lr, dtype=jnp.float32)
        vlm_scale = jnp.where(state.count < vlm_freeze_steps, 0.0, vlm_lr_scale)
        vlm_lr = base_lr * jnp.asarray(vlm_scale, dtype=jnp.float32)

        def _scale_leaf(kp, u):
            step_size = -vlm_lr if is_vlm_backbone_path(_keypath_to_str(kp)) else -base_lr
            return jnp.asarray(step_size, dtype=u.dtype) * u

        scaled = jax.tree_util.tree_map_with_path(_scale_leaf, updates)
        return scaled, optax.ScaleByScheduleState(count=optax.safe_int32_increment(state.count))

    return optax.GradientTransformation(init_fn, update_fn)


@dataclasses.dataclass(frozen=True)
class AdamW(OptimizerConfig):
    """AdamW optimizer with optional VLM differential learning rate & initial freeze warmup."""

    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    # Changing this to 0 can cause out-of-memory errors for some reason, so we set it to a negligible value.
    weight_decay: float = 1e-10
    clip_gradient_norm: float = 1.0
    # Relative LR multiplier on pretrained PaliGemma VLM (`img` + 2B `llm`, excluding 300M `llm..._1` Action Expert).
    vlm_lr_scale: float = 1.0
    # Optional initial steps during which VLM backbone updates are zeroed while Action Expert warms up.
    vlm_freeze_steps: int = 0

    def __post_init__(self):
        if not 0.0 <= self.vlm_lr_scale <= 10.0:
            raise ValueError(f"vlm_lr_scale must be in [0, 10], got {self.vlm_lr_scale}")
        if self.vlm_freeze_steps < 0:
            raise ValueError(f"vlm_freeze_steps must be >= 0, got {self.vlm_freeze_steps}")

    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation:
        if self.vlm_lr_scale == 1.0 and self.vlm_freeze_steps == 0:
            tx = optax.adamw(
                lr, b1=self.b1, b2=self.b2, eps=self.eps, weight_decay=self.weight_decay, mask=weight_decay_mask
            )
            return optax.chain(optax.clip_by_global_norm(self.clip_gradient_norm), tx)

        return optax.chain(
            optax.clip_by_global_norm(self.clip_gradient_norm),
            optax.scale_by_adam(b1=self.b1, b2=self.b2, eps=self.eps),
            optax.add_decayed_weights(self.weight_decay, mask=weight_decay_mask),
            _scale_by_vlm_differential_lr(
                lr,
                vlm_lr_scale=self.vlm_lr_scale,
                vlm_freeze_steps=self.vlm_freeze_steps,
            ),
        )


@dataclasses.dataclass(frozen=True)
class SGD(OptimizerConfig):
    """SGD optimizer."""

    lr: float = 5e-5
    momentum: float = 0.9
    nesterov: bool = False

    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation:
        assert weight_decay_mask is None, "Weight decay is not supported for SGD"
        return optax.sgd(lr, momentum=self.momentum, nesterov=self.nesterov)


def create_optimizer(
    optimizer: OptimizerConfig, lr_schedule: LRScheduleConfig, weight_decay_mask: at.PyTree | None = None
) -> optax.GradientTransformation:
    lr = lr_schedule.create()
    return optimizer.create(lr, weight_decay_mask=weight_decay_mask)
