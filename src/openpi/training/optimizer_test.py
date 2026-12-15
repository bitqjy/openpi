import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi.models import pi0_config
from openpi.training import optimizer


def test_is_vlm_backbone_path_partition():
    # Pretrained SigLIP vision encoder (even submodules named Dense_1 / LayerNorm_1) -> VLM
    assert optimizer.is_vlm_backbone_path("PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_1/kernel/value")
    assert optimizer.is_vlm_backbone_path("PaliGemma/img/embedding/kernel/value")
    # Pretrained Gemma 2B language backbone -> VLM
    assert optimizer.is_vlm_backbone_path("PaliGemma/llm/embedder/input_embedding/value")
    assert optimizer.is_vlm_backbone_path("PaliGemma/llm/layers/attn/q_einsum/w/value")
    assert optimizer.is_vlm_backbone_path("PaliGemma/llm/final_norm/scale/value")
    # Gemma 300M Action Expert (`_1` modules inside llm) -> Action Expert (NOT VLM)
    assert not optimizer.is_vlm_backbone_path("PaliGemma/llm/layers/attn/q_einsum_1/w/value")
    assert not optimizer.is_vlm_backbone_path("PaliGemma/llm/layers/pre_attention_norm_1/Dense_0/kernel/value")
    assert not optimizer.is_vlm_backbone_path("PaliGemma/llm/layers/mlp_1/linear/value")
    assert not optimizer.is_vlm_backbone_path("PaliGemma/llm/final_norm_1/Dense_0/kernel/value")
    # Action / time projections & LoRA -> NOT VLM
    assert not optimizer.is_vlm_backbone_path("action_in_proj/kernel/value")
    assert not optimizer.is_vlm_backbone_path("action_out_proj/bias/value")
    assert not optimizer.is_vlm_backbone_path("time_mlp_in/kernel/value")
    assert not optimizer.is_vlm_backbone_path("PaliGemma/llm/layers/attn/q_einsum/lora_a/value")


def test_vlm_freeze_warmup_and_differential_lr_on_pi05_dummy_model():
    cfg = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy")
    model = cfg.create(jax.random.key(0))
    params = nnx.state(model, nnx.Param)

    opt_cfg = optimizer.AdamW(
        weight_decay=0.0,
        clip_gradient_norm=10.0,
        vlm_lr_scale=0.1,
        vlm_freeze_steps=2,
    )
    sched = optax.constant_schedule(1e-3)
    tx = opt_cfg.create(sched)
    opt_state = tx.init(params)

    ones_grad = jax.tree.map(lambda x: jnp.ones_like(x), params)

    # Steps 0 and 1 (< vlm_freeze_steps=2): VLM updates must be identically 0; Action Expert updates non-zero.
    for _ in range(2):
        updates, opt_state = tx.update(ones_grad, opt_state, params)
        flat_updates = updates.flat_state()
        vlm_norms = [float(jnp.linalg.norm(v.value)) for k, v in flat_updates.items()
                     if optimizer.is_vlm_backbone_path("/".join(str(p) for p in k))]
        act_norms = [float(jnp.linalg.norm(v.value)) for k, v in flat_updates.items()
                     if not optimizer.is_vlm_backbone_path("/".join(str(p) for p in k))]
        assert len(vlm_norms) > 0 and len(act_norms) > 0
        assert all(n == 0.0 for n in vlm_norms)
        assert all(n > 0.0 for n in act_norms)

    # Step 2 (>= vlm_freeze_steps=2): VLM unfreezes at 0.1x per-element step size relative to Action Expert!
    updates, opt_state = tx.update(ones_grad, opt_state, params)
    flat_updates = updates.flat_state()
    vlm_leaf = next(
        v.value for k, v in flat_updates.items() if optimizer.is_vlm_backbone_path("/".join(str(p) for p in k))
    )
    act_leaf = next(
        v.value for k, v in flat_updates.items() if not optimizer.is_vlm_backbone_path("/".join(str(p) for p in k))
    )
    vlm_step = float(jnp.abs(vlm_leaf).reshape(-1)[0])
    act_step = float(jnp.abs(act_leaf).reshape(-1)[0])
    assert act_step > 0.0
    np.testing.assert_allclose(vlm_step / act_step, 0.1, rtol=1e-4)


def test_pi05_rtc_per_token_adarms_compute_loss_and_grad():
    cfg = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=8,
        action_dim=32,
        max_token_len=16,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        rtc_training_max_delay=4,
    )
    model = cfg.create(jax.random.key(0))
    obs, actions = cfg.fake_obs(batch_size=2), cfg.fake_act(batch_size=2)

    def loss_fn(m):
        return jnp.mean(m.compute_loss(jax.random.key(1), obs, actions, train=True))

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    assert np.isfinite(float(loss))
    grad_norms = [float(jnp.linalg.norm(v.value)) for v in grads.flat_state().values()]
    assert all(np.isfinite(n) for n in grad_norms) and max(grad_norms) > 0.0
