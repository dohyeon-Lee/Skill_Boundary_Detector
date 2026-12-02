"""Inference reuse must preserve plans, termination, and the rollout RNG stream."""
from dataclasses import replace

import pytest
import torch

from test_aligned_contract import batch, config, policy


@pytest.mark.parametrize("variant", ["groot_integrate", "groot_seperate"])
@pytest.mark.parametrize("finetune", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_termination_fast_path_matches_full_observe(monkeypatch, variant, finetune, bf16):
    cfg = replace(config(skillvla_backbone=variant, newtask_ft_enabled=finetune,
                         newtask_ft_freeze_expert=finetune, groot_use_bf16=bf16,
                         groot_bottleneck_bridge="gated"),
                  bspline_gripper_action=False, skill_plan_state_dim=8,
                  vlm_termination_proprio_conditioning="adaln", vlm_termination_start_proprio=True)
    p = policy(monkeypatch, cfg).eval()
    b = batch()
    b["skill_start_state_normalized"] = torch.randn(2, 8)
    with torch.no_grad():
        images, state, code, uv = p._inputs(b)
        p.model.observe(images, code, uv, state)
        expected = p.model.take_vlm_termination_outputs()[0].sigmoid()
    rng = torch.random.get_rng_state().clone()
    calls = []
    handles = [module.register_forward_hook(lambda *_: calls.append(True))
               for module in [*p.model.bottlenecks, *p.model.patch_heads, *p.model.xyz_heads]]
    actual = p.predict_termination_probability(b)
    for handle in handles:
        handle.remove()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert calls == []
    assert p.model._aux is p.model._camera_memory is p.model._term_logits is None


@pytest.mark.parametrize("variant", ["groot_integrate", "groot_seperate"])
@pytest.mark.parametrize("finetune", [False, True])
@pytest.mark.parametrize("indices", [None, [0, 1], [1]])
def test_overlay_reuses_action_features_and_preserves_rng(monkeypatch, variant, finetune, indices):
    cfg = config(skillvla_backbone=variant, newtask_ft_enabled=finetune,
                 newtask_ft_freeze_expert=finetune, groot_use_bf16=True,
                 groot_bottleneck_bridge="gated")
    p = policy(monkeypatch, cfg).eval()
    b = batch()
    calls = []
    encode = p.model.encode_native
    def counted(*args):
        calls.append(True)
        return encode(*args)
    monkeypatch.setattr(p.model, "encode_native", counted)

    rng = torch.random.get_rng_state().clone()
    original_actions = p.predict_action_chunk(b)
    original_plan = p.predict_independent_plan_for_visualization(b, batch_indices=indices)
    original_rng = torch.random.get_rng_state().clone()
    assert len(calls) == 2
    calls.clear()
    torch.random.set_rng_state(rng)
    with p.reuse_observation_for_visualization(b):
        actions = p.predict_action_chunk(b)
        plan = p.predict_independent_plan_for_visualization(b, batch_indices=indices)
    torch.testing.assert_close(actions, original_actions, rtol=0, atol=0)
    # Full-batch reuse is bitwise identical. Repeated partial-batch CPU
    # forwards on the original path are compared within FP32 roundoff.
    tolerance = {"rtol": 1e-5, "atol": 1e-6} if indices == [1] else {"rtol": 0, "atol": 0}
    torch.testing.assert_close(plan, original_plan, **tolerance)
    assert torch.equal(original_rng, torch.random.get_rng_state())
    assert len(calls) == (2 if indices == [1] else 1)
    assert p._visualization_observation_scope is None
    assert p.model._aux is p.model._camera_memory is None


def test_reuse_scope_is_single_use_and_never_crosses_batches_or_exceptions(monkeypatch):
    p = policy(monkeypatch).eval()
    b = batch()
    calls = []
    encode = p.model.encode_native
    def counted(*args):
        calls.append(True)
        return encode(*args)
    monkeypatch.setattr(p.model, "encode_native", counted)
    with p.reuse_observation_for_visualization(b):
        p.predict_action_chunk(b)
        p.predict_independent_plan_for_visualization(dict(b))
        assert len(calls) == 2  # Different batch objects always encode afresh.
        p.predict_independent_plan_for_visualization(b)
        assert len(calls) == 2
        p.predict_independent_plan_for_visualization(b)
        assert len(calls) == 3  # A paired observation is consumed only once.
    with pytest.raises(RuntimeError, match="interrupted"):
        with p.reuse_observation_for_visualization(b):
            p.predict_action_chunk(b)
            raise RuntimeError("interrupted")
    assert p._visualization_observation_scope is None
    p.predict_independent_plan_for_visualization(b)
    assert len(calls) == 5
    with p.reuse_observation_for_visualization(b):
        p.predict_action_chunk(b)
        p.reset()
        p.predict_independent_plan_for_visualization(b)
        assert len(calls) == 7
    assert p._visualization_observation_scope is None


def test_legacy_checkpoint_termination_fast_path_is_identical(monkeypatch):
    cfg = replace(config(), groot_training_revision="legacy_v0", groot_use_bf16=True)
    p = policy(monkeypatch, cfg).eval()
    b = batch()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        images, state, code, uv = p._inputs(b)
        p.model.observe(images, code, uv, state)
        expected = p.model.take_vlm_termination_outputs()[0].sigmoid()
    torch.testing.assert_close(p.predict_termination_probability(b), expected, rtol=0, atol=0)
