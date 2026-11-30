"""Agreed SkillVLA port contracts against native pixels, modules and gradients."""
import ast
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from test_model import policy_config, tiny
from lerobot.policies.skill_groot import model as adapter
from lerobot.policies.skill_groot.images import DEFAULT_PROCESSING, native_crop_cameras, transform_image
from lerobot.policies.skill_groot.policy import GrootSkillExpertPolicy


def config(**kwargs):
    return replace(policy_config(), groot_training_revision="pi05_aligned_v1",
                   groot_uv_conditioning="attention_ffn", bspline_gripper_action=True,
                   skill_plan_state_dim=7, **kwargs)


def batch():
    from lerobot.policies.skillVLA.vlm_termination_supervision import (
        DISTANCE, TERMINAL, PAST_CODES, PAST_VALID, PAST_UV, PAST_UV_VALID, PAST_DISTANCE, PAST_TERMINAL)
    return {
        DISTANCE: torch.tensor([1., -1.]), TERMINAL: torch.zeros(2, dtype=torch.bool),
        PAST_CODES: torch.tensor([[0], [1]]), PAST_VALID: torch.tensor([[True], [False]]),
        PAST_UV: torch.zeros(2, 1, 2), PAST_UV_VALID: torch.ones(2, 1, dtype=torch.bool),
        PAST_DISTANCE: torch.full((2, 1), -1.), PAST_TERMINAL: torch.zeros(2, 1, dtype=torch.bool),
        "observation.state": torch.randn(2, 8), "skill_decoder_state": torch.zeros(2, 8),
        "observation.images.image": torch.rand(2, 3, 32, 32),
        "observation.images.wrist_image": torch.rand(2, 3, 32, 32),
        "action": torch.randn(2, 3, 7), "skill_code": torch.tensor([1, 4]),
        "skill_focus_uv": torch.tensor([[.1, -.2], [-.3, .4]]),
        "skill_end_state": torch.tensor([[.2, .1, .5, 0, 0, 0, 0, 0], [.1, .2, .5, 0, 0, 0, 0, 0]]),
        "skill_end_state_valid": torch.ones(2, dtype=torch.bool),
        "skill_bspline_states": torch.randn(2, 5, 7),
        "terminator_top_camera_projection": torch.tensor(
            [[[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 0, 1.]]]).expand(2, -1, -1),
    }


def policy(monkeypatch, cfg=None):
    from lerobot.policies.skill_groot import policy as implementation
    monkeypatch.setattr(implementation, "GrootSkillModel", lambda cfg: tiny(monkeypatch, options=cfg))
    return GrootSkillExpertPolicy(cfg or config())


@pytest.mark.parametrize("position", [None, (0., 1.), (.2, .8)])
@pytest.mark.parametrize("shape", [(256, 256), (100, 180)])
def test_native_pixels_match_pinned_processor_exactly(position, shape):
    root = Path(__file__).resolve().parents[4]
    source = root / "third_party/lerobot_groot/src/lerobot/policies/groot/processor_groot.py"
    tree = ast.parse(source.read_text())
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and
                x.name == "_transform_n1_7_image_for_vlm_albumentations")
    namespace = {"np": np, "cv2": cv2}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    settings = dict(DEFAULT_PROCESSING)
    frame = np.random.default_rng(4).integers(0, 256, (*shape, 3), dtype=np.uint8)
    result, _, _ = transform_image(frame, settings, position)
    expected = namespace[node.name](frame, **{k: v for k, v in settings.items() if k != "use_albumentations"},
                                    crop_position=position)
    np.testing.assert_array_equal(result, expected)


def test_camera_crop_shared_per_sample_and_uv_pixel_center_roundtrip(monkeypatch):
    import lerobot.policies.skill_groot.images as images
    values = iter([0., 1., 1., 0.])
    monkeypatch.setattr(images.random, "random", lambda: next(values))
    view = torch.rand(2, 3, 256, 256)
    frames, scales, biases = native_crop_cameras([view, view.clone()], True, DEFAULT_PROCESSING)
    torch.testing.assert_close(frames[0], frames[1], rtol=0, atol=0)
    cache = adapter.CameraMemory(frames, [torch.zeros_like(x) for x in scales], scales, biases)
    points = torch.tensor([[[-1., -1.], [0., 0.], [1., 1.]], [[.2, .3], [2., -3.], [0., 1.]]])
    torch.testing.assert_close(cache.inverse_uv(cache.uv(points)), points, atol=3e-7, rtol=1e-6)
    torch.testing.assert_close(cache[torch.tensor([1])].uv(points[1:]), cache.uv(points)[1:])
    # 256 -> floor(.95*256)=243 ->256, not the old230 ->224 contract.
    assert frames[0].shape[-2:] == (256, 256)
    torch.testing.assert_close(scales[0], torch.full((2, 2), 256/243), atol=2e-7, rtol=0)


@pytest.mark.parametrize("variant", ["groot_integrate", "groot_seperate"])
@pytest.mark.parametrize("bf16", [False, True])
def test_new_contract_forward_gradients_and_strict_roundtrip(monkeypatch, tmp_path, variant, bf16):
    from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy
    cfg = config(skillvla_backbone=variant, groot_use_bf16=bf16, vlm_termination_enabled=False)
    p = policy(monkeypatch, cfg)
    assert isinstance(p.model.skill_projection, nn.Linear)
    assert isinstance(p.model.bottlenecks[0].output, nn.Linear)
    types = {}
    for name, module in [("plan_input", p.model.plan_input), ("plan_head", p.model.plan_head),
                         ("skill", p.model.skill_projection), ("bottleneck", p.model.bottlenecks[0].output),
                         ("frontend", p.model.expert.vlln)]:
        module.register_forward_hook(lambda _m, _a, out, key=name: types.__setitem__(key, out.dtype))
    b = batch()
    loss, metrics = p(b)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert all(types[name] == torch.float32 for name in ("plan_input", "plan_head", "skill", "bottleneck"))
    loss.backward()
    assert p.model.skill_projection.weight.grad.abs().sum() > 0
    assert p.model.bottlenecks[0].queries.grad.abs().sum() > 0
    assert p.model.vlm.image_input.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(x.grad).all() for x in p.parameters() if x.grad is not None)
    p.save_pretrained(tmp_path)
    restored = SkillExpertPolicy.from_pretrained(tmp_path).eval()
    for key, value in p.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    assert restored.config.groot_training_revision == "pi05_aligned_v1"
    assert restored.predict_action_chunk(b).shape == (2, 3, 7)
    assert restored.predict_independent_plan_for_visualization(b).shape == (2, 5, 7)
    with pytest.raises(ValueError, match="training revision mismatch"):
        SkillExpertPolicy.from_pretrained(tmp_path, config=replace(cfg, groot_training_revision="legacy_v0"))


def test_native_padded_noise_flows_through_every_channel(monkeypatch):
    m = tiny(monkeypatch, options=config()).eval()
    b = batch()
    banks, uv = m.observe([b[k] for k in m.config.skill_image_keys], b["skill_code"], b["skill_focus_uv"])
    st, ids = m.state_token(b["observation.state"])
    seen = []
    m.expert.action_encoder.register_forward_pre_hook(lambda _m, args: seen.append(args[0].detach()))
    error = m.flow_loss(b["action"], st, ids, b["skill_code"], uv, banks)
    assert error.shape == (2, 3, 7)
    assert seen[-1].shape[-1] == m.native_config.max_action_dim == 8
    assert seen[-1][..., 7:].abs().sum() > 0
    with pytest.raises(ValueError, match="complete native padded"):
        m.velocity(b["action"], st, ids, torch.ones(2).long(), b["skill_code"], uv, banks)


def test_action_mean_weights_all_valid_steps_globally(monkeypatch):
    cfg = config(newtask_ft_enabled=True, newtask_ft_freeze_expert=True,
                 newtask_ft_skill_flow_loss=False, newtask_ft_visual_aux_loss=False, vlm_termination_loss_weight=0.)
    p = policy(monkeypatch, cfg)
    errors = torch.tensor([1., 4.])[:, None, None].expand(2, 3, 7)
    monkeypatch.setattr(p.model, "flow_loss", lambda *a, **k: (errors, torch.ones(2) * .5))
    monkeypatch.setattr(p, "_valid_action_steps", lambda *a: torch.tensor([[True, True, True], [True, False, False]]))
    loss, metrics = p(batch())
    assert loss.item() == pytest.approx(1.75)
    assert metrics["action_loss"] == pytest.approx(1.75)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_uv_ffn_conditions_proprio_and_actions_only_in_early_blocks(monkeypatch, checkpointing):
    m = tiny(monkeypatch, options=config(gradient_checkpointing=checkpointing))
    nn.init.normal_(m.uv_projection[-1].weight, std=.1)
    for affine in m.uv_ffn_modulators:
        nn.init.normal_(affine[0].weight, std=.1)
    b = batch()
    banks, uv = m.observe([b[k] for k in m.config.skill_image_keys], b["skill_code"], b["skill_focus_uv"])
    st, ids = m.state_token(b["observation.state"])
    before, after = [], []
    for layer in m.expert.model.transformer_blocks:
        layer.norm3.register_forward_hook(lambda _m, _a, out: before.append(out.detach()))
        layer.ff.register_forward_pre_hook(lambda _m, args: after.append(args[0].detach()))
    error = m.flow_loss(b["action"], st, ids, b["skill_code"], uv, banks)
    for index, (a, z) in enumerate(zip(before, after, strict=True)):
        if index < m.split:
            assert not torch.allclose(a[:, :1], z[:, :1])
            assert not torch.allclose(a[:, 1:], z[:, 1:])
        else:
            torch.testing.assert_close(a, z, rtol=0, atol=0)
    error.mean().backward()
    assert all(x[0].weight.grad.abs().sum() > 0 for x in m.uv_ffn_modulators)


def test_ft_frontend_trainable_motion_frozen_and_module_modes(monkeypatch):
    m = tiny(monkeypatch, options=config(newtask_ft_enabled=True, newtask_ft_freeze_expert=True), frontend_depth=4)
    for training in (False, True):
        m.train(training)
        assert not m.expert.model.training
        assert m.expert.vlln.training == training
        assert m.expert.vl_self_attention.training == training
    assert all(x.requires_grad for x in m.expert.vlln.parameters())
    assert all(x.requires_grad for x in m.expert.vl_self_attention.parameters())
    assert all(not x.requires_grad for x in m.expert.model.parameters())
    assert all(not x.requires_grad for x in m.skill_projection.parameters())
    assert all(not x.requires_grad for x in m.plan_head.parameters())
    b = batch()
    banks, uv = m.observe([b[k] for k in m.config.skill_image_keys], b["skill_code"], b["skill_focus_uv"])
    st, ids = m.state_token(b["observation.state"])
    m.flow_loss(b["action"], st, ids, b["skill_code"], uv, banks).mean().backward()
    assert m.expert.vlln.weight.grad.abs().sum() > 0
    assert m.expert.vl_self_attention.transformer_blocks[0].attn1.to_q.weight.grad.abs().sum() > 0
    assert m.bottlenecks[0].queries.grad.abs().sum() > 0
    assert all(x.grad is None for x in m.expert.model.parameters())


def test_noisy_endpoint_conditions_only_inputs_and_eval_is_clean(monkeypatch):
    p = policy(monkeypatch)
    b = batch()
    endpoint, clean = b["skill_end_state"].clone(), b["skill_focus_uv"].clone()
    monkeypatch.setattr(torch, "rand_like", lambda x: torch.full_like(x, .75))
    *_, uv = p._inputs(b)
    torch.testing.assert_close(uv, endpoint[:, :2] + .005)
    torch.testing.assert_close(b["skill_end_state"], endpoint, rtol=0, atol=0)
    torch.testing.assert_close(b["skill_focus_uv"], clean, rtol=0, atol=0)
    p.eval()
    torch.testing.assert_close(p._inputs(b)[-1], clean, rtol=0, atol=0)


def test_prompts_match_pi05_without_state_and_shared_border_clamp(monkeypatch):
    from lerobot.policies.skill_expert.pi05_vlm_vision import conditioning_prompts
    m = tiny(monkeypatch, options=config()).eval()
    code = torch.tensor([1, 4])
    uv = torch.tensor([[2., -.5], [-3., .5]])
    _, used = m.observe([torch.rand(2, 3, 256, 256)] * 2, code, uv)
    assert used[0, 0] == 1 and used[1, 0] == -1
    expected = conditioning_prompts(torch.zeros(2, 8), m.coordinates(code), used, torch.ones(2, 1))
    expected = [x[:x.index("State:")] + ";\nAction: " for x in expected]
    assert m.vlm.last_texts == expected
    logits, memory = m.take_vlm_termination_outputs()
    past = m.vlm_termination_from_image_tokens(memory, None, code, uv)
    torch.testing.assert_close(logits, past, rtol=0, atol=0)
    (logits.square().mean() + past.square().mean()).backward()
    assert all(x.grad is None for x in m.vlm.parameters())
    assert m.vlm_termination_bottleneck.head[-1].weight.grad.abs().sum() > 0


def test_offscreen_aux_targets_keep_nearest_border_supervision(monkeypatch):
    from lerobot.policies.skill_groot import policy as implementation
    from lerobot.utils.training_performance import reuse_training_targets
    p = policy(monkeypatch).eval()
    b = batch()
    b["skill_focus_uv"] = torch.tensor([[3., -.5], [-3., .5]])
    images, state, code, uv = p._inputs(b)
    p.model.observe(images, code, uv, state)
    seen = []
    original = implementation.wrist_patch_alignment_loss
    def capture(logits, cell, valid, **kwargs):
        if kwargs["prefix"] == "top":
            seen.append((cell, valid))
        return original(logits, cell, valid, **kwargs)
    monkeypatch.setattr(implementation, "wrist_patch_alignment_loss", capture)
    wrapped = reuse_training_targets()(p._visual_loss)
    wrapped(b)
    assert all(valid.all() for _, valid in seen)
    assert all((cell % 2).tolist() == [1, 0] for cell, _ in seen)


def test_wrist_projection_uses_source_pixel_geometry_then_native_affine(monkeypatch):
    from lerobot.policies.skill_groot import policy as implementation
    m = tiny(monkeypatch, options=config()).eval()
    b = batch()
    m.observe([torch.rand(2, 3, 256, 256)] * 2, b["skill_code"], b["skill_focus_uv"])
    calls = []
    def project(*args, height, width):
        calls.append((height, width))
        pixel = torch.tensor([[.25, .25], [.75, .75]]) if len(calls) == 1 else torch.full((2, 2), .5)
        return pixel * 255, torch.ones(2)
    monkeypatch.setattr(implementation, "project_into_wrist", project)
    uv, valid = implementation.cropped_wrist_target(b, m._camera_memory, 8)
    expected = m._camera_memory.uv(torch.tensor([[-.5, -.5], [.5, .5]]), camera=1)
    torch.testing.assert_close(uv, expected, rtol=0, atol=0)
    assert calls == [(256, 256), (256, 256)] and valid.all()
