"""Partial Expert loss ablations preserve freezing and the intended gradients."""

import pytest
import torch
from torch import nn

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.configs.uv_fullskill import DUAL_BOTTLENECK_TERM_DETACH_LABEL
from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy, apply_newtask_ft_freeze
from test_dual_bottleneck import inputs
from test_pi05_vlm_vsa import tiny_vlm_model
from test_uv_gt_xyz import goal_batch


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("variant", ["prefix9", "suffix9"])
@pytest.mark.parametrize("visual_aux", [False, True])
def test_partial_expert_loss_ablation_and_unfrozen_gradients(monkeypatch, checkpoint, variant, visual_aux):
    model = tiny_vlm_model(
        monkeypatch, DUAL_BOTTLENECK_TERM_DETACH_LABEL, device="cpu", checkpoint=checkpoint,
        newtask_ft_enabled=True, newtask_ft_train_skill_prefix_only=variant == "prefix9",
        newtask_ft_freeze_skill_core=variant == "suffix9",
        newtask_ft_unfreeze_action_head=variant == "suffix9",
        newtask_ft_skill_flow_loss=False, newtask_ft_visual_aux_loss=visual_aux,
        vlm_termination_loss_weight=0.0, vlm_termination_start_proprio=True,
    )
    report = apply_newtask_ft_freeze(model, model.config)
    assert report == {"frozen_expert_layers": 9, "trainable_expert_layers": 9,
                      "action_head_trainable": int(variant == "suffix9")}
    model.config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    policy = SkillExpertPolicy.__new__(SkillExpertPolicy)
    nn.Module.__init__(policy)
    policy.config, policy.model = model.config, model
    images, state, skill, actions, _ = inputs()
    policy._collect_images = lambda batch: images
    batch = goal_batch()
    batch.pop("skill_start_state")
    # No fullskill target: its dataset dependency must also be disabled.
    batch.update(action=actions[:, :, :7], skill_code=skill,
                 **{"observation.state": state, "skill_decoder_state": torch.zeros(2, 8),
                    "skill_start_state_normalized": torch.zeros(2, 8)})

    def forbidden(*args, **kwargs):
        pytest.fail("An auxiliary objective ran in action-only FT")

    monkeypatch.setattr(model, "_flow_supervision", forbidden)
    if not visual_aux:
        monkeypatch.setattr(policy, "_visual_auxiliary_loss", forbidden)
    frozen = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    early = model.gemma_expert.model.layers[0 if variant == "prefix9" else 9].self_attn.q_proj.weight
    before = early.detach().clone()
    loss, metrics = policy(batch)
    visual_weighted = float(metrics["patch_alignment/weighted"]) if visual_aux else 0.0
    assert float(loss.detach()) == pytest.approx(float(metrics["action_loss"]) + visual_weighted)
    assert metrics["visual_aux/enabled"] == float(visual_aux)
    assert metrics["vlm_termination/weight"] == 0.0
    assert "bspline/loss" not in metrics and "vlm_termination/weighted" not in metrics
    assert ("patch_alignment/loss" in metrics) == visual_aux
    loss.backward()
    assert early.grad is not None and torch.isfinite(early.grad).all() and early.grad.abs().sum() > 0
    assert model.bspline_proprio_head[-1].weight.requires_grad == (variant == "prefix9")
    assert model.bspline_proprio_head[-1].weight.grad is None  # Retained head, unused auxiliary graph.
    if visual_aux:
        assert model.agent_end_state_head[-1].weight.grad.abs().sum() > 0
        assert model.lower_agent_end_state_head[-1].weight.grad.abs().sum() > 0
    torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.01).step()
    assert not torch.equal(before, early)
    for name, p in model.named_parameters():
        if name in frozen:
            assert p.grad is None
            torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
