"""Retrofit must learn Term without changing a single frozen VSA tensor."""
from dataclasses import replace

import pytest
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.uv_fullskill import DUAL_BOTTLENECK_NOPROPRIO_LABEL
from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy
from lerobot.policies.skillVLA.vlm_termination_supervision import (
    DISTANCE, TERMINAL, PAST_CODES, PAST_VALID, PAST_UV, PAST_TERMINAL, PAST_DISTANCE,
)
from test_pi05_vlm_vsa import tiny_vlm_model
from test_uv_gt_xyz import goal_batch


def retrofit_batch():
    batch = goal_batch()
    batch.update({
        'observation.state': torch.zeros(2, 8), 'skill_code': torch.tensor([1, 2]),
        'observation.images.image': torch.rand(2, 3, 4, 4),
        'observation.images.wrist_image': torch.rand(2, 3, 4, 4),
        DISTANCE: torch.tensor([-4, 0]), TERMINAL: torch.zeros(2, dtype=torch.bool),
        PAST_CODES: torch.zeros(2, 11, dtype=torch.long),
        PAST_VALID: torch.zeros(2, 11, dtype=torch.bool),
        PAST_UV: torch.zeros(2, 11, 2), PAST_TERMINAL: torch.zeros(2, 11, dtype=torch.bool),
        PAST_DISTANCE: torch.zeros(2, 11, dtype=torch.long),
    })
    batch[PAST_VALID][1, 0] = True
    batch[PAST_CODES][1, 0] = 3
    return batch


def test_frozen_vsa_term_only_update_and_deployed_prefix(monkeypatch, tmp_path):
    torch.manual_seed(11)
    baseline = tiny_vlm_model(monkeypatch, DUAL_BOTTLENECK_NOPROPRIO_LABEL, device='cpu')
    torch.manual_seed(11)
    model = tiny_vlm_model(monkeypatch, DUAL_BOTTLENECK_NOPROPRIO_LABEL,
                           device='cpu', termination_only_training=True)
    policy = SkillExpertPolicy(model.config)
    policy.model = model
    policy._freeze_for_termination_only()
    policy.train()
    assert not model.training and model.vlm_termination_bottleneck.training
    frozen = {key: value.clone() for key, value in model.state_dict().items()
              if not key.startswith('vlm_termination_bottleneck.')}
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, frozen[key], rtol=0, atol=0)
    groups = policy.get_optim_params()
    assert {id(p) for g in groups for p in g['params']} == {
        id(p) for p in model.vlm_termination_bottleneck.parameters()}
    optim = torch.optim.AdamW(groups, lr=1e-3)
    batch = retrofit_batch()
    # There is deliberately no action/full-skill target in this batch.
    monkeypatch.setattr(model.gemma_expert, 'forward', lambda *a, **k: pytest.fail('Action Expert ran'))
    monkeypatch.setattr(model, '_update_layerwise_latent', lambda *a: pytest.fail('VSA bottleneck ran'))
    branch_before = model.vlm_termination_bottleneck.head[-1].weight.detach().clone()
    loss, metrics = policy(batch)
    assert torch.isfinite(loss) and 'vlm_termination/loss' in metrics
    loss.backward()
    assert all(p.grad is None for name, p in model.named_parameters()
               if not name.startswith('vlm_termination_bottleneck.'))
    assert all(reader.cross_attention.q_proj_weight.grad.abs().sum() > 0
               for reader in model.vlm_termination_bottleneck.readers)
    optim.step()
    assert not torch.equal(branch_before, model.vlm_termination_bottleneck.head[-1].weight)
    for key, value in frozen.items():
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    policy.eval()
    assert not any(module.training for module in policy.modules())
    probability = policy.predict_termination_probability(batch)
    assert probability.shape == (2,) and torch.isfinite(probability).all()
    # Saved config keeps the original VSA label/revision, yet reconstructs the
    # new branch when loaded by the ordinary evaluation policy loader.
    saved = replace(policy.config, visual_bottleneck_width=256, visual_bridge_heads=8)
    saved.save_pretrained(tmp_path)
    loaded = PreTrainedConfig.from_pretrained(tmp_path)
    assert loaded.architecture_label == baseline.config.architecture_label
    assert loaded.architecture_revision == baseline.config.architecture_revision
    assert loaded.termination_only_training and loaded.uses_detached_termination_bottleneck


def test_legacy_checkpoint_can_only_be_missing_the_new_branch(monkeypatch, tmp_path):
    baseline = tiny_vlm_model(monkeypatch, DUAL_BOTTLENECK_NOPROPRIO_LABEL, device='cpu')
    baseline.config.save_pretrained = lambda path: None  # fixture has non-production widths
    raw = {'type': 'skill_expert', 'architecture': baseline.config.architecture,
           'architecture_label': baseline.config.architecture_label,
           'architecture_revision': baseline.config.architecture_revision,
           'conditioning_route': baseline.config.conditioning_route}
    import json
    from safetensors.torch import save_file
    (tmp_path / 'config.json').write_text(json.dumps(raw))
    state = {'model.' + key: value.contiguous() for key, value in baseline.state_dict().items()}
    save_file(state, tmp_path / 'model.safetensors')
    template = tiny_vlm_model(monkeypatch, DUAL_BOTTLENECK_NOPROPRIO_LABEL,
                              device='cpu', termination_only_training=True)
    # Use the actual model loader/strictness; only replace heavyweight construction.
    def construct(self, config, **kwargs):
        torch.nn.Module.__init__(self)
        self.config, self.model = config, template
    monkeypatch.setattr(SkillExpertPolicy, '__init__', construct)
    loaded = SkillExpertPolicy.from_pretrained(tmp_path, config=template.config)
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(loaded.model.state_dict()[key], value, rtol=0, atol=0)
    state.pop('model.action_out_proj.weight')
    save_file(state, tmp_path / 'model.safetensors')
    with pytest.raises(RuntimeError, match='checkpoint mismatch'):
        SkillExpertPolicy.from_pretrained(tmp_path, config=template.config)


def test_private_checkpointing_works_with_frozen_eval_trunk(monkeypatch):
    model = tiny_vlm_model(monkeypatch, DUAL_BOTTLENECK_NOPROPRIO_LABEL,
                           device='cpu', termination_only_training=True)
    model.eval()
    branch = model.vlm_termination_bottleneck
    branch.train()
    model.config.vlm_checkpointing = True
    calls = []
    original = torch.utils.checkpoint.checkpoint
    def record(function, *args, **kwargs):
        calls.append(function)
        return original(function, *args, **kwargs)
    monkeypatch.setattr(torch.utils.checkpoint, 'checkpoint', record)
    latent = model._termination_latent_step(0, branch.initial(2), torch.randn(2, 4, 64),
                                           torch.ones(2, 4, dtype=torch.bool))
    branch.readout(latent).sum().backward()
    assert len(calls) == 1
    assert branch.readers[0].cross_attention.q_proj_weight.grad.abs().sum() > 0
    assert not model.training and branch.training
