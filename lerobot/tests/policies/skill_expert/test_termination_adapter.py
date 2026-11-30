"""Compact saves must compose exactly and resume the native optimizer/RNG."""
import copy
import json
from pathlib import Path

import pytest
from safetensors.torch import load_file, save_file
import torch
from torch import nn

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.uv_fullskill import DUAL_BOTTLENECK_NOPROPRIO_LABEL
from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy
from lerobot.policies.skill_expert.termination_adapter import PREFIX, complete_adapter
from lerobot.utils.train_utils import save_checkpoint, load_training_state
from lerobot.utils.checkpoint_retention import _is_training_checkpoint
from test_stage1_vsa import _skill_config


def test_compact_save_compose_and_native_resume(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    base = tmp_path / 'base'
    base.mkdir()
    cfg = _skill_config(DUAL_BOTTLENECK_NOPROPRIO_LABEL, device='cpu')
    cfg.save_pretrained(base)
    original = nn.Module()
    original.gemma_expert = nn.Linear(4, 4)
    original.cond_encoder = nn.Linear(4, 4)
    frozen = {'model.' + k: v.clone() for k, v in original.state_dict().items()}
    save_file(frozen, str(base / 'model.safetensors'))

    # Persistence uses the actual policy/loader with inexpensive tensors;
    # layerwise detached-reader math is covered by the VSA retrofit tests.
    def construct(self, config, **kwargs):
        nn.Module.__init__(self)
        self.config = config
        self.model = copy.deepcopy(original)
        if config.termination_only_training:
            self.model.vlm_termination_bottleneck = nn.Linear(4, 1)
            self._freeze_for_termination_only()
    monkeypatch.setattr(SkillExpertPolicy, '__init__', construct)
    from dataclasses import replace
    cfg = replace(cfg, termination_only_training=True, termination_base_checkpoint=str(base))
    policy = SkillExpertPolicy.from_pretrained(base, config=cfg)
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2)
    policy.model.vlm_termination_bottleneck(torch.ones(2, 4)).square().mean().backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    expected = {k: v.clone() for k, v in policy.state_dict().items()}
    train_cfg = TrainPipelineConfig(dataset=DatasetConfig(repo_id='test'), policy=cfg,
                                    output_dir=tmp_path / 'run', steps=10)
    checkpoint = tmp_path / 'run/checkpoints/000003'
    save_checkpoint(checkpoint, 3, train_cfg, policy, optimizer, scheduler)
    expected_rng = torch.get_rng_state().clone()
    pretrained = checkpoint / 'pretrained_model'
    for name in ('policy_preprocessor.json', 'policy_postprocessor.json'):
        (pretrained / name).write_text('{"steps": []}')
    actual = load_file(str(pretrained / 'model.safetensors'))
    assert actual and all(k.startswith(PREFIX) for k in actual)
    assert not set(actual) & set(frozen)
    assert _is_training_checkpoint(checkpoint)
    restored = SkillExpertPolicy.from_pretrained(pretrained)
    for key, value in expected.items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
    restored_optimizer = torch.optim.AdamW(restored.get_optim_params(), lr=9e-3)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, step_size=2)
    torch.rand(20)
    step, restored_optimizer, restored_scheduler = load_training_state(
        checkpoint, restored_optimizer, restored_scheduler)
    assert step == 3 and torch.equal(expected_rng, torch.get_rng_state())
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    for before, after in zip(optimizer.state.values(), restored_optimizer.state.values(), strict=True):
        for key in before:
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
    for key, value in frozen.items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)

    manifest = json.loads((pretrained / 'termination_adapter.json').read_text())
    manifest['tensor_shapes'].pop(next(iter(manifest['tensor_shapes'])))
    (pretrained / 'termination_adapter.json').write_text(json.dumps(manifest))
    assert not complete_adapter(pretrained, json.loads((pretrained / 'config.json').read_text()))
    assert not _is_training_checkpoint(checkpoint)
    with pytest.raises(ValueError, match='incomplete'):
        SkillExpertPolicy.from_pretrained(pretrained)
    # A different base must not silently produce a different VSA policy.
    save_file({k: v + 1 for k, v in frozen.items()}, str(base / 'model.safetensors'))
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        SkillExpertPolicy.from_pretrained(pretrained)


def test_adapter_base_missing_or_manifest_missing_fails_closed(monkeypatch, tmp_path):
    from lerobot.policies.skill_expert.termination_adapter import resolve_base, load_adapter
    with pytest.raises(FileNotFoundError, match='fixed VSA'):
        resolve_base(str(tmp_path / 'missing'))
    with pytest.raises(FileNotFoundError):
        load_adapter(tmp_path, {}, None)
