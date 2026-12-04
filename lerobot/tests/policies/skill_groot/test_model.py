"""Numerical contracts against the pinned native N1.7 expert, without GPU/2B VLM."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lerobot.policies.skill_groot import model as adapter
from lerobot.policies.skill_groot.native import native_modules


class TinyVLM(nn.Module):
    def __init__(self, backbone, *_):
        super().__init__()
        self.backbone = backbone
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(2)])
        self.image_input = nn.Linear(3, 16)

    def configure_checkpointing(self, **kwargs):
        pass

    def encode(self, images, texts):
        self.last_texts = texts
        # Four spatial patches per camera plus one condition token.
        tokens = [self.image_input(torch.nn.functional.adaptive_avg_pool2d(x, (2, 2)).flatten(2).transpose(1, 2)) for x in images]
        tokens.append(torch.ones(len(texts), 1, 16, device=images[0].device))
        hidden, layers = torch.cat(tokens, 1), []
        for layer in self.language_model.layers:
            hidden = hidden + layer(hidden).tanh()
            layers.append(hidden)
        valid = torch.ones(hidden.shape[:2], dtype=torch.bool)
        image = valid.clone()
        image[:, -1] = False
        cameras = [torch.zeros_like(valid), torch.zeros_like(valid)]
        cameras[0][:, :4] = True
        cameras[1][:, 4:8] = True
        return layers, valid, image, cameras


def tiny(monkeypatch, variant="groot_integrate", *, freeze=False, checkpoint=False, options=None, frontend_depth=0):
    torch.manual_seed(5)
    module, _ = native_modules()
    config = module.GR00TN17Config(
        backbone_embedding_dim=16, input_embedding_dim=16, hidden_size=16,
        max_action_dim=8, max_state_dim=8, max_num_embodiments=3,
        vl_self_attention_cfg={"num_layers": frontend_depth, "num_attention_heads": 2,
                               "attention_head_dim": 8, "positional_embeddings": None,
                               "dropout": .2}, state_dropout_prob=0,
        diffusion_model_cfg=dict(num_layers=8, num_attention_heads=2, attention_head_dim=8,
            dropout=0., final_dropout=False, norm_type="ada_norm", output_dim=16,
            interleave_self_attention=True, positional_embeddings=None),
    )
    head = module.GR00TN17ActionHead(config)
    saved = {k: v.detach().clone() for k, v in head.state_dict().items()}
    monkeypatch.setattr(adapter, "GrootVLM", TinyVLM)
    options = options or SimpleNamespace(skillvla_backbone=variant, visual_bottleneck_width=16,
        visual_bottleneck_heads=4,
        skill_fsq_levels=[3, 3, 3], skill_plan_state_dim=7,
        vlm_termination_enabled=True, newtask_ft_enabled=freeze,
        newtask_ft_freeze_expert=freeze, gradient_checkpointing=checkpoint)
    model = adapter.GrootSkillModel(options, native=SimpleNamespace(
        backbone=nn.Identity(), action_head=head, config=config))
    for key, value in model.expert.state_dict().items():
        torch.testing.assert_close(value, saved[key], rtol=0, atol=0)
    return model


@pytest.mark.parametrize("variant", ["groot_integrate", "groot_seperate"])
@pytest.mark.parametrize("heads", [2, 4])
def test_custom_banks_honor_configured_heads_and_plan_readout(monkeypatch, variant, heads):
    config = policy_config()
    config.skillvla_backbone = variant
    config.visual_bottleneck_heads = heads
    model = tiny(monkeypatch, options=config)
    for bank in model.bottlenecks:
        assert all(reader.cross.num_heads == heads and reader.self_attn.num_heads == heads
                   for reader in bank.readers)
    # The separate detached termination reader retains its pi0.5 8-head design.
    assert model.vlm_termination_bottleneck.readers[0].cross.num_heads == 8
    assert isinstance(model.plan_head[2], nn.LayerNorm)
    banks, uv, code, state, _ = inputs(model)
    result = model.plan_velocity(torch.randn(2, 5, config.skill_plan_state_dim), state,
                                 torch.tensor([100, 600]), code, uv, banks)
    assert result.shape == (2, 5, config.skill_plan_state_dim) and torch.isfinite(result).all()


def inputs(model):
    images = [torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)]
    code, uv = torch.tensor([1, 4]), torch.tensor([[.1, -.2], [-.3, .4]])
    banks, uv = model.observe(images, code, uv)
    state, ids = model.state_token(torch.randn(2, 8))
    return banks, uv, code, state, ids


def test_extra_uv_ffn_starts_as_identity_without_changing_shared_weights_or_rng(monkeypatch):
    from dataclasses import replace
    baseline = tiny(monkeypatch, options=policy_config()).eval()
    baseline_rng = torch.random.get_rng_state().clone()
    strong = tiny(monkeypatch, options=replace(policy_config(), groot_uv_conditioning="attention_ffn")).eval()
    assert torch.equal(baseline_rng, torch.random.get_rng_state())
    assert baseline.uv_ffn_modulators is None
    assert len(strong.uv_ffn_modulators) == strong.split
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, strong.state_dict()[key], rtol=0, atol=0)
    images = [torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)]
    code, uv, state = torch.tensor([1, 4]), torch.tensor([[.1, -.2], [-.3, .4]]), torch.randn(2, 8)
    action, time = torch.randn(2, 3, 7), torch.tensor([100, 600])
    outputs = []
    for model in (baseline, strong):
        banks, transformed = model.observe(images, code, uv)
        st, ids = model.state_token(state)
        outputs.append((model.velocity(action, st, ids, time, code, transformed, banks),
                        model.plan_velocity(torch.zeros(2, 5, 8), st, time, code, transformed, banks)))
    for first, second in zip(*outputs, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_extra_uv_ffn_only_modulates_early_action_and_plan_tokens(monkeypatch, checkpointing):
    from dataclasses import replace
    config = replace(policy_config(), groot_uv_conditioning="attention_ffn", gradient_checkpointing=checkpointing)
    model = tiny(monkeypatch, options=config)
    nn.init.normal_(model.uv_projection[-1].weight, std=.01)
    for affine in model.uv_ffn_modulators:
        nn.init.normal_(affine[0].weight, std=.01)
    banks, uv, code, st, ids = inputs(model)
    normalized, ffn_inputs, handles = [], [], []
    for layer in model.expert.model.transformer_blocks:
        handles.append(layer.norm3.register_forward_hook(
            lambda _module, _args, output: normalized.append(output.detach().clone())))
        handles.append(layer.ff.register_forward_pre_hook(
            lambda _module, args: ffn_inputs.append(args[0].detach().clone())))
    pred = model.velocity(torch.randn(2, 3, 7), st, ids, torch.tensor([100, 600]), code, uv, banks)
    for handle in handles:
        handle.remove()
    for index, (before, after) in enumerate(zip(normalized, ffn_inputs, strict=True)):
        torch.testing.assert_close(before[:, :1], after[:, :1], rtol=0, atol=0)
        if index < model.split:
            assert not torch.allclose(before[:, 1:], after[:, 1:])
        else:
            torch.testing.assert_close(before, after, rtol=0, atol=0)
    plan = model.flow_loss(torch.randn(2, 5, 8), st, ids, code, uv, banks, planner=True).mean()
    (pred.square().mean() + plan).backward()
    for affine in model.uv_ffn_modulators:
        assert affine[0].weight.grad is not None
        assert affine[0].weight.grad.abs().sum() > 0
    assert model.uv_projection[-1].weight.grad.abs().sum() > 0


def test_ft_freezes_extra_uv_ffn_with_the_expert(monkeypatch):
    from dataclasses import replace
    config = replace(policy_config(), groot_uv_conditioning="attention_ffn",
                     newtask_ft_enabled=True, newtask_ft_freeze_expert=True)
    model = tiny(monkeypatch, options=config)
    assert all(not p.requires_grad for p in model.uv_ffn_modulators.parameters())
    assert any(p.requires_grad for p in model.bottlenecks.parameters())


@pytest.mark.parametrize("checkpointing", [False, True])
def test_suffix_ft_preserves_skill_motion_and_adapts_action(monkeypatch, checkpointing):
    from dataclasses import replace
    config = replace(policy_config(), groot_uv_conditioning="attention_ffn",
                     newtask_ft_enabled=True, newtask_ft_freeze_skill_core=True,
                     newtask_ft_unfreeze_action_head=True,
                     gradient_checkpointing=checkpointing)
    model = tiny(monkeypatch, options=config).train()
    prefix = model.expert.model.transformer_blocks[:model.split]
    suffix = model.expert.model.transformer_blocks[model.split:]
    assert all(not p.requires_grad for p in prefix.parameters())
    assert all(p.requires_grad for p in suffix.parameters())
    assert all(not block.training for block in prefix)
    assert all(block.training for block in suffix)
    for module in (model.plan_input, model.plan_head, model.skill_projection,
                   model.uv_projection, model.uv_ffn_modulators,
                   model.expert.state_encoder, model.expert.position_embedding,
                   model.expert.model.timestep_encoder):
        assert all(not p.requires_grad for p in module.parameters())
    for module in (model.expert.action_encoder, model.expert.action_decoder,
                   model.expert.model.proj_out_1, model.expert.model.proj_out_2):
        assert all(p.requires_grad for p in module.parameters())
    before = {name: p.detach().clone() for name, p in prefix.named_parameters()}
    late = model.expert.model.transformer_blocks[-1].attn1.to_q.weight
    late_before = late.detach().clone()
    banks, uv, code, state, ids = inputs(model)
    action = model.flow_loss(torch.randn(2, 3, 7), state, ids, code, uv, banks).mean()
    plan = model.flow_loss(torch.randn(2, 5, 8), state, ids, code, uv, banks, planner=True).mean()
    (action + plan).backward()
    assert all(p.grad is None for p in prefix.parameters())
    assert all(p.grad is None for p in model.plan_head.parameters())
    for parameter in (late, model.bottlenecks[0].queries, model.bottlenecks[1].queries):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=.01)
    optimizer.step()
    for name, parameter in prefix.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    assert not torch.equal(late, late_before)
    model.eval()
    assert not any(block.training for block in suffix)


@pytest.mark.parametrize("variant", ["groot_integrate", "groot_seperate"])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_native_action_and_plan_training_gradients(monkeypatch, variant, checkpoint):
    model = tiny(monkeypatch, variant, checkpoint=checkpoint)
    banks, uv, code, state, ids = inputs(model)
    action = model.flow_loss(torch.randn(2, 3, 7), state, ids, code, uv, banks).mean()
    plan = model.flow_loss(torch.randn(2, 5, 7), state, ids, code, uv, banks, planner=True).mean()
    position_grad = torch.autograd.grad(plan, model.expert.position_embedding.weight, retain_graph=True)[0]
    assert torch.isfinite(position_grad).all() and position_grad[:5].abs().sum() > 0
    assert not position_grad[5:].any()
    # Fullskill shares the first half only. Action trains both halves.
    late = model.expert.model.transformer_blocks[-1].attn1.to_q.weight
    assert torch.autograd.grad(plan, late, allow_unused=True, retain_graph=True)[0] is None
    (action + plan).backward()
    for parameter in (late, model.vlm.image_input.weight, model.bottlenecks[0].queries,
                      model.bottlenecks[1].queries, model.plan_input.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0


@pytest.mark.parametrize("variant", ["groot_integrate", "groot_seperate"])
def test_expert_cross_attention_memory_contract(monkeypatch, variant):
    model = tiny(monkeypatch, variant)
    banks, uv, code, state, ids = inputs(model)
    captured = []
    def record(module, args, kwargs):
        captured.append((kwargs["encoder_hidden_states"], kwargs["attention_mask"].clone()))
    handles = [layer.attn1.register_forward_pre_hook(record, with_kwargs=True)
               for layer in model.expert.model.transformer_blocks[::2]]
    model.velocity(torch.randn(2, 3, 7), state, ids, torch.tensor([100, 200]), code, uv, banks)
    for handle in handles:
        handle.remove()
    for index, (memory, mask) in enumerate(captured):
        assert memory is banks[0 if index < 2 else 1]
        assert memory.shape == (2, 100, 16)  # raw VLM has 9 tokens
        if variant == "groot_integrate":
            assert mask.all()
        else:
            assert (mask.sum(-1) == 50).all()
            assert mask[:, 50:].all() if index % 2 == 0 else mask[:, :50].all()


def test_termination_does_not_backpropagate_to_vlm_or_expert(monkeypatch):
    model = tiny(monkeypatch)
    inputs(model)
    logits, cache = model.take_vlm_termination_outputs()
    past = model.vlm_termination_from_image_tokens(cache, None, torch.tensor([2, 3]), torch.zeros(2, 6))
    (logits.square().mean() + past.square().mean()).backward()
    assert all(p.grad is None for p in model.vlm.parameters())
    assert all(p.grad is None for p in model.expert.parameters())
    assert all(p.grad is None for p in model.bottlenecks.parameters())
    assert model.vlm_termination_bottleneck.queries.grad.abs().sum() > 0
    assert model.vlm_termination_bottleneck.head[-1].weight.grad.abs().sum() > 0
    assert model.vlm_termination_bottleneck.memory_norm.weight.grad.abs().sum() > 0


def test_action_banks_share_normalized_memory_and_termination_norm_is_private(monkeypatch):
    model = tiny(monkeypatch)
    captured = []
    handles = [bank.readers[0].cross.register_forward_pre_hook(
        lambda _module, args: captured.append(args[1]),
    ) for bank in model.bottlenecks]
    banks, uv, code, state, ids = inputs(model)
    for handle in handles:
        handle.remove()
    # Both banks read the exact same normalized memory, not independently
    # normalized copies or raw depth-dependent VLM scales.
    assert captured[0] is captured[4]
    torch.testing.assert_close(captured[0].mean(-1), torch.zeros(2, 9), atol=1e-6, rtol=0)
    assert model.bottleneck_memory_norm is not model.vlm_termination_bottleneck.memory_norm
    model.flow_loss(torch.randn(2, 3, 7), state, ids, code, uv, banks).mean().backward()
    assert model.bottleneck_memory_norm.weight.grad.abs().sum() > 0
    assert model.vlm_termination_bottleneck.memory_norm.weight.grad is None


def test_termination_normalizes_detached_vlm_features_like_pi05():
    branch = adapter.DetachedTermination(2, 16)
    layers = [torch.randn(2, 9, 16, requires_grad=True) for _ in range(2)]
    keep = torch.ones(2, 9, dtype=torch.bool)
    expected = branch(layers, keep)
    shifted = branch([x + 10 for x in layers], keep)
    torch.testing.assert_close(expected, shifted, atol=2e-6, rtol=1e-5)
    expected.square().mean().backward()
    assert all(x.grad is None for x in layers)
    assert branch.memory_norm.weight.grad.abs().sum() > 0


def test_termination_reader_matches_pi05_with_identical_weights():
    from lerobot.policies.skill_expert.detached_termination import DetachedLayerwiseTerminationBottleneck
    groot = adapter.DetachedTermination(2, 16)
    pi05 = DetachedLayerwiseTerminationBottleneck(16, 2)
    with torch.no_grad():
        pi05.queries.copy_(groot.queries)
        pi05.memory_norm.load_state_dict(groot.memory_norm.state_dict())
        pi05.head.load_state_dict(groot.head.state_dict())
        for source, target in zip(groot.readers, pi05.readers, strict=True):
            for first, second in ((source.norm, target.cross_norm), (source.cross, target.cross_attention),
                                  (source.self_norm, target.self_norm), (source.self_attn, target.self_attention),
                                  (source.mlp[0], target.mlp_norm), (source.mlp[1], target.mlp[0]),
                                  (source.mlp[3], target.mlp[2])):
                second.load_state_dict(first.state_dict())
    layers = [torch.randn(2, 9, 16) for _ in range(2)]
    valid = torch.ones(2, 9, dtype=torch.bool)
    valid[1, -2:] = False
    latent = pi05.initial(2)
    for index, hidden in enumerate(layers):
        latent = pi05.step(index, latent, hidden, valid)
    torch.testing.assert_close(groot(layers, valid), pi05.readout(latent), rtol=0, atol=0)


def test_proprio_adaln_starts_as_identity_without_changing_shared_rng():
    torch.manual_seed(9)
    baseline = adapter.DetachedTermination(2, 16)
    baseline_rng = torch.random.get_rng_state().clone()
    torch.manual_seed(9)
    conditioned = adapter.DetachedTermination(2, 16, proprio_conditioning='adaln')
    assert torch.equal(baseline_rng, torch.random.get_rng_state())
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, conditioned.state_dict()[key], rtol=0, atol=0)
    layers = [torch.randn(2, 9, 16, requires_grad=True) for _ in range(2)]
    valid = torch.ones(2, 9, dtype=torch.bool)
    state = torch.randn(2, 8, requires_grad=True)
    output = conditioned(layers, valid, state)
    torch.testing.assert_close(output, baseline(layers, valid), rtol=0, atol=0)
    output.square().mean().backward()
    assert state.grad is None and all(x.grad is None for x in layers)
    assert conditioned.proprio_modulators[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match='requires current normalized proprio'):
        conditioned(layers, valid)


def test_proprio_adaln_current_and_past_only_train_private_branch(monkeypatch):
    from dataclasses import replace
    config = replace(policy_config(), vlm_termination_proprio_conditioning='adaln')
    model = tiny(monkeypatch, options=config).eval()
    for affine in model.vlm_termination_bottleneck.proprio_modulators:
        nn.init.normal_(affine.weight, std=.01)
    images = [torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)]
    code, uv = torch.tensor([1, 4]), torch.zeros(2, 2)
    state = torch.randn(2, 8, requires_grad=True)
    banks, _ = model.observe(images, code, uv, state)
    prompts = list(model.vlm.last_texts)
    logits, cache = model.take_vlm_termination_outputs()
    goal = torch.cat((uv, torch.ones(2, 1), torch.zeros(2, 3)), dim=-1)
    past = model.vlm_termination_from_image_tokens(cache, state, code, goal)
    torch.testing.assert_close(logits, past, rtol=0, atol=0)
    rows = torch.tensor([1, 0])
    reordered = model.vlm_termination_from_image_tokens(cache[rows], state[rows], code[rows], goal[rows])
    # Batch reordering can change the CPU GEMM accumulation order.
    torch.testing.assert_close(reordered, logits[rows], rtol=1e-5, atol=1e-6)
    changed_banks, _ = model.observe(images, code, uv, state.flip(1))
    changed, _ = model.take_vlm_termination_outputs()
    assert model.vlm.last_texts == prompts  # Proprio never enters the VLM.
    for old, new in zip(banks, changed_banks, strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    assert not torch.allclose(changed, logits)
    (logits.square().mean() + past.square().mean()).backward()
    assert state.grad is None
    assert all(p.grad is None for p in model.vlm.parameters())
    assert all(p.grad is None for p in model.expert.parameters())
    assert all(p.grad is None for p in model.bottlenecks.parameters())
    assert model.vlm_termination_bottleneck.proprio_encoder[0].weight.grad.abs().sum() > 0


def test_skill_uv_conditioning_only_changes_early_expert_inputs(monkeypatch):
    model = tiny(monkeypatch)
    # Zero-init projections intentionally preserve the initial motion prior;
    # activate them to exercise the learned skill/UV conditioning paths.
    nn.init.normal_(model.skill_projection[-1].weight)
    nn.init.normal_(model.uv_projection[-1].weight)
    banks, uv, code, state, ids = inputs(model)
    conditions, normalized, attentions = [], [], []
    handles = []
    for layer in model.expert.model.transformer_blocks:
        handles.append(layer.norm1.register_forward_pre_hook(
            lambda _module, args: conditions.append(args[1].detach().clone())))
        handles.append(layer.norm1.register_forward_hook(
            lambda _module, _args, output: normalized.append(output.detach().clone())))
        handles.append(layer.attn1.register_forward_pre_hook(
            lambda _module, args: attentions.append(args[0].detach().clone())))
    time = torch.tensor([100, 200])
    model.velocity(torch.randn(2, 3, 7), state, ids, time, code, uv, banks)
    for handle in handles:
        handle.remove()
    time_only = model.expert.model.timestep_encoder(time)
    early = time_only + model.uv_projection(uv.float()).to(time_only.dtype)
    for index, condition in enumerate(conditions):
        torch.testing.assert_close(condition, early if index < model.split else time_only)
    # The first cross block leaves all normalized tokens untouched; the first
    # self block adds skill only to action tokens, preserving native proprio.
    assert len(attentions) == model.depth
    skill = model.skill_projection(model.coordinates(code))
    for index, attention in enumerate(attentions):
        expected = normalized[index]
        if index < model.split and index % 2 == 1:
            expected = torch.cat((expected[:, :1], expected[:, 1:] + skill[:, None]), dim=1)
        torch.testing.assert_close(attention, expected)


@pytest.mark.parametrize("grid", [7, 14])
def test_wrist_gripper_exclusion_uses_the_cropped_grid(monkeypatch, grid):
    from lerobot.policies.skill_groot import policy as implementation
    # Row0: same pre-crop cell -> different cropped cells, keep supervision.
    # Row1: different pre-crop cells -> same cropped cell, exclude trivial goal.
    # Row2: the native crop removes the goal entirely.
    goal = torch.tensor([[98.5, 80.], [97., 80.], [3., 80.]])
    gripper = torch.tensor([[96.5, 80.], [95., 80.], [95., 80.]])
    projections = iter([(goal, torch.ones(3)), (gripper, torch.ones(3))])
    monkeypatch.setattr(implementation, "project_into_wrist", lambda *args, **kwargs: next(projections))
    monkeypatch.setattr(implementation, "camera_for_batch", lambda batch: None)
    cache = adapter.CameraMemory([], [torch.full((3, 2), 13.), torch.full((3, 2), 13.)])
    batch = {"skill_decoder_state": torch.zeros(3, 8), "skill_end_state": torch.zeros(3, 8)}
    _, valid = implementation.cropped_wrist_target(batch, cache, grid)
    assert valid.tolist() == [True, False, False]


def test_separate_visual_tokens_can_learn_from_condition_tokens():
    torch.manual_seed(1)
    bottle = adapter.Bottleneck(2, 16, width=16, separate=True)
    layers = [torch.randn(1, 9, 16, requires_grad=True) for _ in range(2)]
    valid = torch.ones(1, 9, dtype=torch.bool)
    image = valid.clone()
    image[:, -1] = False
    cameras = [image.clone(), image.clone()]
    cameras[0][:, 4:] = False
    cameras[1][:, :4] = False
    visual, _ = bottle(layers, valid, image, cameras)
    visual[:, :3].square().mean().backward()
    assert layers[-1].grad[:, -1].abs().sum() > 0


def test_ft_freezes_motion_core_but_keeps_adaptation_trainable(monkeypatch):
    model = tiny(monkeypatch, freeze=True)
    model.train()
    assert not model.expert.training
    assert not any(p.requires_grad for p in model.expert.parameters())
    assert not any(p.requires_grad for p in model.expert.model.parameters())
    assert not any(p.requires_grad for p in model.expert.action_decoder.parameters())
    banks, uv, code, state, ids = inputs(model)
    loss = model.flow_loss(torch.randn(2, 3, 7), state, ids, code, uv, banks).mean()
    loss = loss + model.flow_loss(torch.randn(2, 5, 7), state, ids, code, uv, banks, planner=True).mean()
    loss.backward()
    assert all(p.grad is None for p in model.expert.model.parameters())
    assert model.vlm.image_input.weight.grad.abs().sum() > 0
    assert model.bottlenecks[0].queries.grad.abs().sum() > 0


@pytest.mark.parametrize("variant", ["groot_integrate", "groot_seperate"])
def test_fullskill_slots_have_order_while_legacy_checkpoints_stay_unchanged(monkeypatch, variant):
    model = tiny(monkeypatch, variant).eval()
    banks, uv, code, state, _ = inputs(model)
    plan = torch.randn(2, 5, 7)
    time = torch.tensor([100, 500])
    order = torch.tensor([3, 0, 4, 1, 2])
    with torch.no_grad():
        output = model.plan_velocity(plan, state, time, code, uv, banks)
        permuted = model.plan_velocity(plan[:, order], state, time, code, uv, banks)
        # This failed with the old position-free path: shuffling trajectory
        # slots only shuffled outputs, so no slot could learn early vs late.
        assert (output[:, order] - permuted).abs().max() > 1e-5
        model.config.groot_fullskill_position_encoding = "legacy_none"
        output = model.plan_velocity(plan, state, time, code, uv, banks)
        permuted = model.plan_velocity(plan[:, order], state, time, code, uv, banks)
        torch.testing.assert_close(output[:, order], permuted, rtol=1e-5, atol=1e-6)


def test_termination_current_and_reconditioned_paths_match_and_targets_follow_selected_skill(monkeypatch):
    from lerobot.policies.skill_expert.vlm_termination import vlm_termination_loss
    from lerobot.policies.skillVLA.vlm_termination_supervision import (
        DISTANCE, TERMINAL, PAST_CODES, PAST_VALID, PAST_UV, PAST_DISTANCE, PAST_TERMINAL,
        termination_conditions, termination_targets)
    model = tiny(monkeypatch).eval()
    images = [torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)]
    code, uv = torch.tensor([4, 7]), torch.tensor([[.2, -.3], [-.4, .1]])
    model.observe(images, code, uv)
    logits, cache = model.take_vlm_termination_outputs()
    goal = torch.cat((uv, torch.ones(2, 1), torch.zeros(2, 3)), -1)
    other = model.vlm_termination_from_image_tokens(cache, torch.randn(2, 8), code, goal)
    torch.testing.assert_close(logits, other, rtol=0, atol=0)
    # The same cached crop must be used for the past-skill prefix in training,
    # even when training's native crop is random. Proprio never enters it.
    model.train()
    model.observe(images, code, uv)
    logits, cache = model.take_vlm_termination_outputs()
    torch.testing.assert_close(
        logits, model.vlm_termination_from_image_tokens(cache, None, code, goal), rtol=0, atol=0)
    # Frame 103 holds A late in row0 but B normally in row1: A is already
    # complete and B is not. Extra conditions supply the opposite supervision.
    d0, _, _ = termination_conditions(103, 0, [0, 100], [100, 100], [4, 7], 10, episode_length=200)
    d1, _, _ = termination_conditions(103, 1, [0, 100], [100, 100], [4, 7], 10, episode_length=200)
    target, valid = termination_targets(torch.tensor([d0, d1]), sigma=1, post_end_steps=10)
    assert target.tolist() == [1., 0.] and valid.all()
    model.take_vlm_termination_outputs = lambda: (logits, cache)
    observed = []
    recondition = model.vlm_termination_from_image_tokens
    def record(memory, state, selected, goals):
        observed.append((selected.clone(), goals[:, :2].clone(), memory.offsets[0].clone()))
        return recondition(memory, state, selected, goals)
    monkeypatch.setattr(model, "vlm_termination_from_image_tokens", record)
    batch = {DISTANCE: torch.tensor([d0, d1]), TERMINAL: torch.zeros(2, dtype=torch.bool),
             PAST_VALID: torch.ones(2, 1, dtype=torch.bool), PAST_CODES: code.flip(0)[:, None],
             PAST_UV: uv.flip(0)[:, None], PAST_DISTANCE: torch.tensor([[d1], [d0]]),
             PAST_TERMINAL: torch.zeros(2, 1, dtype=torch.bool)}
    config = SimpleNamespace(vlm_termination_target_sigma=1., vlm_termination_post_end_steps=10,
                             vlm_termination_positive_weight=2.)
    loss, _ = vlm_termination_loss(model, config, batch, torch.zeros(2, 8))
    assert torch.isfinite(loss).all()
    assert observed[0][0].tolist() == [7, 4]
    torch.testing.assert_close(observed[0][1], uv.flip(0))
    torch.testing.assert_close(observed[0][2], cache.offsets[0])
    loss.mean().backward()
    assert all(p.grad is None for p in model.vlm.parameters())
    assert all(p.grad is None for p in model.expert.parameters())
    assert all(p.grad is None for p in model.bottlenecks.parameters())
    assert model.vlm_termination_bottleneck.head[-1].weight.grad.abs().sum() > 0


def test_eval_camera_crop_preserves_uv_geometry():
    cache = adapter.crop_cameras([torch.rand(2, 3, 256, 256)], training=False)
    torch.testing.assert_close(cache.uv(torch.zeros(2, 2)), torch.zeros(2, 2))
    point = torch.tensor([[13 / 128 - 1, 13 / 128 - 1]] * 2)
    torch.testing.assert_close(cache.uv(point), -torch.ones(2, 2))
    torch.testing.assert_close(cache.inverse_uv(cache.uv(point)), point)


def test_uv_text_bins_match_pi05_including_rounding_and_clipping(monkeypatch):
    from lerobot.policies.skill_expert.pi05_vlm_vision import conditioning_prompts
    model = tiny(monkeypatch)
    uv = torch.tensor([[-1., 1.], [0., 0.], [-1.2, 1.2], [.5, -.5],
                       [2 * 40.5 / 255 - 1, 2 * 41.5 / 255 - 1]])
    before = uv.clone()
    codes = torch.tensor([0, 1, 2, 3, 4])
    pi05 = conditioning_prompts(torch.zeros(5, 8), model.coordinates(codes), uv, torch.ones(5, 1))
    groot = model.prompts(codes, uv)
    prefix = 'Gripper goal in top-view image: '
    for first, second in zip(pi05, groot, strict=True):
        expected = first.split(prefix)[1].split(',')[0]
        actual = second.split(prefix)[1].rstrip(';')
        assert actual == expected
        assert '.' not in actual
    assert groot[0].endswith('0 255;')
    assert groot[1].endswith('128 128;')
    assert groot[2].endswith('0 255;')
    torch.testing.assert_close(uv, before, rtol=0, atol=0)
    with pytest.raises(ValueError, match='must be finite'):
        model.prompts(torch.tensor([0]), torch.tensor([[float('nan'), 0.]]))


def test_current_and_past_termination_share_cropped_uv_bins(monkeypatch):
    model = tiny(monkeypatch).eval()
    images = [torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)]
    codes, uv = torch.tensor([1, 4]), torch.tensor([[.123456, -.234567], [-.345678, .456789]])
    _, expert_uv = model.observe(images, codes, uv)
    current_text = list(model.vlm.last_texts)
    _, cache = model.take_vlm_termination_outputs()
    torch.testing.assert_close(expert_uv, cache.uv(uv), rtol=0, atol=0)
    expected = ((expert_uv.clamp(-1, 1) + 1) * (255 / 2)).round().long().tolist()
    for text, (u, v) in zip(current_text, expected, strict=True):
        assert text.endswith(f'{u} {v};')
    goal = torch.cat((uv, torch.ones(2, 1), torch.zeros(2, 3)), dim=-1)
    model.vlm_termination_from_image_tokens(cache, None, codes, goal)
    assert model.vlm.last_texts == current_text


def test_video_capture_exports_groot_heads_without_changing_forward(monkeypatch):
    from lerobot.policies.skill_expert.bottleneck_video import capture_bottleneck
    model = tiny(monkeypatch).eval()
    images = [torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)]
    code, uv = torch.tensor([1, 4]), torch.zeros(2, 2)
    with torch.no_grad():
        expected, expected_uv = model.observe(images, code, uv)
        rng = torch.random.get_rng_state().clone()
        with capture_bottleneck(model) as capture:
            actual, actual_uv = model.observe(images, code, uv)
        assert set(capture["outputs"]) == {"lower", "upper"}
        for values in capture["outputs"].values():
            assert values["xyz_normalized"].shape == (2, 3)
            for field in ("top_patch_box_uv", "wrist_patch_box_uv"):
                box = torch.from_numpy(values[field])
                assert box.shape == (2, 4)
                # Native 230/256 center crop must be undone for raw video.
                assert box.abs().max() <= 230 / 256 + 1e-6
        for before, after in zip(expected, actual, strict=True):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        torch.testing.assert_close(expected_uv, actual_uv, rtol=0, atol=0)
        assert torch.equal(rng, torch.random.get_rng_state())


def test_checkpoint_load_stages_on_cpu_and_preserves_strict_weights(monkeypatch, tmp_path):
    from safetensors.torch import save_model
    from lerobot.policies import pretrained
    from lerobot.policies.skill_groot.policy import GrootSkillExpertPolicy

    source, target = nn.Linear(3, 2), nn.Linear(3, 2)
    checkpoint = str(tmp_path / "model.safetensors")
    save_model(source, checkpoint)
    original = pretrained.load_model_as_safetensor
    devices = []

    def recorded_load(model, filename, **kwargs):
        devices.append(kwargs.get("device"))
        return original(model, filename, **kwargs)

    monkeypatch.setattr(pretrained, "load_model_as_safetensor", recorded_load)
    restored = GrootSkillExpertPolicy._load_as_safetensor(target, checkpoint, "cuda:0", True)
    assert devices == ["cpu"]
    assert restored is target
    for name, value in source.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        GrootSkillExpertPolicy._load_as_safetensor(nn.Linear(4, 2), checkpoint, "cuda:0", True)


def policy_config():
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.configs.uv_fullskill import DUAL_BOTTLENECK_TERM_DETACH_LABEL, UV_BSPLINE_REVISIONS
    from lerobot.policies.skill_expert.configuration_skill_expert import SkillExpertConfig
    label = DUAL_BOTTLENECK_TERM_DETACH_LABEL
    return SkillExpertConfig(
        device="cpu", skillvla_backbone="groot_integrate", groot_training_revision="legacy_v0", visual_bottleneck_width=256,
        visual_bottleneck_tokens=100,
        architecture="layerwise_cond_bottleneck", architecture_label=label,
        vision_conditioning_mode="layerwise_cond_bottleneck_cross_attention",
        architecture_revision=UV_BSPLINE_REVISIONS[label], visual_bridge_last_n_layers=9,
        skill_flow_enabled=False, skill_flow_max_length=0, vlm_termination_enabled=True,
        chunk_end_state_q01=[-1.] * 8, chunk_end_state_q99=[1.] * 8,
        skill_fsq_levels=[3, 3, 3], skill_vocab_size=27, bspline_tokens=5,
        chunk_size=3, n_action_steps=2,
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (8,)),
            "observation.images.image": PolicyFeature(FeatureType.VISUAL, (3, 32, 32)),
            "observation.images.wrist_image": PolicyFeature(FeatureType.VISUAL, (3, 32, 32))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
    )


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("variant", ["groot_integrate", "groot_seperate"])
def test_gated_bridge_replaces_only_cross_slots_and_trains_both_banks(monkeypatch, checkpointing, variant):
    from dataclasses import replace
    config = replace(policy_config(), skillvla_backbone=variant,
                     groot_bottleneck_bridge="gated", gradient_checkpointing=checkpointing)
    assert config.bspline_gripper_action is False and config.skill_plan_state_dim == 8
    model = tiny(monkeypatch, options=config)
    blocks = model.expert.model.transformer_blocks
    assert all(isinstance(block.attn1, nn.Identity) for block in blocks[::2])
    assert all(not isinstance(block.attn1, nn.Identity) for block in blocks[1::2])
    assert len(model.bottleneck_bridges) == 2
    for bridge in model.bottleneck_bridges:
        assert bridge.general_attention is not bridge.aux_attention
        assert len(bridge.general_gates) == model.split // 2
        torch.testing.assert_close(bridge.general_gates, torch.full_like(bridge.general_gates, .01))
        torch.testing.assert_close(bridge.aux_gates, torch.full_like(bridge.aux_gates, .01))
    banks, uv, code, state, ids = inputs(model)
    plan = model.flow_loss(torch.randn(2, 5, 8), state, ids, code, uv, banks, planner=True).mean()
    assert torch.autograd.grad(plan, model.bottleneck_bridges[1].general_gates,
                               allow_unused=True, retain_graph=True)[0] is None
    action = model.flow_loss(torch.randn(2, 3, 7), state, ids, code, uv, banks).mean()
    (action + plan).backward()
    for bridge in model.bottleneck_bridges:
        for parameter in bridge.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
    assert model.vlm.image_input.weight.grad.abs().sum() > 0
    assert model.bottlenecks[0].queries.grad.abs().sum() > 0


def test_separate_gated_bridge_masks_condition_and_visual_reads_without_nan():
    from lerobot.policies.skill_groot.bridge import GatedBottleneckBridge
    bridge = GatedBottleneckBridge(16, 24, heads=4, slots=2, gate_init=.01,
                                  allow_missing_aux=True)
    query, memory = torch.randn(2, 4, 16), torch.randn(2, 100, 24)
    keep = torch.ones(2, 100, dtype=torch.bool)
    keep[0, :50] = False  # condition slot: 50 condition, no aux
    keep[1, 50:] = False  # visual slot: 47 general + 3 aux
    result = bridge(query, memory, keep, 0)
    assert torch.isfinite(result).all()
    changed = memory.clone()
    changed[0, :50] += 100
    changed[1, 50:] -= 100
    torch.testing.assert_close(result, bridge(query, changed, keep, 0), rtol=0, atol=0)
    calls = []
    handle = bridge.aux_attention.register_forward_pre_hook(lambda _module, args: calls.append(len(args[0])))
    result = bridge(query, memory, keep, 0)
    handle.remove()
    assert calls == [1]  # only the visual row is sent through the aux reader
    result.square().mean().backward()
    assert bridge.general_attention.q_proj_weight.grad.abs().sum() > 0
    assert bridge.aux_attention.q_proj_weight.grad.abs().sum() > 0


def test_separate_gated_expert_retains_alternating_memory_masks(monkeypatch):
    from dataclasses import replace
    model = tiny(monkeypatch, options=replace(policy_config(),
        skillvla_backbone="groot_seperate", groot_bottleneck_bridge="gated"))
    banks, uv, code, state, ids = inputs(model)
    masks, handles = [], []
    for bridge in model.bottleneck_bridges:
        handles.append(bridge.register_forward_pre_hook(lambda _module, args: masks.append(args[2].clone())))
    model.velocity(torch.randn(2, 3, 7), state, ids, torch.tensor([100, 200]), code, uv, banks)
    for h in handles: h.remove()
    assert len(masks) == model.depth // 2
    for slot, keep in enumerate(masks):
        assert keep.sum(-1).tolist() == [50, 50]
        assert bool(keep[:, :50].all()) == (slot % 2 == 1)
        assert bool(keep[:, 50:].all()) == (slot % 2 == 0)


def test_gated_bridge_zero_gates_block_memory_and_restore_small_nonzero_reads():
    from lerobot.policies.skill_groot.bridge import GatedBottleneckBridge
    bridge = GatedBottleneckBridge(16, 24, heads=4, slots=2, gate_init=0)
    query, memory = torch.randn(2, 4, 16), torch.randn(2, 100, 24)
    keep = torch.ones(2, 100, dtype=torch.bool)
    assert torch.equal(bridge(query, memory, keep, 0), torch.zeros_like(query))
    with torch.no_grad():
        bridge.general_gates.fill_(.01)
    general = bridge(query, memory, keep, 0)
    changed = memory.clone(); changed[:, :3] += 10
    torch.testing.assert_close(general, bridge(query, changed, keep, 0), rtol=0, atol=0)
    changed = memory.clone(); changed[:, 3:] += 10
    assert not torch.allclose(general, bridge(query, changed, keep, 0))
    with torch.no_grad():
        bridge.general_gates.zero_(); bridge.aux_gates.fill_(.01)
    aux = bridge(query, memory, keep, 0)
    torch.testing.assert_close(aux, bridge(query, changed, keep, 0), rtol=0, atol=0)


def test_gated_bridge_remains_trainable_with_frozen_ft_expert(monkeypatch):
    from dataclasses import replace
    config = replace(policy_config(), groot_bottleneck_bridge="gated",
                     newtask_ft_enabled=True, newtask_ft_freeze_expert=True)
    model = tiny(monkeypatch, options=config)
    assert all(p.requires_grad for p in model.bottleneck_bridges.parameters())
    assert all(not p.requires_grad for p in model.expert.model.parameters())


@pytest.mark.parametrize('proprio', ['none', 'adaln'])
@pytest.mark.parametrize('variant', ['groot_integrate', 'groot_seperate'])
@pytest.mark.parametrize('bf16', [False, True])
@pytest.mark.parametrize('uv_conditioning', ['attention', 'attention_ffn'])
def test_policy_loss_and_saved_checkpoint_roundtrip(monkeypatch, tmp_path, proprio, variant, bf16, uv_conditioning):
    from lerobot.policies.skill_groot import policy as implementation
    from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy
    from lerobot.policies.skillVLA.vlm_termination_supervision import (
        DISTANCE, TERMINAL, PAST_CODES, PAST_VALID, PAST_UV, PAST_UV_VALID, PAST_TERMINAL, PAST_DISTANCE)
    config = policy_config()
    config.vlm_termination_proprio_conditioning = proprio
    config.skillvla_backbone = variant
    config.groot_use_bf16 = bf16
    config.groot_uv_conditioning = uv_conditioning
    monkeypatch.setattr(implementation, "GrootSkillModel", lambda cfg: tiny(monkeypatch, options=cfg))
    policy = implementation.GrootSkillExpertPolicy(config)
    dtypes = []
    policy.model.plan_input.register_forward_hook(lambda _module, _args, value: dtypes.append(value.dtype))
    batch = {
        "observation.state": torch.randn(2, 8), "skill_decoder_state": torch.randn(2, 8),
        "observation.images.image": torch.rand(2, 3, 32, 32),
        "observation.images.wrist_image": torch.rand(2, 3, 32, 32),
        "action": torch.randn(2, 3, 7), "skill_code": torch.tensor([1, 4]),
        "skill_code_true": torch.tensor([2, 5]),  # unjittered skill must not override selected code
        "skill_focus_uv": torch.zeros(2, 2), "skill_end_state": torch.randn(2, 8),
        "skill_end_state_valid": torch.ones(2, dtype=torch.bool),
        "skill_bspline_states": torch.randn(2, 5, 8),
        DISTANCE: torch.tensor([1., -1.]), TERMINAL: torch.zeros(2, dtype=torch.bool),
        PAST_CODES: torch.tensor([[0], [1]]), PAST_VALID: torch.tensor([[True], [False]]),
        PAST_UV: torch.zeros(2, 1, 2), PAST_UV_VALID: torch.ones(2, 1, dtype=torch.bool),
        PAST_DISTANCE: torch.full((2, 1), -1.), PAST_TERMINAL: torch.zeros(2, 1, dtype=torch.bool),
    }
    torch.testing.assert_close(policy._inputs(batch)[2], batch["skill_code"])
    loss, metrics = policy(batch)
    assert torch.isfinite(loss)
    assert loss.dtype == torch.float32
    assert dtypes == [torch.bfloat16 if bf16 else torch.float32]
    assert all(p.dtype == torch.float32 for p in policy.parameters())
    assert all(name in metrics for name in ("action_loss", "bspline/loss", "vlm_termination/loss"))
    # The same W&B panels must expose actual objective components on either
    # backbone; a missing patch loss used to be hidden by accuracy-only logs.
    assert metrics["bspline/weighted"] == pytest.approx(config.bspline_loss_weight * metrics["bspline/loss"])
    assert metrics["planner/flow_loss"] == metrics["bspline/loss"]
    assert metrics["bspline/read_enabled"] == 0
    assert metrics["action_loss"] == pytest.approx(sum(
        metrics[f"action_component/{name}_loss"] * width
        for name, width in [("translation", 3), ("rotation", 3), ("gripper", 1)]
    ) / 7)
    assert any(key.startswith("flow_timestep/") for key in metrics)
    for tower in ("lower", "upper"):
        for name in ("agent_patch", "wrist_patch", "agent_end_state"):
            assert metrics[f"vision_aux/{tower}/{name}/weighted"] == pytest.approx(
                metrics[f"vision_aux/{tower}/{name}/weight"] * metrics[f"vision_aux/{tower}/{name}/raw_loss"])
            assert metrics[f"{name}/raw_loss"] == pytest.approx(.5 * (
                metrics[f"vision_aux/lower/{name}/raw_loss"] + metrics[f"vision_aux/upper/{name}/raw_loss"]))
    assert metrics["patch_alignment/loss"] == pytest.approx(sum(
        metrics[f"{name}/weighted"] for name in ("agent_patch", "wrist_patch", "agent_end_state")))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.dtype == torch.float32
               for p in policy.parameters() if p.grad is not None)
    assert policy.model.vlm.image_input.weight.grad.abs().sum() > 0
    assert policy.isolated_main_optimizer_grad_groups()["vlm_termination"]
    policy.save_pretrained(tmp_path)
    restored = SkillExpertPolicy.from_pretrained(tmp_path)
    assert isinstance(restored, implementation.GrootSkillExpertPolicy)
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    assert restored.config.vlm_termination_proprio_conditioning == proprio
    assert restored.config.groot_use_bf16 == bf16
    assert restored.config.groot_uv_conditioning == uv_conditioning
    restored.eval()
    assert restored.predict_action_chunk(batch).shape == (2, 3, 7)
    assert restored.predict_termination_probability(batch).shape == (2,)
    assert restored.model.skill_predictor is None
    # Overlay uses GR00T's trained auxiliary flow, including subset video slots.
    plan = restored.predict_independent_plan_for_visualization(batch, batch_indices=[1])
    assert plan.shape == (1, 5, config.skill_plan_state_dim)
    assert torch.isfinite(plan).all()
    # Historical weights remain readable without silently applying a newly
    # ordered trajectory sampler. An explicit contradictory config is rejected.
    import json
    path = tmp_path / "config.json"
    old = json.loads(path.read_text())
    assert old.pop("groot_fullskill_position_encoding") == "native_v1"
    old.pop("groot_use_bf16")
    path.write_text(json.dumps(old))
    legacy = SkillExpertPolicy.from_pretrained(tmp_path)
    assert legacy.config.groot_fullskill_position_encoding == "legacy_none"
    assert legacy.config.groot_use_bf16 is False
    with pytest.raises(ValueError, match="position encoding mismatch"):
        SkillExpertPolicy.from_pretrained(tmp_path, config=config)


@pytest.mark.parametrize("source_dtype", ["bfloat16", "float32"])
def test_external_pi05_predictor_keeps_its_backbone(monkeypatch, tmp_path, source_dtype):
    import json
    from lerobot.policies.skill_groot import policy as implementation
    from lerobot.policies.skill_expert import modeling_skill_expert as shared
    config = policy_config()
    config.dtype = "float32"
    monkeypatch.setattr(implementation, "GrootSkillModel", lambda cfg: tiny(monkeypatch, options=cfg))
    policy = implementation.GrootSkillExpertPolicy(config)
    config.save_pretrained(tmp_path)
    source = json.loads((tmp_path / "config.json").read_text())
    source.update(skillvla_backbone="pi05", train_skill_predictor=True, dtype=source_dtype)
    (tmp_path / "config.json").write_text(json.dumps(source))

    class Predictor(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.weight = nn.Parameter(torch.ones(1))

    monkeypatch.setattr(shared, "FrozenVLMSkillPredictor", Predictor)
    monkeypatch.setattr(shared, "_load_complete_predictor_parameters", lambda *args: 1)
    policy.load_external_skill_predictor(tmp_path)
    assert policy.config.skillvla_backbone == "groot_integrate"
    assert policy.model.skill_predictor.config.skillvla_backbone == "pi05"
    assert policy.config.dtype == "float32"
    assert policy.model.skill_predictor.config.dtype == source_dtype
    expected_dtype = torch.bfloat16 if source_dtype == "bfloat16" else torch.float32
    assert policy.model.skill_predictor.weight.dtype == expected_dtype
    assert next(policy.model.bottlenecks.parameters()).dtype == torch.float32
    assert not policy.model.skill_predictor.training
    assert not policy.model.skill_predictor.weight.requires_grad


@pytest.mark.parametrize('revision', ['legacy_v0', 'memorynorm_crop_v1'])
def test_historical_checkpoint_retains_original_memories_and_decimal_uv(monkeypatch, tmp_path, revision):
    import json
    from dataclasses import replace
    from lerobot.policies.skill_groot import policy as implementation
    from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy
    monkeypatch.setattr(implementation, "GrootSkillModel", lambda cfg: tiny(monkeypatch, options=cfg))
    config = replace(policy_config(), groot_vsa_adapter_revision=revision)
    original = implementation.GrootSkillExpertPolicy(config).eval()
    norm = nn.Identity if revision == 'legacy_v0' else nn.LayerNorm
    assert isinstance(original.model.bottleneck_memory_norm, norm)
    assert isinstance(original.model.vlm_termination_bottleneck.memory_norm, norm)
    original.save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    saved = json.loads(path.read_text())
    if revision == 'legacy_v0':
        saved.pop("groot_vsa_adapter_revision")
    path.write_text(json.dumps(saved))
    restored = SkillExpertPolicy.from_pretrained(tmp_path)
    assert restored.config.groot_vsa_adapter_revision == revision
    assert restored.model.prompts(torch.tensor([1]), torch.tensor([[.1, -.2]]))[0].endswith('0.100000 -0.200000;')
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="adapter revision mismatch"):
        SkillExpertPolicy.from_pretrained(tmp_path, config=policy_config())


def test_historical_readout_and_attention_heads_are_not_silently_changed(monkeypatch, tmp_path):
    import json
    from dataclasses import replace
    from lerobot.policies.skill_groot import policy as implementation
    from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy
    monkeypatch.setattr(implementation, "GrootSkillModel", lambda cfg: tiny(monkeypatch, options=cfg))
    config = replace(policy_config(), groot_bottleneck_readout_revision="legacy_v0")
    original = implementation.GrootSkillExpertPolicy(config).eval()
    assert isinstance(original.model.plan_head[2], nn.SiLU)
    assert original.model.bottlenecks[0].readers[0].cross.num_heads == 8
    original.save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    saved = json.loads(path.read_text())
    saved.pop("groot_bottleneck_readout_revision")
    saved.pop("groot_uv_conditioning")
    path.write_text(json.dumps(saved))
    restored = SkillExpertPolicy.from_pretrained(tmp_path).eval()
    assert restored.config.groot_bottleneck_readout_revision == "legacy_v0"
    assert restored.config.groot_uv_conditioning == "attention"
    assert isinstance(restored.model.plan_head[2], nn.SiLU)
    assert restored.model.bottlenecks[0].readers[0].cross.num_heads == 8
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="bottleneck/readout revision mismatch"):
        SkillExpertPolicy.from_pretrained(tmp_path, config=policy_config())


@pytest.mark.parametrize('variant', ['groot_integrate', 'groot_seperate'])
def test_private_start_proprio_preserves_groot_banks_and_detaches_inputs(monkeypatch, variant):
    from dataclasses import replace
    config = replace(policy_config(), skillvla_backbone=variant)
    baseline = tiny(monkeypatch, options=config)
    model = tiny(monkeypatch, options=replace(config, vlm_termination_start_proprio=True))
    shared = dict(baseline.named_parameters())
    for name, value in model.named_parameters():
        if name in shared:
            torch.testing.assert_close(value, shared[name], atol=0, rtol=0)
    start = torch.randn(2, 8, requires_grad=True)
    model._termination_start_state = start
    images = [torch.rand(2, 3, 32, 32) for _ in range(2)]
    code, uv = torch.tensor([1, 4]), torch.zeros(2, 2)
    # Native training crops/front-end dropout must use the same draws when
    # checking that the new private Term input leaves VSA outputs unchanged.
    rng = torch.random.get_rng_state()
    expected, _ = baseline.observe(images, code, uv)
    torch.random.set_rng_state(rng)
    actual, _ = model.observe(images, code, uv)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    logits, memory = model.take_vlm_termination_outputs()
    goal = torch.zeros(2, 6)
    deployed = model.vlm_termination_from_image_tokens(memory, None, code, goal, start_state=start)
    torch.testing.assert_close(logits, deployed, atol=0, rtol=0)
    changed = model.vlm_termination_from_image_tokens(memory, None, code, goal, start_state=start + 2)
    assert not torch.allclose(changed, logits)
    logits.square().mean().backward()
    assert model.vlm_termination_bottleneck.start_encoder[0].weight.grad.abs().sum() > 0
    assert start.grad is None
    assert all(p.grad is None for name, p in model.named_parameters()
               if not name.startswith('vlm_termination_bottleneck.'))
