"""SkillVLA training/inference facade using native GR00T weights and state tokens."""
from __future__ import annotations

import json
import logging
import math
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy
from lerobot.policies.skill_expert.vlm_termination import vlm_termination_loss
from lerobot.policies.skill_expert.wrist_patch_alignment import wrist_patch_alignment_loss
from lerobot.policies.skill_expert.wrist_patch_target import camera_for_batch, patch_labels, project_into_wrist
from lerobot.policies.skillVLA.dataset_skillVLA import SKILL_FOCUS_UV
from lerobot.utils.training_performance import cached_training_target, reuse_training_targets, scalar_metric
from .model import GrootSkillModel
from .contracts import aligned


def native_bf16_autocast(method):
    """Match native N1.7's FP32-parameter/BF16-compute policy boundary."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        device = next(self.model.parameters()).device
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=self.config.groot_use_bf16 and not aligned(self.config)):
            return method(self, *args, **kwargs)
    return wrapped


def cropped_wrist_target(batch, cache, grid):
    """Exclude the gripper's own cell in the grid actually seen by GR00T.

    Testing cell equality before the native crop can both discard useful
    targets and retain trivial targets that merge into the gripper cell.
    """
    state = batch["skill_decoder_state"].float()
    camera = camera_for_batch(batch)
    native_geometry = getattr(cache, "scales", None) is not None
    height, width = cache.source_sizes[1] if native_geometry else (224, 224)
    pixel, depth = project_into_wrist(
        state[:, :3], state[:, 3:6], batch["skill_end_state"][:, :3],
        camera, height=height, width=width,
    )
    gripper_pixel, gripper_depth = project_into_wrist(
        state[:, :3], state[:, 3:6], state[:, :3], camera, height=height, width=width,
    )
    extent = pixel.new_tensor([width - 1, height - 1]) if native_geometry else 224
    uv = cache.uv(2 * pixel / extent - 1, camera=1)
    gripper_uv = cache.uv(2 * gripper_pixel / extent - 1, camera=1)
    def cells(points):
        return ((points.nan_to_num().clamp(-1, 1) + 1) * .5 * grid).floor().long().clamp(0, grid - 1)
    gripper_visible = (gripper_depth > 1e-8) & torch.isfinite(gripper_uv).all(-1) & (gripper_uv.abs() <= 1).all(-1)
    same_cell = (cells(uv) == cells(gripper_uv)).all(-1) & gripper_visible
    valid = (depth > 1e-8) & torch.isfinite(uv).all(-1) & ~same_cell
    if getattr(cache, "scales", None) is None:
        valid &= (uv.abs() <= 1).all(-1)
    return uv, valid


class GrootSkillExpertPolicy(SkillExpertPolicy):
    def __init__(self, config, **kwargs):
        PreTrainedPolicy.__init__(self, config)
        if config.skillvla_backbone not in {"groot_integrate", "groot_seperate"}:
            raise ValueError("GR00T SkillVLA requires groot_integrate or groot_seperate")
        if config.visual_bottleneck_tokens != 100:
            raise ValueError("Both GR00T bottleneck designs use 100 tokens per tower")
        self.config = config
        self.newtask_dsbc_head = None
        self.model = GrootSkillModel(config).float().to(config.device)
        logging.info("GR00T SkillVLA precision: FP32 parameters, %s native compute; %s adapters",
                     "BF16" if config.groot_use_bf16 else "FP32",
                     "FP32" if aligned(config) else "legacy autocast")
        self.reset()
        self.model.vlm.configure_checkpointing(
            llm=config.gradient_checkpointing if config.vlm_checkpointing is None else config.vlm_checkpointing,
            vision=config.gradient_checkpointing if config.vision_checkpointing is None else config.vision_checkpointing)

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, *, config=None, strict=True, **kwargs):
        source = json.loads((Path(pretrained_name_or_path) / "config.json").read_text())
        if source.get("type") == "skill_expert":
            if source.get("skillvla_backbone", "pi05") not in {"groot_integrate", "groot_seperate"}:
                raise ValueError("Cannot load a pi0.5 SkillVLA checkpoint as GR00T")
            if config is not None and source["skillvla_backbone"] != config.skillvla_backbone:
                raise ValueError("GR00T integrate/seperate checkpoints cannot be interchanged")
            if config is not None and source.get("groot_training_revision", "legacy_v0") != config.groot_training_revision:
                raise ValueError("GR00T training revision mismatch; start fresh PT instead of changing saved architecture")
            saved_positions = source.get("groot_fullskill_position_encoding", "legacy_none")
            if config is not None and saved_positions != config.groot_fullskill_position_encoding:
                raise ValueError(
                    "GR00T full-skill position encoding mismatch: "
                    f"checkpoint={saved_positions}, requested={config.groot_fullskill_position_encoding}. "
                    "Start a new native_v1 PT run instead of silently changing a legacy checkpoint."
                )
            saved_adapter = source.get("groot_vsa_adapter_revision", "legacy_v0")
            if config is not None and saved_adapter != config.groot_vsa_adapter_revision:
                raise ValueError(
                    "GR00T VSA adapter revision mismatch: "
                    f"checkpoint={saved_adapter}, requested={config.groot_vsa_adapter_revision}. "
                    "Start a fresh PT run to apply the corrected VLM memory, wrist-target and UV-text contract."
                )
            saved_readout = source.get("groot_bottleneck_readout_revision", "legacy_v0")
            if config is not None and saved_readout != config.groot_bottleneck_readout_revision:
                raise ValueError(
                    "GR00T bottleneck/readout revision mismatch: "
                    f"checkpoint={saved_readout}, requested={config.groot_bottleneck_readout_revision}. "
                    "Start fresh PT to change attention heads and plan normalization."
                )
            if config is not None and source.get("groot_uv_conditioning", "attention") != config.groot_uv_conditioning:
                raise ValueError("GR00T UV conditioning mismatch; inherit the checkpoint's attention/FFN contract")
            if config is not None:
                for key, default in (("groot_bottleneck_bridge", "native"), ("groot_bridge_heads", 8),
                                     ("groot_bridge_gate_init", 0.01)):
                    if source.get(key, default) != getattr(config, key):
                        raise ValueError(f"GR00T {key} mismatch; inherit the checkpoint's bridge contract")
            if config is not None and source.get("vlm_termination_proprio_conditioning", "none") != config.vlm_termination_proprio_conditioning:
                raise ValueError("GR00T termination proprio conditioning mismatch; use the checkpoint's saved architecture")
            if config is not None and source.get("vlm_termination_start_proprio", False) != config.vlm_termination_start_proprio:
                raise ValueError("GR00T termination start-proprio mismatch; inherit the saved architecture")
            return PreTrainedPolicy.from_pretrained.__func__(cls, pretrained_name_or_path, config=config, strict=True, **kwargs)
        if config is None:
            raise ValueError("Initializing from GR00T base requires a SkillExpertConfig")
        # Constructor performs native strict pretrained loading; new modules alone are random.
        return cls(config, **kwargs)

    @classmethod
    def _load_as_safetensor(cls, model, model_file, map_location, strict):
        # The constructor already places the model on its target device. Stage
        # checkpoint tensors on CPU so loading does not allocate a second full
        # GR00T state dict on the GPU. load_state_dict copies into the existing
        # parameters without changing their dtype, values or strict validation.
        return super()._load_as_safetensor(model, model_file, "cpu", strict)

    def reset(self):
        super().reset()
        self._visualization_observation_scope = None

    def _inputs(self, batch):
        self._prepare_termination_start(batch)
        images = [batch[key] for key in self.config.skill_image_keys]
        images = [x.permute(0, 3, 1, 2) if x.shape[-1] == 3 else x for x in images]
        # skill_code is the dataset's coherent post-randomization selection;
        # skill_code_true describes the original frame and may differ from
        # the selected UV/fullskill/termination condition near a boundary.
        uv = batch[SKILL_FOCUS_UV]
        if aligned(self.config) and self.training:
            from lerobot.policies.skill_aux.terminator_uv import TOP_CAMERA
            xyz = batch["skill_end_state"][:, :3].float()
            valid = batch["skill_end_state_valid"].reshape(-1).bool()
            if not bool(valid.all() & torch.isfinite(xyz).all()):
                raise ValueError("GR00T UV conditioning requires valid finite skill endpoints")
            projection = batch[TOP_CAMERA].to(device=xyz.device, dtype=torch.float32)
            xyz = xyz + (2 * torch.rand_like(xyz) - 1) * self.config.goal_input_noise_max_m
            point = torch.cat((xyz, torch.ones_like(xyz[:, :1])), -1)
            with torch.autocast(device_type=xyz.device.type, enabled=False):
                projected = torch.bmm(projection, point[..., None]).squeeze(-1)
                if not bool((torch.isfinite(projected).all(-1) & (projected[:, 2] > 1e-8)).all()):
                    raise ValueError("GR00T noisy endpoint projection must be finite and in front of the camera")
                uv = projected[:, :2] / projected[:, 2:3]
        return images, batch["observation.state"], self._skill_code(batch), uv

    def _visual_loss(self, batch):
        cache = self.model._camera_memory
        device = batch["observation.state"].device
        goal_valid = batch["skill_end_state_valid"].to(device).reshape(-1).bool()
        top = cache.uv(batch[SKILL_FOCUS_UV])
        raw = batch["skill_decoder_state"].float()
        # Use the same physical wrist projection and validity as pi0.5 SkillVLA,
        # then map it through GR00T's camera crop before assigning patch cells.
        grid = math.isqrt(self.model._aux[0][1].shape[-1])
        if self.model.normalized_memories:
            wrist, wrist_valid = cropped_wrist_target(batch, cache, grid)
        else:
            # Preserve the original target contract for historical checkpoints.
            _, pixel, wrist_valid = patch_labels(raw[:, :3], raw[:, 3:6], batch["skill_end_state"][:, :3],
                camera_for_batch(batch), grid=grid, height=224, width=224)
            wrist = cache.uv(2 * pixel / 224 - 1, camera=1)
        total, metrics, bank_metrics = 0., {}, []
        for tower, (top_logits, wrist_logits, xyz) in enumerate(self.model._aux):
            loss = xyz.sum() * 0
            named_metrics, patch_losses = {}, []
            for name, logits, uv, valid in (("top", top_logits, top, goal_valid),
                                            ("wrist", wrist_logits, wrist, wrist_valid & goal_valid)):
                grid = math.isqrt(logits.shape[-1])
                def labels():
                    usable = valid & torch.isfinite(uv).all(-1)
                    if not aligned(self.config):
                        usable &= (uv.abs() <= 1).all(-1)
                    xy = ((uv.nan_to_num().clamp(-1, 1) + 1) * .5 * grid).floor().long().clamp(0, grid - 1)
                    return xy[:, 1] * grid + xy[:, 0], usable

                # The cache dies after this forward. Each subsequent native or
                # extra Top crop therefore gets newly transformed UV/labels.
                cell, valid = cached_training_target(cache, ('groot_patch_labels', name, grid), labels)
                term, values = wrist_patch_alignment_loss(logits, cell, valid,
                    grid=grid, sigma=self.config.wrist_patch_align_target_sigma, prefix=name)
                loss = loss + self.config.wrist_patch_align_loss_weight * term
                metrics.update({f"vision_aux/{tower}/{key}": value for key, value in values.items()})
                # Match the pi0.5 metric contract while retaining historical
                # numeric-bank metrics for existing GR00T charts.
                prefix = "agent_patch" if name == "top" else "wrist_patch"
                named_metrics.update({key.replace(name + "/", prefix + "/", 1): value
                                      for key, value in values.items()})
                weight = self.config.wrist_patch_align_loss_weight
                named_metrics.update({f"{prefix}/raw_loss": scalar_metric(term.detach()),
                                      f"{prefix}/weight": weight,
                                      f"{prefix}/weighted": scalar_metric(weight * term.detach())})
                patch_losses.append(term)
            xyz_loss, xyz_metrics = self._agent_end_state_alignment_loss(batch, xyz, top_k=1)
            loss = loss + self.config.agent_end_state_loss_weight * xyz_loss
            metrics.update({f"vision_aux/{tower}/{key}": value for key, value in xyz_metrics.items()})
            named_metrics.update(xyz_metrics)
            named_metrics.update({
                "agent_end_state/weight": self.config.agent_end_state_loss_weight,
                "agent_end_state/weighted": scalar_metric(self.config.agent_end_state_loss_weight * xyz_loss.detach()),
                "patch_alignment/raw_sum": scalar_metric((sum(patch_losses) + xyz_loss).detach()),
            })
            bank_metrics.append(named_metrics)
            tower_name = "lower" if tower == 0 else "upper"
            metrics.update({f"vision_aux/{tower_name}/{key}": value for key, value in named_metrics.items()})
            total = total + .5 * loss
        metrics.update({key: .5 * (bank_metrics[0][key] + bank_metrics[1][key])
                        for key in bank_metrics[0]})
        metrics.update({"patch_alignment/loss": scalar_metric(total.detach()),
                        "patch_alignment/weight": 1.0,
                        "patch_alignment/weighted": scalar_metric(total.detach()),
                        "vision_aux/dual_loss": scalar_metric(total.detach())})
        return total, metrics

    @reuse_training_targets()
    @native_bf16_autocast
    def forward(self, batch, reduction="mean"):
        from lerobot.policies.skill_expert.vsa_top_crop import prepare_top_crop
        batch, self._vsa_top_crop = prepare_top_crop(batch, self.config, training=self.training)
        images, state, code, uv = self._inputs(batch)
        banks, uv = self.model.observe(images, code, uv, state)
        state_token, ids = self.model.state_token(state)
        actions = batch["action"][:, :self.config.chunk_size]
        error, flow_time = self.model.flow_loss(actions, state_token, ids, code, uv, banks, return_time=True)
        valid = self._valid_action_steps(actions, batch)
        count = valid.sum(-1).clamp_min(1)
        per_sample = (error * valid[:, :, None]).sum((1, 2)) / (count * actions.shape[-1])
        action_loss = ((error * valid[:, :, None]).sum() /
                       (valid.sum().clamp_min(1) * actions.shape[-1])
                       if aligned(self.config) else per_sample.mean())
        metrics = {"action_loss": scalar_metric(action_loss.detach())}
        if self.model.bottleneck_bridges is not None:
            for name, bridge in zip(("lower", "upper"), self.model.bottleneck_bridges, strict=True):
                for kind in ("general", "aux"):
                    gates = getattr(bridge, kind + "_gates").detach().float().tanh()
                    metrics[f"bottleneck_bridge/{name}/{kind}_gate_mean"] = scalar_metric(gates.mean())
        # The shared pi0.5 panels use noise-at-one time: convert only the
        # diagnostic bin labels, never the GR00T training/inference schedule.
        metrics.update(self._action_diagnostic_losses(error, valid, 1 - flow_time))
        loss = action_loss
        if not self.config.newtask_ft_enabled or self.config.newtask_ft_skill_flow_loss:
            target = self._prepare_independent_skill_plan(batch, code, None)
            plan_error = self.model.flow_loss(target, state_token, ids, code, uv, banks, planner=True)
            plan = plan_error.mean((1, 2))
            per_sample = per_sample + self.config.bspline_loss_weight * plan
            loss = loss + self.config.bspline_loss_weight * plan.mean()
            metrics["bspline/loss"] = scalar_metric(plan.detach().mean())
            metrics["bspline/weighted"] = scalar_metric(self.config.bspline_loss_weight * plan.detach().mean())
            metrics["bspline/read_enabled"] = 0.0
            metrics["bspline/read_gate"] = 0.0
            metrics["planner/flow_loss"] = metrics["bspline/loss"]
        if not self.config.newtask_ft_enabled or self.config.newtask_ft_visual_aux_loss:
            visual, values = self._visual_loss(batch)
            loss = loss + visual
            per_sample = per_sample + visual
            metrics.update(values)
        if self.config.vlm_termination_enabled and self.config.vlm_termination_loss_weight > 0:
            term, values = vlm_termination_loss(self.model, self.config, batch, state)
            per_sample = per_sample + self.config.vlm_termination_loss_weight * term
            loss = loss + self.config.vlm_termination_loss_weight * term.mean()
            metrics.update(values)
        self.model._aux = None
        self.model._camera_memory = None
        metrics["loss"] = scalar_metric(loss.detach())
        return (per_sample if reduction == "none" else loss), metrics

    @torch.no_grad()
    @native_bf16_autocast
    def predict_action_chunk(self, batch, **kwargs):
        original_batch = batch
        from lerobot.policies.skill_expert.vsa_top_crop import prepare_top_crop
        batch, self._vsa_top_crop = prepare_top_crop(batch, self.config, training=False)
        images, state, code, uv = self._inputs(batch)
        banks, uv = self.model.observe(images, code, uv, state)
        state_token, ids = self.model.state_token(state)
        scope = getattr(self, "_visualization_observation_scope", None)
        if scope is not None and scope["batch"] is original_batch and not self.training:
            scope["features"] = (state_token, code, uv, banks)
        dim = self.model.native_config.max_action_dim if aligned(self.config) else 7
        actions = torch.randn(state.shape[0], self.config.chunk_size, dim, device=state.device)
        steps = self.model.native_config.num_inference_timesteps
        for index in range(steps):
            time = torch.full((state.shape[0],), int(index / steps * self.model.native_config.num_timestep_buckets), device=state.device, dtype=torch.long)
            actions = actions + self.model.velocity(actions, state_token, ids, time, code, uv, banks) / steps
        return actions[..., :self.config.output_features["action"].shape[0]]

    @contextmanager
    def reuse_observation_for_visualization(self, batch):
        """Reuse only this immutable action batch's features during its paired overlay.

        The evaluator owns the scope and never modifies the batch between the
        action and overlay calls. No cache survives a replan, reset or exception.
        """
        previous = getattr(self, "_visualization_observation_scope", None)
        scope = {"batch": batch, "features": None}
        self._visualization_observation_scope = scope
        try:
            yield
        finally:
            if self._visualization_observation_scope is scope:
                self._visualization_observation_scope = previous

    @torch.no_grad()
    @native_bf16_autocast
    def predict_independent_plan_for_visualization(self, batch, *, batch_indices=None):
        """Sample the trained GR00T auxiliary flow without changing action state.

        The evaluation caller isolates RNG for this diagnostic, as for pi0.5.
        Return normalized B-spline controls in the shared overlay contract.
        """
        scope = getattr(self, "_visualization_observation_scope", None)
        features = None
        if scope is not None and scope["batch"] is batch and not self.training:
            features = scope.pop("features", None)
        if features is not None and batch_indices is not None:
            # A smaller/reordered batch can choose different BF16 kernels.
            # Preserve the old overlay numerics for partial video batches.
            if list(batch_indices) != list(range(features[0].shape[0])):
                features = None
        if features is not None:
            state_token, code, uv, banks = features
            if batch_indices is not None:
                state_token, code, uv = state_token[batch_indices], code[batch_indices], uv[batch_indices]
                banks = [bank[batch_indices] for bank in banks]
        else:
            from lerobot.policies.skill_expert.vsa_top_crop import prepare_top_crop
            batch, _ = prepare_top_crop(batch, self.config, training=False, crop=self._vsa_top_crop)
            images, state, code, uv = self._inputs(batch)
            if batch_indices is not None:
                images = [image[batch_indices] for image in images]
                state, code, uv = state[batch_indices], code[batch_indices], uv[batch_indices]
                if self.config.vlm_termination_start_proprio:
                    self.model._termination_start_state = self.model._termination_start_state[batch_indices]
            banks, uv = self.model.observe(images, code, uv, state)
            state_token, _ = self.model.state_token(state)
        plan = torch.randn(state_token.shape[0], self.config.bspline_tokens,
                           self.config.skill_plan_state_dim, device=state_token.device)
        steps = self.model.native_config.num_inference_timesteps
        for index in range(steps):
            time = torch.full((state_token.shape[0],),
                              int(index / steps * self.model.native_config.num_timestep_buckets),
                              device=state_token.device, dtype=torch.long)
            velocity = self.model.plan_velocity(plan, state_token, time, code, uv, banks)
            plan = plan + velocity / steps
        self.model._aux = self.model._camera_memory = None
        return plan

    @torch.no_grad()
    @native_bf16_autocast
    def predict_termination_probability(self, batch):
        from lerobot.policies.skill_expert.vsa_top_crop import prepare_top_crop
        batch, self._vsa_top_crop = prepare_top_crop(batch, self.config, training=False)
        images, state, code, uv = self._inputs(batch)
        if not self.training:
            return self.model.observe_termination(images, code, uv, state).sigmoid()
        self.model.observe(images, code, uv, state)
        logits, _ = self.model.take_vlm_termination_outputs()
        self.model._aux = self.model._camera_memory = None
        return logits.sigmoid()

    def get_optim_params(self):
        if self.config.groot_optimizer_grouping == "native_n17":
            from .optimizer import native_parameter_groups
            return native_parameter_groups(self)
        return [{"params": [p for p in self.parameters() if p.requires_grad], "group_name": "skillvla_groot"}]

    def isolated_main_optimizer_grad_groups(self):
        branch = self.model.vlm_termination_bottleneck
        params = [p for p in branch.parameters() if p.requires_grad] if branch is not None else []
        return {"vlm_termination": params} if params else {}

    def parameter_counts(self):
        return {"total": sum(p.numel() for p in self.parameters()), "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)}

    def training_debug_metrics(self):
        return {}

    def named_component_params(self):
        components = {"vlm": list(self.model.vlm.named_parameters()), "expert": list(self.model.expert.named_parameters())}
        if self.model.bottleneck_bridges is not None:
            components["bottleneck_bridge"] = list(self.model.bottleneck_bridges.named_parameters())
        return components
