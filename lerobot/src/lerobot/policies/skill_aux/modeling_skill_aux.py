"""Auxiliary-only training for terminator variants and the skill predictor."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from lerobot.policies.pi05.lora import route_plain_to_base
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.skill_expert.modeling_skill_expert import (
    _PREDICTOR_CHECKPOINT_CONTRACT_FIELDS,
    _PREDICTOR_VLM_ADAPTATION_FIELDS,
    _load_complete_predictor_parameters,
    _load_learned_predictor_parameters,
    _predictor_contract_value,
)
from lerobot.policies.skill_expert.modeling_skill_predictor import FrozenVLMSkillPredictor
from lerobot.policies.skill_expert.modeling_utils import (
    build_fsq_image_only_terminator,
    build_fsq_wrist_only_terminator,
    build_trainable_fsq_terminator,
)
from lerobot.policies.skill_expert.wrist_patch_alignment import (
    wrist_patch_alignment_loss,
)
from lerobot.policies.skill_expert.wrist_patch_target import WristCamera, camera_for_batch, patch_labels
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from lerobot.policies.skillVLA.dataset_skillVLA import (
    SKILL_CHUNK_END_STATE,
    SKILL_CHUNK_END_STATE_VALID,
    SKILL_END_STATE,
    SKILL_END_STATE_VALID,
    SKILL_FOCUS_UV,
    SKILL_FOCUS_VALID,
    SKILL_PREVIOUS_ACTION,
    SKILL_PREVIOUS_ACTION_BOS,
    SKILL_START_STATE,
)

from .configuration_skill_aux import SkillAuxConfig
from .modeling_state_terminator import (
    StateSkillMLPTerminator,
    StateSkillRNNTerminator,
)

log = logging.getLogger(__name__)


class SkillAuxModules(nn.Module):
    """Keep checkpoint prefixes compatible with Stage-1 auxiliary loaders."""

    def __init__(self, config: SkillAuxConfig):
        super().__init__()
        predictor_class = FrozenVLMSkillPredictor
        if getattr(config, "skillvla_backbone", "pi05").startswith("groot_"):
            from lerobot.policies.skill_groot.predictor import GrootSkillPredictor
            predictor_class = GrootSkillPredictor
        self.skill_predictor = predictor_class(config) if config.train_skill_predictor else None
        self.fsq_term_train = None
        if config.train_terminator:
            if config.bimanual_spatial_auxiliary:
                from .bimanual_terminator import build_bimanual_terminator
                terminator = build_bimanual_terminator(config)
            else:
                terminator = build_trainable_fsq_terminator(
                    config.fsq_path,
                    warm_start=config.terminator_fsq_warm_start,
                    termination_only=config.terminator_termination_only,
                    progress_detach_backbone=(
                        config.terminator_progress_detach_backbone
                    ),
                    context=config.terminator_context,
                    cameras=config.terminator_cameras,
                    default_arch=config.terminator_arch,
                    vision_backbone=config.terminator_vision_backbone,
                    dino_model_path=config.terminator_dino_model_path or None,
                    freeze_vision_encoder=config.terminator_freeze_vision_encoder,
                    goal_xyz=config.terminator_goal_xyz,
                    goal_uv=config.terminator_goal_uv,
                    skill_skip=config.terminator_skill_skip,
                    agent_patch_alignment=(
                        config.terminator_agent_patch_align_weight > 0.0
                    ),
                    wrist_patch_alignment=(
                        config.terminator_wrist_patch_align_weight > 0.0
                    ),
                    chunk_end_pose_mode=config.terminator_chunk_end_pose_mode,
                    chunk_end_state_dim=config.terminator_chunk_end_state_dim,
                    proprio_history=config.terminator_proprio_history,
                    history_mask_padding=config.terminator_history_mask_padding,
                    history_reset_on_skill=config.terminator_history_reset_on_skill,
                    start_proprio=config.terminator_start_proprio,
                    current_proprio=config.terminator_current_proprio,
                    proprio_conditioning=config.terminator_proprio_conditioning,
                    proprio_noise_magnitude=config.terminator_proprio_noise_magnitude,
                    proprio_noise_distribution=config.terminator_proprio_noise_distribution,
                    proprio_noise_exclude_last_n=config.terminator_proprio_noise_exclude_last_n,
                    proprio_noise_clamp=config.terminator_proprio_noise_clamp,
                    history_length=config.terminator_history_length,
                    history_dim=config.terminator_history_dim,
                    history_layers=config.terminator_history_layers,
                    history_heads=config.terminator_history_heads,
                )
                terminator.freeze_vision_encoder = bool(config.terminator_freeze_vision_encoder)
            terminator.requires_grad_(True)
            if terminator.freeze_vision_encoder:
                terminator.vision_encoder.requires_grad_(False).eval()
            self.fsq_term_train = terminator.to(dtype=torch.float32)
        self.fsq_image_term_train = None
        if config.train_image_only_terminator:
            terminator = build_fsq_image_only_terminator(
                config.fsq_path,
                termination_only=config.image_only_terminator_termination_only,
            )
            terminator.freeze_vision_encoder = bool(
                config.image_only_terminator_freeze_vision_encoder
            )
            terminator.requires_grad_(True)
            if terminator.freeze_vision_encoder:
                terminator.vision_encoder.requires_grad_(False).eval()
            self.fsq_image_term_train = terminator.to(dtype=torch.float32)
        self.fsq_wrist_term_train = None
        if config.train_wrist_only_terminator:
            terminator = build_fsq_wrist_only_terminator(
                config.fsq_path,
                termination_only=config.wrist_only_terminator_termination_only,
            )
            terminator.freeze_vision_encoder = bool(
                config.wrist_only_terminator_freeze_vision_encoder
            )
            terminator.requires_grad_(True)
            if terminator.freeze_vision_encoder:
                terminator.vision_encoder.requires_grad_(False).eval()
            self.fsq_wrist_term_train = terminator.to(dtype=torch.float32)
        self.fsq_state_term_train = (
            StateSkillMLPTerminator(
                state_dim=config.max_state_dim,
                skill_dim=len(config.skill_fsq_levels),
                hidden_dim=config.state_only_terminator_hidden_dim,
                num_layers=config.state_only_terminator_num_layers,
                termination_only=config.state_only_terminator_termination_only,
            ).to(dtype=torch.float32)
            if config.train_state_only_terminator
            else None
        )
        self.fsq_state_rnn_term_train = (
            StateSkillRNNTerminator(
                state_dim=config.max_state_dim,
                skill_dim=len(config.skill_fsq_levels),
                input_dim=config.state_rnn_terminator_input_dim,
                hidden_dim=config.state_rnn_terminator_hidden_dim,
                num_layers=config.state_rnn_terminator_num_layers,
                dropout=config.state_rnn_terminator_dropout,
                termination_only=config.state_rnn_terminator_termination_only,
            ).to(dtype=torch.float32)
            if config.train_state_rnn_terminator
            else None
        )


class SkillAuxPolicy(PreTrainedPolicy):
    """Train only the selected predictor and/or terminator modules."""

    config_class = SkillAuxConfig
    name = "skill_aux"

    def __init__(self, config: SkillAuxConfig, **kwargs):
        skip_auxiliary_warm_start = bool(
            kwargs.pop("_skip_auxiliary_warm_start", False)
        )
        # The generic policy factory supplies these for policies that build
        # internal normalizers. SkillAux uses the shared preprocessing pipeline.
        kwargs.pop("dataset_stats", None)
        kwargs.pop("dataset_meta", None)
        if kwargs:
            raise TypeError(f"Unexpected SkillAuxPolicy arguments: {sorted(kwargs)}")
        super().__init__(config)
        config.validate_features()
        self.config = config
        self._training_step = 0
        self.model = SkillAuxModules(config)
        predictor_checkpoint = str(
            config.skill_predictor_checkpoint_path
            or config.auxiliary_checkpoint_path
            or ""
        ).strip()
        terminator_checkpoint = str(
            config.terminator_checkpoint_path
            or config.auxiliary_checkpoint_path
            or ""
        ).strip()
        if (
            config.train_terminator
            and terminator_checkpoint
            and not skip_auxiliary_warm_start
        ):
            self._load_terminator_warm_start(terminator_checkpoint)
        if (
            config.train_skill_predictor
            and predictor_checkpoint
            and not skip_auxiliary_warm_start
        ):
            self._load_complete_predictor_warm_start(predictor_checkpoint)

        levels = torch.tensor(config.skill_fsq_levels, dtype=torch.long)
        strides = torch.ones_like(levels)
        for index in range(1, len(config.skill_fsq_levels)):
            strides[index] = strides[index - 1] * config.skill_fsq_levels[index - 1]
        self.register_buffer("_fsq_levels", levels, persistent=False)
        self.register_buffer("_fsq_strides", strides, persistent=False)
        self.register_buffer("_fsq_half", (levels - 1).float() / 2.0, persistent=False)

        dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float32
        if self.model.skill_predictor is not None:
            self.model.skill_predictor.to(dtype=dtype)
            self.model.skill_predictor.set_train_vlm_base(
                not config.skill_predictor_freeze_vlm
            )
            if config.skill_predictor_train_vision_encoder:
                self.model.skill_predictor.set_train_vision_encoder(True)
            for parameter in self.model.skill_predictor.auxiliary_parameters():
                parameter.requires_grad_(True)
            llm_checkpointing = (
                config.gradient_checkpointing if config.gradient_checkpointing_llm is None
                else config.gradient_checkpointing_llm
            )
            vision_checkpointing = (
                config.gradient_checkpointing if config.gradient_checkpointing_vision is None
                else config.gradient_checkpointing_vision
            )
            if llm_checkpointing or vision_checkpointing:
                self.model.skill_predictor.gradient_checkpointing_enable(
                    llm=llm_checkpointing, vision=vision_checkpointing,
                )
        if self.model.fsq_term_train is not None:
            self.model.fsq_term_train.to(dtype=torch.float32)
        if self.model.fsq_image_term_train is not None:
            self.model.fsq_image_term_train.to(dtype=torch.float32)
        if self.model.fsq_wrist_term_train is not None:
            self.model.fsq_wrist_term_train.to(dtype=torch.float32)
        if self.model.fsq_state_term_train is not None:
            self.model.fsq_state_term_train.to(dtype=torch.float32)
        if self.model.fsq_state_rnn_term_train is not None:
            self.model.fsq_state_rnn_term_train.to(dtype=torch.float32)
        self.to(device=config.device)
        log.info(
            "Auxiliary-only policy: terminator=%s (%s/%s/%s/%s), image_only_terminator=%s, "
            "wrist_only_terminator=%s, state_only_terminator=%s, "
            "state_rnn_terminator=%s, skill_predictor=%s",
            config.train_terminator,
            config.terminator_context,
            config.terminator_cameras,
            config.terminator_arch,
            config.terminator_vision_backbone,
            config.train_image_only_terminator,
            config.train_wrist_only_terminator,
            config.train_state_only_terminator,
            config.train_state_rnn_terminator,
            config.train_skill_predictor,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        terminator = self.model.fsq_term_train
        if terminator is not None and terminator.freeze_vision_encoder:
            terminator.vision_encoder.eval()
        image_terminator = self.model.fsq_image_term_train
        if (
            image_terminator is not None
            and image_terminator.freeze_vision_encoder
        ):
            image_terminator.vision_encoder.eval()
        wrist_terminator = self.model.fsq_wrist_term_train
        if (
            wrist_terminator is not None
            and wrist_terminator.freeze_vision_encoder
        ):
            wrist_terminator.vision_encoder.eval()
        return self

    def reset(self) -> None:
        return None

    def set_training_step(self, step: int) -> None:
        """Receive the optimizer update index from the shared training loop."""
        self._training_step = max(0, int(step))

    def _end_state_predicted_skill_probability(self) -> float:
        source = self.config.skill_predictor_end_state_skill_source
        if source == "gt":
            return 0.0
        if source == "predicted":
            return 1.0
        start = self.config.skill_predictor_end_state_schedule_start_step
        end = self.config.skill_predictor_end_state_schedule_end_step
        if self._training_step <= start:
            return 0.0
        maximum = self.config.skill_predictor_end_state_schedule_max_probability
        if self._training_step >= end:
            return float(maximum)
        progress = (self._training_step - start) / (end - start)
        return float(maximum * progress)

    def _code_to_zq(self, skill_code: Tensor) -> Tensor:
        index = skill_code.reshape(-1, 1).long()
        level_ids = (
            torch.div(index, self._fsq_strides[None], rounding_mode="floor")
            % self._fsq_levels[None]
        )
        return (level_ids.float() - self._fsq_half[None]) / self._fsq_half[None]

    @staticmethod
    def _as_channels_first(image: Tensor) -> Tensor:
        image = image.float()
        if image.ndim == 4 and image.shape[1] != 3 and image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2)
        return image

    def _true_skill_code(self, batch: dict) -> Tensor:
        if "skill_code_true" in batch:
            true_code = batch["skill_code_true"].view(-1).long()
        else:
            missing = [
                key for key in ("skill_sequence", "skill_index") if key not in batch
            ]
            if missing:
                raise ValueError(
                    "Terminator training needs skill_code_true or "
                    f"skill_sequence/skill_index; missing={missing}."
                )
            sequence = batch["skill_sequence"].long()
            index = batch["skill_index"].long().view(-1).clamp(
                0, sequence.shape[1] - 1
            )
            true_code = sequence.gather(1, index[:, None]).squeeze(1)
        return true_code.clamp(0, self.config.skill_vocab_size - 1)

    @staticmethod
    def _termination_targets(
        batch: dict, device: torch.device, sigma: float
    ) -> tuple[Tensor, Tensor]:
        distance_from_start = batch["skill_ds"].float().view(-1).to(device)
        distance_to_end = batch["skill_de"].float().view(-1).to(device)
        progress_target = (
            distance_from_start
            / (distance_from_start + distance_to_end).clamp_min(1.0)
        ).clamp(0.0, 1.0)
        termination_target = (
            torch.exp(-(distance_to_end.square()) / (2.0 * sigma**2))
            if sigma > 0
            else (distance_to_end == 0).float()
        )
        return progress_target, termination_target

    @staticmethod
    def _termination_loss_and_metrics(
        *,
        prefix: str,
        progress_prediction: Tensor,
        termination_logits: Tensor,
        progress_target: Tensor,
        termination_target: Tensor,
        positive_weight: float,
        termination_only: bool = False,
    ) -> tuple[Tensor, dict[str, float]]:
        # In termination-only mode the model returns a detached zero progress, so
        # a smooth-L1 term against it would carry no gradient while still moving
        # the reported loss. Drop the term and its panels instead of scoring a
        # head that is not being trained.
        progress_loss = (
            None
            if termination_only
            else F.smooth_l1_loss(
                progress_prediction, progress_target.to(progress_prediction.dtype)
            )
        )
        termination_loss = F.binary_cross_entropy_with_logits(
            termination_logits,
            termination_target.to(termination_logits.dtype),
            pos_weight=torch.tensor(
                positive_weight,
                device=termination_logits.device,
                dtype=termination_logits.dtype,
            ),
        )
        objective = (
            termination_loss if progress_loss is None else progress_loss + termination_loss
        )
        with torch.no_grad():
            predicted_end = termination_logits.sigmoid() >= 0.5
            target_end = termination_target >= 0.5
            true_positive = (predicted_end & target_end).sum().float()
            predicted_positive = predicted_end.sum().float()
            actual_positive = target_end.sum().float()
            precision = true_positive / predicted_positive.clamp_min(1.0)
            recall = true_positive / actual_positive.clamp_min(1.0)
            f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
            metrics = {
                f"{prefix}/loss": objective.detach().item(),
                f"{prefix}/termination_loss": termination_loss.detach().item(),
                f"{prefix}/termination_only": float(termination_only),
                f"{prefix}/end_accuracy": (
                    (predicted_end == target_end).float().mean().item()
                ),
                f"{prefix}/end_precision": precision.item(),
                f"{prefix}/end_recall": recall.item(),
                f"{prefix}/end_f1": f1.item(),
                f"{prefix}/positive_fraction": target_end.float().mean().item(),
            }
            if progress_loss is not None:
                metrics[f"{prefix}/progress_loss"] = progress_loss.detach().item()
                metrics[f"{prefix}/progress_mae"] = F.l1_loss(
                    progress_prediction, progress_target.to(progress_prediction.dtype)
                ).item()
        return objective, metrics

    def _state_sequence(self, batch: dict, *, label: str) -> Tensor:
        if OBS_STATE not in batch:
            raise ValueError(f"{label} training batch is missing {OBS_STATE!r}.")
        module = (
            self.model.fsq_state_rnn_term_train
            if label == "State-RNN terminator"
            else self.model.fsq_state_term_train
        )
        if module is None:
            raise RuntimeError(f"{label} training is disabled.")
        device = next(module.parameters()).device
        dtype = next(module.parameters()).dtype
        states = batch[OBS_STATE].to(device=device, dtype=dtype)
        if states.ndim == 2:
            states = states[:, None, :]
        if states.ndim != 3:
            raise ValueError(
                f"{label} expects normalized state [B, D] or [B, T, D], "
                f"got {tuple(states.shape)}."
            )
        if states.shape[-1] < self.config.max_state_dim:
            raise ValueError(
                f"{label} state width {states.shape[-1]} is smaller than "
                f"max_state_dim={self.config.max_state_dim}."
            )
        return states[..., : self.config.max_state_dim]

    def _state_sequence_targets(
        self,
        *,
        batch: dict,
        sequence_length: int,
        device: torch.device,
        sigma: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        current_ds = batch["skill_ds"].to(device=device).long().view(-1)
        current_de = batch["skill_de"].to(device=device).long().view(-1)
        unclamped_lengths = current_ds + 1
        if self.config.state_full_skill_supervision:
            if torch.any(current_de != 0):
                raise ValueError(
                    "Full-skill state supervision requires endpoint-anchored "
                    "samples with skill_de == 0."
                )
            if torch.any(unclamped_lengths > sequence_length):
                longest = int(unclamped_lengths.max().item())
                raise ValueError(
                    "state_rnn_terminator.sequence_length does not cover the "
                    f"longest sampled skill: {sequence_length} < {longest}."
                )
        lengths = unclamped_lengths.clamp(1, sequence_length)
        positions = torch.arange(sequence_length, device=device)[None, :]
        valid = positions < lengths[:, None]
        distance_from_current = (lengths[:, None] - 1 - positions).clamp_min(0)
        distance_from_start = (current_ds[:, None] - distance_from_current).clamp_min(0)
        distance_to_end = current_de[:, None] + distance_from_current
        progress_target = (
            distance_from_start.float()
            / (distance_from_start + distance_to_end).float().clamp_min(1.0)
        ).clamp(0.0, 1.0)
        termination_target = (
            torch.exp(-(distance_to_end.float().square()) / (2.0 * sigma**2))
            if sigma > 0
            else (distance_to_end == 0).float()
        )
        return lengths, valid, progress_target, termination_target

    @staticmethod
    def _state_sequence_loss_and_metrics(
        *,
        prefix: str,
        progress_prediction: Tensor,
        termination_logits: Tensor,
        progress_target: Tensor,
        termination_target: Tensor,
        valid: Tensor,
        positive_weight: float,
        balance_positive_negative: bool,
        termination_only: bool,
    ) -> tuple[Tensor, dict[str, float]]:
        if progress_prediction.shape != valid.shape or termination_logits.shape != valid.shape:
            raise ValueError(
                f"{prefix} predictions must match sequence mask {tuple(valid.shape)}, "
                f"got progress={tuple(progress_prediction.shape)}, "
                f"termination={tuple(termination_logits.shape)}."
            )
        valid_count = valid.sum().clamp_min(1)
        progress_errors = F.smooth_l1_loss(
            progress_prediction,
            progress_target.to(progress_prediction.dtype),
            reduction="none",
        )
        progress_loss = (
            None
            if termination_only
            else (progress_errors * valid).sum() / valid_count
        )
        element_loss = F.binary_cross_entropy_with_logits(
            termination_logits,
            termination_target.to(termination_logits.dtype),
            pos_weight=torch.tensor(
                positive_weight,
                device=termination_logits.device,
                dtype=termination_logits.dtype,
            ),
            reduction="none",
        )
        target_end = termination_target >= 0.5
        positive_mask = valid & target_end
        if balance_positive_negative:
            negative_mask = valid & ~target_end
            positive_count = positive_mask.sum(dim=1)
            negative_count = negative_mask.sum(dim=1)
            positive_loss = (
                (element_loss * positive_mask).sum(dim=1)
                / positive_count.clamp_min(1)
            )
            negative_loss = (
                (element_loss * negative_mask).sum(dim=1)
                / negative_count.clamp_min(1)
            )
            has_positive = positive_count > 0
            has_negative = negative_count > 0
            group_count = has_positive.long() + has_negative.long()
            termination_loss = (
                positive_loss * has_positive + negative_loss * has_negative
            ) / group_count.clamp_min(1)
            termination_loss = termination_loss.mean()
        else:
            termination_loss = (element_loss * valid).sum() / valid_count
        objective = (
            termination_loss if progress_loss is None else termination_loss + progress_loss
        )
        with torch.no_grad():
            probabilities = termination_logits.sigmoid()
            predicted_end = probabilities >= 0.5
            true_positive = (predicted_end & target_end & valid).sum().float()
            predicted_positive = (predicted_end & valid).sum().float()
            actual_positive = positive_mask.sum().float()
            precision = true_positive / predicted_positive.clamp_min(1.0)
            recall = true_positive / actual_positive.clamp_min(1.0)
            f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
            metrics = {
                f"{prefix}/loss": objective.detach().item(),
                f"{prefix}/termination_loss": termination_loss.detach().item(),
                f"{prefix}/termination_only": float(termination_only),
                f"{prefix}/balanced_positive_negative": float(
                    balance_positive_negative
                ),
                f"{prefix}/all_step_supervision": 1.0,
                f"{prefix}/end_accuracy": (
                    ((predicted_end == target_end) & valid).sum().float() / valid_count
                ).item(),
                f"{prefix}/end_precision": precision.item(),
                f"{prefix}/end_recall": recall.item(),
                f"{prefix}/end_f1": f1.item(),
                f"{prefix}/positive_fraction": (actual_positive / valid_count).item(),
                f"{prefix}/predicted_positive_fraction": (
                    predicted_positive / valid_count
                ).item(),
                f"{prefix}/termination_probability_mean": (
                    (probabilities * valid).sum() / valid_count
                ).item(),
            }
            if progress_loss is not None:
                metrics[f"{prefix}/progress_loss"] = progress_loss.detach().item()
                metrics[f"{prefix}/progress_mae"] = (
                    (progress_prediction - progress_target).abs() * valid
                ).sum().div(valid_count).item()
        return objective, metrics

    def _bimanual_terminator_objective(self, batch):
        from .bimanual_terminator import project_bimanual_goal
        from lerobot.policies.skillVLA.newterm_supervision import (
            POST_END_CODES, POST_END_VALID, POST_END_START_STATE,
        )
        terminator = self.model.fsq_term_train
        device, dtype = next(terminator.parameters()).device, next(terminator.parameters()).dtype
        cameras = [self._as_channels_first(batch[key]).to(device=device, dtype=dtype)
                   for key in self.config.skill_image_keys]
        image_size = (cameras[0].shape[-1], cameras[0].shape[-2])
        image_tokens = terminator._prepare_image_tokens(cameras[0], torch.stack(cameras[1:], dim=1))
        state = batch["skill_decoder_state"].to(device=device, dtype=dtype)
        if state.ndim == 3:
            state = state[:, -1]
        code = self._true_skill_code(batch)
        z_q = self._code_to_zq(code.to(self._fsq_strides.device)).to(device=device, dtype=dtype)
        camera = batch["terminator_top_camera_projection"].to(device=device)
        noise = self.config.terminator_goal_noise_max_m if self.training else 0.0
        kwargs = {}
        if self.config.terminator_start_proprio:
            kwargs["start_state"] = batch[SKILL_START_STATE].to(device=device, dtype=dtype)
        if self.config.terminator_goal_uv:
            from lerobot.policies.skillVLA.dataset_skillVLA import SKILL_END_XYZ
            kwargs["goal_uv"] = project_bimanual_goal(
                batch[SKILL_END_XYZ].to(device), camera,
                batch[SKILL_FOCUS_VALID].to(device), image_size=image_size, noise_max=noise,
            )
        progress, logits = terminator._forward_from_image_tokens(z_q, state, image_tokens, **kwargs)
        progress_target, target = self._termination_targets(batch, device, self.config.terminator_end_target_sigma)
        objective, metrics = self._termination_loss_and_metrics(
            prefix="terminator", progress_prediction=progress, termination_logits=logits,
            progress_target=progress_target, termination_target=target,
            positive_weight=self.config.terminator_end_pos_weight,
            termination_only=self.config.terminator_termination_only,
        )
        if self.config.terminator_post_end_steps:
            valid = batch[POST_END_VALID].to(device=device, dtype=torch.bool)
            rows, slots = valid.nonzero(as_tuple=True)
            post_loss = logits.sum() * 0
            if rows.numel():
                past_codes = batch[POST_END_CODES].to(device)[rows, slots]
                past_z = self._code_to_zq(past_codes.to(self._fsq_strides.device)).to(device=device, dtype=dtype)
                past_kwargs = {}
                if self.config.terminator_start_proprio:
                    past_kwargs["start_state"] = batch[POST_END_START_STATE].to(device=device, dtype=dtype)[rows, slots]
                if self.config.terminator_goal_uv:
                    past_kwargs["goal_uv"] = project_bimanual_goal(
                        batch["terminator_post_end_bimanual_xyz"].to(device)[rows, slots], camera[rows],
                        batch["terminator_post_end_goal_uv_valid"].to(device)[rows, slots],
                        image_size=image_size, noise_max=noise,
                    )
                _, past_logits = terminator._forward_from_image_tokens(
                    past_z, state[rows], image_tokens[rows], **past_kwargs
                )
                post_loss = self._post_end_loss(past_logits, logits.shape[0], self.config.terminator_end_pos_weight)
            objective = objective + post_loss
            metrics["terminator/current_termination_loss"] = metrics["terminator/termination_loss"]
            metrics["terminator/post_end_loss"] = post_loss.detach().item()
            metrics["terminator/post_end_conditions_per_frame"] = rows.numel() / logits.shape[0]
            metrics["terminator/termination_loss"] = metrics["terminator/loss"] = objective.detach().item()
        return objective, metrics

    def _terminator_objective(self, batch: dict) -> tuple[Tensor, dict[str, float]]:
        if self.config.bimanual_spatial_auxiliary:
            return self._bimanual_terminator_objective(batch)
        required = ["skill_ds", "skill_de"]
        terminator = self.model.fsq_term_train
        if terminator is None:
            raise RuntimeError("Terminator training is disabled.")
        context_mode = str(getattr(terminator, "context_mode", "proprio"))
        camera_mode = str(getattr(terminator, "camera_mode", "both"))
        if camera_mode in {"both", "top"}:
            required.append("observation.images.image")
        if camera_mode in {"both", "wrist"}:
            required.append("observation.images.wrist_image")
        if context_mode == "prev_action":
            required.extend((SKILL_PREVIOUS_ACTION, SKILL_PREVIOUS_ACTION_BOS))
        elif context_mode == "proprio":
            required.append("skill_decoder_state")
            if self.config.terminator_start_proprio:
                required.append(SKILL_START_STATE)
        goal_uv_enabled = bool(getattr(terminator, "goal_uv", False))
        goal_enabled = bool(getattr(terminator, "goal_xyz", False)) or goal_uv_enabled
        if goal_uv_enabled:
            from .terminator_uv import TOP_CAMERA, project_goal_uv
            required.append(TOP_CAMERA)
        chunk_end_enabled = (
            self.config.terminator_chunk_end_pose_mode != "off"
        )
        agent_align = self.config.terminator_agent_patch_align_weight > 0.0
        wrist_align = self.config.terminator_wrist_patch_align_weight > 0.0
        if goal_enabled:
            required.extend((SKILL_END_STATE, SKILL_END_STATE_VALID))
        if agent_align:
            required.extend((SKILL_FOCUS_UV, SKILL_FOCUS_VALID))
        if chunk_end_enabled:
            required.extend((SKILL_CHUNK_END_STATE, SKILL_CHUNK_END_STATE_VALID))
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"Terminator training batch is missing {missing}.")
        device = next(terminator.parameters()).device
        dtype = next(terminator.parameters()).dtype
        true_code = self._true_skill_code(batch)
        if context_mode == "prev_action":
            action = batch[SKILL_PREVIOUS_ACTION].to(device=device, dtype=dtype)
            if action.ndim == 3 and action.shape[1] == 1:
                action = action[:, 0]
            if action.ndim != 2 or action.shape[-1] < int(terminator.state_dim):
                raise ValueError(
                    "Previous terminator action must be (B,A) with "
                    f"A>={terminator.state_dim}, got {tuple(action.shape)}."
                )
            context = terminator.normalize_previous_action(
                action[..., : int(terminator.state_dim)]
            )
            bos = batch[SKILL_PREVIOUS_ACTION_BOS].to(
                device=device, dtype=torch.bool
            ).view(-1)
            context = context.clone()
            context[bos] = 0.0
        elif context_mode == "proprio":
            context = batch["skill_decoder_state"].to(device=device, dtype=dtype)[
                ..., : int(terminator.state_dim)
            ]
            if context.ndim == 3 and not terminator.proprio_history:
                context = context[:, -1]
        else:
            context = None
        start_state = None
        if self.config.terminator_start_proprio:
            start_state = batch[SKILL_START_STATE].to(device=device, dtype=dtype)[
                ..., : int(terminator.state_dim)
            ]
            if start_state.ndim == 3:
                start_state = start_state[:, -1]
        clean_goal = None
        goal_valid = None
        noisy_goal = None
        if goal_enabled:
            clean_goal = batch[SKILL_END_STATE].to(device=device, dtype=dtype)[..., :3]
            if clean_goal.ndim == 3:
                clean_goal = clean_goal[:, -1]
            goal_valid = batch[SKILL_END_STATE_VALID].to(
                device=device, dtype=torch.bool
            ).view(-1)
            goal_valid = goal_valid & torch.isfinite(clean_goal).all(dim=-1)
            # Invalid artifact rows get a finite neutral fallback and are excluded
            # from both alignment losses.
            current_context = (
                context[:, -1] if context is not None and context.ndim == 3 else context
            )
            fallback = (
                current_context[..., :3]
                if current_context is not None and self.config.terminator_current_proprio
                else torch.zeros_like(clean_goal)
            )
            clean_goal = torch.where(goal_valid[:, None], clean_goal, fallback)
            noisy_goal = clean_goal
            noise_max = float(self.config.terminator_goal_noise_max_m)
            if self.training and noise_max > 0.0:
                noisy_goal = clean_goal + (
                    torch.rand_like(clean_goal) * 2.0 - 1.0
                ) * noise_max
        z_q = self._code_to_zq(true_code.to(self._fsq_strides.device)).to(
            device=device, dtype=dtype
        )
        third = batch.get("observation.images.image")
        wrist = batch.get("observation.images.wrist_image")
        third_input = (
            None
            if third is None
            else self._as_channels_first(third).to(device=device, dtype=dtype)
        )
        wrist_input = (
            None
            if wrist is None
            else self._as_channels_first(wrist).to(device=device, dtype=dtype)
        )
        forward_kwargs = {"goal_xyz": noisy_goal} if goal_enabled else {}
        if goal_uv_enabled:
            camera_projection = batch[TOP_CAMERA].to(device=device, dtype=torch.float32)
            uv_goal, uv_in_view = project_goal_uv(noisy_goal, camera_projection)
            uv_goal = torch.where(goal_valid[:, None], uv_goal, torch.zeros_like(uv_goal))
            forward_kwargs = {"goal_uv": uv_goal}
        if self.config.terminator_history_mask_padding:
            from lerobot.policies.skillVLA.newterm_supervision import HISTORY_VALID
            if HISTORY_VALID not in batch:
                raise ValueError("Masked history requires the dataset history validity mask.")
            forward_kwargs["history_mask"] = batch[HISTORY_VALID].to(device=device, dtype=torch.bool)
        if self.config.terminator_start_proprio:
            forward_kwargs["start_state"] = start_state
        post_end_steps = int(self.config.terminator_post_end_steps)
        if post_end_steps > 0:
            # Both skill conditions use the exact same transformed current
            # image and raw current proprio/history. Encode the vision tower once;
            # its trainable projection remains shared by both loss paths.
            image_tokens = terminator._prepare_image_tokens(third_input, wrist_input)
            progress_prediction, termination_logits = terminator._forward_from_image_tokens(
                z_q, context, image_tokens, **forward_kwargs
            )
        else:
            progress_prediction, termination_logits = terminator(
                z_q, context, third_input, wrist_input, **forward_kwargs
            )
        progress_target, termination_target = self._termination_targets(
            batch, device, self.config.terminator_end_target_sigma
        )
        objective, metrics = self._termination_loss_and_metrics(
            prefix="terminator",
            progress_prediction=progress_prediction,
            termination_logits=termination_logits,
            progress_target=progress_target,
            termination_target=termination_target,
            positive_weight=self.config.terminator_end_pos_weight,
            termination_only=self.config.terminator_termination_only,
        )
        if goal_uv_enabled:
            metrics["terminator/goal_uv_in_view_fraction"] = (uv_in_view & goal_valid).float().mean().item()
        if post_end_steps > 0:
            from lerobot.policies.skillVLA.newterm_supervision import (
                POST_END_CODES, POST_END_VALID, POST_END_START_STATE,
                POST_END_GOAL_XYZ, POST_END_GOAL_VALID,
            )

            if POST_END_CODES not in batch or POST_END_VALID not in batch:
                raise ValueError("Newterm training requires dataset post-end conditions.")
            past_codes = batch[POST_END_CODES].to(device=device, dtype=torch.long)
            valid = batch[POST_END_VALID].to(device=device, dtype=torch.bool)
            if past_codes.shape != (z_q.shape[0], post_end_steps) or valid.shape != past_codes.shape:
                raise ValueError("Newterm post-end conditions have an invalid batch shape.")
            past_goals = None
            if goal_enabled:
                if POST_END_GOAL_XYZ not in batch or POST_END_GOAL_VALID not in batch:
                    raise ValueError("Newterm goal inputs require past skills' endpoint XYZ.")
                past_goals = batch[POST_END_GOAL_XYZ].to(device=device, dtype=dtype)
                past_goal_valid = batch[POST_END_GOAL_VALID].to(device=device, dtype=torch.bool)
                if past_goals.shape != (*past_codes.shape, 3) or past_goal_valid.shape != valid.shape:
                    raise ValueError("Newterm past endpoint XYZ has an invalid batch shape.")
                valid = valid & past_goal_valid & torch.isfinite(past_goals).all(dim=-1)
            rows, slots = valid.nonzero(as_tuple=True)
            past_forward_kwargs = {}
            if self.config.terminator_history_mask_padding:
                from lerobot.policies.skillVLA.newterm_supervision import POST_END_HISTORY_VALID
                if POST_END_HISTORY_VALID not in batch:
                    raise ValueError("Post-end masked history requires past-condition history masks.")
                past_masks = batch[POST_END_HISTORY_VALID].to(device=device, dtype=torch.bool)
                if past_masks.shape != (*past_codes.shape, self.config.terminator_history_length):
                    raise ValueError("Invalid post-end history mask shape.")
                past_forward_kwargs["history_mask"] = past_masks[rows, slots]
            if past_goals is not None:
                selected_goals = past_goals[rows, slots]
                noise_max = float(self.config.terminator_goal_noise_max_m)
                if self.training and noise_max > 0.0:
                    selected_goals = selected_goals + (
                        torch.rand_like(selected_goals) * 2.0 - 1.0
                    ) * noise_max
                if goal_uv_enabled:
                    past_forward_kwargs["goal_uv"], _ = project_goal_uv(selected_goals, camera_projection[rows])
                else:
                    past_forward_kwargs["goal_xyz"] = selected_goals
            if self.config.terminator_start_proprio:
                if POST_END_START_STATE not in batch:
                    raise ValueError("Newterm start inputs require past skills' start proprio.")
                past_starts = batch[POST_END_START_STATE].to(device=device, dtype=dtype)
                if past_starts.ndim != 3 or past_starts.shape[:2] != past_codes.shape:
                    raise ValueError("Newterm past start proprio has an invalid batch shape.")
                past_forward_kwargs["start_state"] = past_starts[
                    rows, slots, : int(terminator.state_dim)
                ]
            post_loss = termination_logits.new_zeros(())
            if rows.numel():
                past_z = self._code_to_zq(past_codes[rows, slots]).to(dtype=dtype)
                _, past_logits = terminator._forward_from_image_tokens(
                    past_z,
                    None if context is None else context[rows],
                    image_tokens[rows],
                    **past_forward_kwargs,
                )
                # Sum extra condition losses over ORIGINAL batch size, not
                # valid_count: rare post-end rows must not receive huge weights.
                post_loss = self._post_end_loss(
                    past_logits, z_q.shape[0], self.config.terminator_end_pos_weight
                )
                metrics["terminator/post_end_probability_mean"] = (
                    past_logits.detach().sigmoid().mean().item()
                )
            objective = objective + post_loss
            metrics["terminator/current_termination_loss"] = metrics["terminator/termination_loss"]
            metrics["terminator/post_end_loss"] = post_loss.detach().item()
            metrics["terminator/post_end_conditions_per_frame"] = rows.numel() / z_q.shape[0]
            metrics["terminator/post_end_frame_fraction"] = valid.any(dim=1).float().mean().item()
            metrics["terminator/termination_loss"] = objective.detach().item()
            metrics["terminator/loss"] = objective.detach().item()
        if chunk_end_enabled:
            predicted = terminator.take_training_chunk_end_state_prediction().float()
            target = batch[SKILL_CHUNK_END_STATE].to(
                device=device, dtype=torch.float32
            )
            target_valid = batch[SKILL_CHUNK_END_STATE_VALID].to(
                device=device, dtype=torch.bool
            ).reshape(-1)
            dim = int(self.config.terminator_chunk_end_state_dim)
            if target.shape != (predicted.shape[0], dim):
                raise ValueError(
                    "Terminator chunk-end state must have shape "
                    f"[{predicted.shape[0]}, {dim}], got {tuple(target.shape)}."
                )
            if predicted.shape != target.shape:
                raise ValueError(
                    "Terminator chunk-end prediction shape does not match target: "
                    f"prediction={tuple(predicted.shape)}, target={tuple(target.shape)}."
                )
            q01 = target.new_tensor(self.config.terminator_chunk_end_state_q01)
            q99 = target.new_tensor(self.config.terminator_chunk_end_state_q99)
            normalized_target = 2.0 * (target - q01) / (q99 - q01) - 1.0
            target_valid = target_valid & torch.isfinite(normalized_target).all(dim=-1)
            safe_target = torch.where(
                target_valid[:, None], normalized_target, predicted.detach()
            )
            per_sample_mse = (predicted - safe_target).square().mean(dim=-1)
            per_sample_mae = (predicted - safe_target).abs().mean(dim=-1)
            valid_float = target_valid.float()
            valid_count = valid_float.sum().clamp(min=1.0)
            chunk_loss = (per_sample_mse * valid_float).sum() / valid_count
            chunk_mae = (per_sample_mae * valid_float).sum() / valid_count
            chunk_weight = float(
                self.config.terminator_chunk_end_state_loss_weight
            )
            objective = objective + chunk_weight * chunk_loss
            metrics.update(
                {
                    "terminator/chunk_end_state_loss": chunk_loss.detach().item(),
                    "terminator/chunk_end_state_weighted": (
                        chunk_weight * chunk_loss
                    ).detach().item(),
                    "terminator/chunk_end_state_mae_normalized": (
                        chunk_mae.detach().item()
                    ),
                    "terminator/chunk_end_state_valid_fraction": (
                        valid_float.mean().detach().item()
                    ),
                }
            )
        if not (agent_align or wrist_align):
            metrics["terminator/total_loss"] = float(objective.detach())
            return objective, metrics

        agent_logits, wrist_logits = terminator.take_training_patch_logits()
        if agent_align:
            if agent_logits is None:
                raise RuntimeError("Agent alignment is enabled but produced no logits.")
            grid = math.isqrt(agent_logits.shape[-1])
            if grid * grid != agent_logits.shape[-1]:
                raise ValueError("Agent vision patches do not form a square grid.")
            uv = batch[SKILL_FOCUS_UV].to(device=device, dtype=torch.float32)
            cell_xy = torch.floor((uv + 1.0) * 0.5 * grid).long().clamp(0, grid - 1)
            label = cell_xy[:, 1] * grid + cell_xy[:, 0]
            valid = (
                batch[SKILL_FOCUS_VALID].to(device=device, dtype=torch.bool).view(-1)
                & goal_valid
                & torch.isfinite(uv).all(dim=-1)
                & (uv.abs() <= 1.0).all(dim=-1)
            )
            loss, align_metrics = wrist_patch_alignment_loss(
                agent_logits,
                label,
                valid,
                grid=grid,
                sigma=self.config.terminator_patch_align_target_sigma,
                prefix="terminator/agent_patch",
            )
            objective = objective + self.config.terminator_agent_patch_align_weight * loss
            metrics.update(align_metrics)
            metrics["terminator/agent_patch_loss"] = float(loss.detach())
        if wrist_align:
            if wrist_logits is None or wrist_input is None:
                raise RuntimeError("Wrist alignment is enabled but produced no logits.")
            current_context = (
                context[:, -1] if context is not None and context.ndim == 3 else context
            )
            if current_context is None or current_context.shape[-1] < 6:
                raise ValueError("Wrist alignment requires proprio XYZ+axis-angle.")
            grid = math.isqrt(wrist_logits.shape[-1])
            if grid * grid != wrist_logits.shape[-1]:
                raise ValueError("Wrist vision patches do not form a square grid.")
            label, _, valid = patch_labels(
                current_context[:, :3],
                current_context[:, 3:6],
                clean_goal,
                camera_for_batch(batch),
                grid=grid,
                height=int(wrist_input.shape[-2]),
                width=int(wrist_input.shape[-1]),
            )
            valid = valid & goal_valid
            loss, align_metrics = wrist_patch_alignment_loss(
                wrist_logits,
                label,
                valid,
                grid=grid,
                sigma=self.config.terminator_patch_align_target_sigma,
                prefix="terminator/wrist_patch",
            )
            objective = objective + self.config.terminator_wrist_patch_align_weight * loss
            metrics.update(align_metrics)
            metrics["terminator/wrist_patch_loss"] = float(loss.detach())
        metrics["terminator/total_loss"] = float(objective.detach())
        return objective, metrics

    @staticmethod
    def _post_end_loss(logits: Tensor, batch_size: int, positive_weight: float) -> Tensor:
        return F.binary_cross_entropy_with_logits(
            logits, torch.ones_like(logits),
            pos_weight=logits.new_tensor(positive_weight), reduction="sum",
        ) / batch_size

    def _image_only_terminator_objective(
        self, batch: dict
    ) -> tuple[Tensor, dict[str, float]]:
        required = (
            "skill_ds",
            "skill_de",
            "observation.images.image",
            "observation.images.wrist_image",
        )
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"Image-only terminator training batch is missing {missing}.")
        terminator = self.model.fsq_image_term_train
        if terminator is None:
            raise RuntimeError("Image-only terminator training is disabled.")
        device = next(terminator.parameters()).device
        dtype = next(terminator.parameters()).dtype
        z_q = self._code_to_zq(
            self._true_skill_code(batch).to(self._fsq_strides.device)
        ).to(device=device, dtype=dtype)
        progress_prediction, termination_logits = terminator(
            z_q,
            self._as_channels_first(batch["observation.images.image"]).to(
                device=device, dtype=dtype
            ),
            self._as_channels_first(batch["observation.images.wrist_image"]).to(
                device=device, dtype=dtype
            ),
        )
        progress_target, termination_target = self._termination_targets(
            batch, device, self.config.image_only_terminator_end_target_sigma
        )
        return self._termination_loss_and_metrics(
            prefix="image_terminator",
            progress_prediction=progress_prediction,
            termination_logits=termination_logits,
            progress_target=progress_target,
            termination_target=termination_target,
            positive_weight=self.config.image_only_terminator_end_pos_weight,
            termination_only=self.config.image_only_terminator_termination_only,
        )

    def _wrist_only_terminator_objective(
        self, batch: dict
    ) -> tuple[Tensor, dict[str, float]]:
        required = (
            "skill_ds",
            "skill_de",
            "observation.images.wrist_image",
        )
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"Wrist-only terminator training batch is missing {missing}.")
        terminator = self.model.fsq_wrist_term_train
        if terminator is None:
            raise RuntimeError("Wrist-only terminator training is disabled.")
        device = next(terminator.parameters()).device
        dtype = next(terminator.parameters()).dtype
        z_q = self._code_to_zq(
            self._true_skill_code(batch).to(self._fsq_strides.device)
        ).to(device=device, dtype=dtype)
        progress_prediction, termination_logits = terminator(
            z_q,
            self._as_channels_first(batch["observation.images.wrist_image"]).to(
                device=device, dtype=dtype
            ),
        )
        progress_target, termination_target = self._termination_targets(
            batch, device, self.config.wrist_only_terminator_end_target_sigma
        )
        return self._termination_loss_and_metrics(
            prefix="wrist_terminator",
            progress_prediction=progress_prediction,
            termination_logits=termination_logits,
            progress_target=progress_target,
            termination_target=termination_target,
            positive_weight=self.config.wrist_only_terminator_end_pos_weight,
            termination_only=self.config.wrist_only_terminator_termination_only,
        )

    def _state_only_terminator_objective(
        self, batch: dict
    ) -> tuple[Tensor, dict[str, float]]:
        required = ("skill_ds", "skill_de")
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"State-only terminator training batch is missing {missing}.")
        terminator = self.model.fsq_state_term_train
        if terminator is None:
            raise RuntimeError("State-only terminator training is disabled.")
        states = self._state_sequence(batch, label="State-only terminator")
        z_q = self._code_to_zq(
            self._true_skill_code(batch).to(self._fsq_strides.device)
        ).to(device=states.device, dtype=states.dtype)
        lengths, valid, progress_target, termination_target = (
            self._state_sequence_targets(
                batch=batch,
                sequence_length=states.shape[1],
                device=states.device,
                sigma=self.config.state_only_terminator_end_target_sigma,
            )
        )
        compact_states = StateSkillRNNTerminator.compact_valid_suffix(states, lengths)
        batch_size, sequence_length, state_dim = compact_states.shape
        sequence_z_q = z_q[:, None, :].expand(-1, sequence_length, -1)
        progress, logits = terminator.forward_outputs(
            sequence_z_q.reshape(batch_size * sequence_length, -1),
            compact_states.reshape(batch_size * sequence_length, state_dim),
        )
        progress = progress.view(batch_size, sequence_length)
        logits = logits.view(batch_size, sequence_length)
        return self._state_sequence_loss_and_metrics(
            prefix="state_terminator",
            progress_prediction=progress,
            termination_logits=logits,
            progress_target=progress_target,
            termination_target=termination_target,
            valid=valid,
            positive_weight=self.config.state_only_terminator_end_pos_weight,
            balance_positive_negative=(
                self.config.state_only_terminator_balance_positive_negative
            ),
            termination_only=self.config.state_only_terminator_termination_only,
        )

    def _state_rnn_terminator_objective(
        self, batch: dict
    ) -> tuple[Tensor, dict[str, float]]:
        required = ("skill_ds", "skill_de")
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"State-RNN terminator training batch is missing {missing}.")
        terminator = self.model.fsq_state_rnn_term_train
        if terminator is None:
            raise RuntimeError("State-RNN terminator training is disabled.")
        states = self._state_sequence(batch, label="State-RNN terminator")
        if states.shape[1] != self.config.state_rnn_terminator_sequence_length:
            raise ValueError(
                "State-RNN dataset window does not match sequence_length: "
                f"batch={states.shape[1]}, "
                f"config={self.config.state_rnn_terminator_sequence_length}."
            )
        z_q = self._code_to_zq(
            self._true_skill_code(batch).to(self._fsq_strides.device)
        ).to(device=states.device, dtype=states.dtype)
        valid_lengths, valid, progress_target, termination_target = (
            self._state_sequence_targets(
                batch=batch,
                sequence_length=states.shape[1],
                device=states.device,
                sigma=self.config.state_rnn_terminator_end_target_sigma,
            )
        )
        progress, logits, _ = terminator.forward_all_outputs(
            z_q,
            states,
            lengths=valid_lengths,
        )
        objective, metrics = self._state_sequence_loss_and_metrics(
            prefix="state_rnn_terminator",
            progress_prediction=progress,
            termination_logits=logits,
            progress_target=progress_target,
            termination_target=termination_target,
            valid=valid,
            positive_weight=self.config.state_rnn_terminator_end_pos_weight,
            balance_positive_negative=(
                self.config.state_rnn_terminator_balance_positive_negative
            ),
            termination_only=self.config.state_rnn_terminator_termination_only,
        )
        metrics["state_rnn_terminator/mean_valid_length"] = (
            valid_lengths.float().mean().item()
        )
        return objective, metrics

    @torch.no_grad()
    def state_only_terminator_predict(
        self,
        skill_code: Tensor,
        normalized_state: Tensor,
    ) -> Tensor:
        """Return state-only boundary probabilities for normalized proprio."""
        _, probability = self.state_only_terminator_predict_outputs(
            skill_code,
            normalized_state,
        )
        return probability

    @torch.no_grad()
    def state_only_terminator_predict_outputs(
        self,
        skill_code: Tensor,
        normalized_state: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(progress, boundary_probability)`` for normalized proprio."""
        terminator = self.model.fsq_state_term_train
        if terminator is None:
            raise RuntimeError("State-only terminator is not attached.")
        device = next(terminator.parameters()).device
        dtype = next(terminator.parameters()).dtype
        z_q = self._code_to_zq(skill_code.to(self._fsq_strides.device)).to(
            device=device,
            dtype=dtype,
        )
        state = normalized_state.to(device=device, dtype=dtype)[
            ..., : self.config.max_state_dim
        ]
        progress, logits = terminator.forward_outputs(z_q, state)
        return progress, logits.sigmoid()

    @torch.no_grad()
    def state_rnn_terminator_predict(
        self,
        skill_code: Tensor,
        normalized_state: Tensor,
        hidden: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Online recurrent boundary prediction with explicit hidden I/O."""
        _, probability, next_hidden = self.state_rnn_terminator_predict_outputs(
            skill_code,
            normalized_state,
            hidden,
        )
        return probability, next_hidden

    @torch.no_grad()
    def state_rnn_terminator_predict_outputs(
        self,
        skill_code: Tensor,
        normalized_state: Tensor,
        hidden: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return online ``(progress, boundary_probability, next_hidden)``."""
        terminator = self.model.fsq_state_rnn_term_train
        if terminator is None:
            raise RuntimeError("State-RNN terminator is not attached.")
        device = next(terminator.parameters()).device
        dtype = next(terminator.parameters()).dtype
        z_q = self._code_to_zq(skill_code.to(self._fsq_strides.device)).to(
            device=device,
            dtype=dtype,
        )
        state = normalized_state.to(device=device, dtype=dtype)[
            ..., : self.config.max_state_dim
        ]
        if hidden is not None:
            hidden = hidden.to(device=device, dtype=dtype)
        progress, logits, next_hidden = terminator.step_outputs(z_q, state, hidden)
        return progress, logits.sigmoid(), next_hidden

    def _skill_predictor_objective(self, batch: dict) -> tuple[Tensor, dict[str, float]]:
        from lerobot.configs.skill_predictor_modes import (
            PREDICTOR_TOP_ZOOM, PREDICTOR_START_XYZ,
            predictor_relative_xyz, predictor_skill_conditions_xyz,
            predictor_uses_previous_skill, predictor_uses_proprio, predictor_uses_wrist, predictor_uses_top_crop,
        )

        predictor = self.model.skill_predictor
        if predictor is None:
            raise RuntimeError("Skill predictor training is disabled.")
        mode = self.config.skill_predictor_mode
        uses_wrist = predictor_uses_wrist(mode)
        relative_xyz = predictor_relative_xyz(mode, self.config.skill_predictor_end_state_mode)
        uses_crop = predictor_uses_top_crop(mode)
        required = (
            "skill_start_image",
            "skill_code",
            OBS_LANGUAGE_TOKENS,
            OBS_LANGUAGE_ATTENTION_MASK,
        )
        if uses_wrist:
            required += ("skill_start_wrist_image",)
            if self.config.bimanual_spatial_auxiliary:
                required += ("skill_start_right_wrist_image",)
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"Skill predictor training batch is missing {missing}.")
        device = next(predictor.parameters()).device
        history_kwargs = {}
        if predictor_uses_previous_skill(mode):
            if "skill_previous_code" not in batch:
                raise ValueError("Preskill Predictor training requires skill_previous_code from the dataset.")
            history_kwargs["previous_skill_code"] = batch["skill_previous_code"].to(device)
        target = batch["skill_code"].to(device).view(-1).long().clamp(
            0, self.config.skill_vocab_size - 1
        )
        images = [
            self._as_channels_first(batch["skill_start_image"]).to(device),
        ]
        if uses_wrist:
            images.append(self._as_channels_first(batch["skill_start_wrist_image"]).to(device))
            if self.config.bimanual_spatial_auxiliary:
                images.append(self._as_channels_first(batch["skill_start_right_wrist_image"]).to(device))
        tokens = batch[OBS_LANGUAGE_TOKENS].to(device)
        token_mask = batch[OBS_LANGUAGE_ATTENTION_MASK].to(device)
        if self.config.skill_predictor_focus_uv_enabled:
            missing_focus = [
                key for key in (SKILL_FOCUS_UV, SKILL_FOCUS_VALID) if key not in batch
            ]
            if missing_focus:
                raise ValueError(
                    "Focus-UV predictor training batch is missing "
                    f"{missing_focus}; rebuild the SkillVLA dataset with focus_uv.enabled=true."
                )
            objective, joint_metrics = predictor.loss_with_focus_uv(
                images,
                tokens,
                token_mask,
                target,
                batch[SKILL_FOCUS_UV].to(device),
                batch[SKILL_FOCUS_VALID].to(device),
                **history_kwargs,
            )
            output = {
                # Preserve the historical meaning of skill_predictor/loss so
                # old and UV-augmented runs remain directly comparable.
                "skill_predictor/loss": joint_metrics["skill_loss"],
                "skill_predictor/skill_accuracy": joint_metrics["skill_accuracy"],
                "skill_predictor/focus_uv_loss": joint_metrics["focus_uv_loss"],
                "skill_predictor/focus_uv_mae": joint_metrics["focus_uv_mae"],
                "skill_predictor/focus_uv_valid_fraction": joint_metrics[
                    "focus_uv_valid_fraction"
                ],
                "skill_predictor/total_loss": joint_metrics["total_loss"],
            }
            for metric in (
                "focus_uv_original_valid_fraction",
                "focus_uv_clipped_supervision_fraction",
                "focus_uv_crop_clipped_fraction",
                "focus_uv_crop_masked_fraction",
            ):
                if metric in joint_metrics:
                    output[f"skill_predictor/{metric}"] = joint_metrics[metric]
        elif self.config.skill_predictor_end_state_mode != "off":
            missing_end = [
                key for key in (SKILL_END_STATE, SKILL_END_STATE_VALID) if key not in batch
            ]
            if missing_end:
                raise ValueError(
                    "End-state predictor training batch is missing "
                    f"{missing_end}; load the existing skill-focus occurrence index and state parquet."
                )
            origin_kwargs = {}
            if relative_xyz:
                origin = batch.get(PREDICTOR_START_XYZ, batch.get("skill_start_state"))
                if origin is None:
                    raise ValueError("Mode3 needs raw jittered skill_start_state for its relative XYZ target.")
                origin_kwargs["start_xyz"] = origin.to(device)
            objective, joint_metrics = predictor.loss_with_end_state(
                images,
                tokens,
                token_mask,
                target,
                batch[SKILL_END_STATE].to(device),
                batch[SKILL_END_STATE_VALID].to(device),
                predicted_skill_probability=(
                    self._end_state_predicted_skill_probability()
                ),
                **history_kwargs,
                **origin_kwargs,
            )
            output = {
                "skill_predictor/loss": joint_metrics["skill_loss"],
                "skill_predictor/skill_accuracy": joint_metrics["skill_accuracy"],
                "skill_predictor/end_state_loss": joint_metrics["end_state_loss"],
                "skill_predictor/end_state_mae": joint_metrics["end_state_mae"],
                "skill_predictor/end_xyz_loss": joint_metrics["end_xyz_loss"],
                "skill_predictor/end_xyz_mae": joint_metrics["end_xyz_mae"],
                "skill_predictor/end_state_valid_fraction": joint_metrics["end_state_valid_fraction"],
                "skill_predictor/end_state_skill_conditioned": float(
                    predictor_skill_conditions_xyz(mode)
                ),
                "skill_predictor/end_state_predicted_skill_probability": joint_metrics[
                    "end_state_predicted_skill_probability"
                ],
                "skill_predictor/end_state_predicted_skill_fraction": joint_metrics[
                    "end_state_predicted_skill_fraction"
                ],
                "skill_predictor/end_state_condition_skill_accuracy": joint_metrics[
                    "end_state_condition_skill_accuracy"
                ],
                "skill_predictor/total_loss": joint_metrics["total_loss"],
            }
            if "end_rest_loss" in joint_metrics:
                output["skill_predictor/end_rest_loss"] = joint_metrics["end_rest_loss"]
                output["skill_predictor/end_rest_mae"] = joint_metrics["end_rest_mae"]
        else:
            objective, accuracy = predictor.loss(
                images, tokens, token_mask, target, **history_kwargs
            )
            output = {
                "skill_predictor/loss": objective.detach().item(),
                "skill_predictor/skill_accuracy": float(accuracy),
            }
        output.update({
            "skill_predictor/relative_xyz": float(relative_xyz),
            "skill_predictor/wrist_input_enabled": float(uses_wrist),
            "skill_predictor/proprio_input_enabled": float(predictor_uses_proprio(mode)),
            "skill_predictor/top_zoom": PREDICTOR_TOP_ZOOM if uses_crop else 1.0,
            "skill_predictor/top_crop_uniform": float(uses_crop),
            "skill_predictor/uv_crop_coordinates": float(uses_crop and self.config.skill_predictor_focus_uv_enabled),
            "skill_predictor/all_layers": float(self.config.skill_predictor_all_layers),
            "skill_predictor/previous_skill_enabled": float(bool(history_kwargs)),
            "skill_predictor/previous_skill_bos_fraction": (
                float((history_kwargs["previous_skill_code"] == -1).float().mean())
                if history_kwargs else 0.0
            ),
            "skill_predictor/lora_layers": float(predictor.lora_layer_count),
            "skill_predictor/vlm_trainable": float(
                not self.config.skill_predictor_freeze_vlm or self.config.skill_predictor_train_vision_encoder
            ),
            "skill_predictor/vlm_full_trainable": float(not self.config.skill_predictor_freeze_vlm),
            "skill_predictor/vision_encoder_trainable": float(
                not self.config.skill_predictor_freeze_vlm or self.config.skill_predictor_train_vision_encoder
            ),
            "skill_predictor/focus_uv_enabled": float(
                self.config.skill_predictor_focus_uv_enabled
            ),
            "skill_predictor/end_state_enabled": float(
                self.config.skill_predictor_end_state_mode != "off"
            ),
            "skill_predictor/deadzone_frac": self.config.skill_predictor_deadzone_frac,
        })
        return objective, output

    def forward(self, batch: dict, reduction: str = "mean"):
        if reduction != "mean":
            raise ValueError("skill_aux does not support per-sample/RABC reduction.")
        objectives: list[Tensor] = []
        metrics: dict[str, float] = {}
        if self.config.train_terminator:
            objective, output = self._terminator_objective(batch)
            objectives.append(objective)
            metrics.update(output)
        if self.config.train_image_only_terminator:
            objective, output = self._image_only_terminator_objective(batch)
            objectives.append(objective)
            metrics.update(output)
        if self.config.train_wrist_only_terminator:
            objective, output = self._wrist_only_terminator_objective(batch)
            objectives.append(objective)
            metrics.update(output)
        if self.config.train_state_only_terminator:
            objective, output = self._state_only_terminator_objective(batch)
            objectives.append(objective)
            metrics.update(output)
        if self.config.train_state_rnn_terminator:
            objective, output = self._state_rnn_terminator_objective(batch)
            objectives.append(objective)
            metrics.update(output)
        if self.config.train_skill_predictor:
            objective, output = self._skill_predictor_objective(batch)
            objectives.append(objective)
            metrics.update(output)
        if not objectives:
            raise RuntimeError("No auxiliary objective is enabled.")
        return torch.stack(objectives).sum(), metrics

    def get_optim_params(self) -> list[dict]:
        if self.config.skillvla_backbone.startswith("groot_") and self.config.groot_optimizer_grouping == "native_n17":
            from lerobot.policies.skill_groot.optimizer import native_parameter_groups
            return native_parameter_groups(self)
        groups: list[dict] = []
        terminator = self.model.fsq_term_train
        if terminator is not None:
            params = [parameter for parameter in terminator.parameters() if parameter.requires_grad]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": self.config.optimizer_lr * self.config.terminator_lr_scale,
                        "lr_scale": self.config.terminator_lr_scale,
                        "group_name": "terminator",
                    }
                )
        image_terminator = self.model.fsq_image_term_train
        if image_terminator is not None:
            params = [
                parameter
                for parameter in image_terminator.parameters()
                if parameter.requires_grad
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": self.config.optimizer_lr
                        * self.config.image_only_terminator_lr_scale,
                        "lr_scale": self.config.image_only_terminator_lr_scale,
                        "group_name": "image_terminator",
                    }
                )
        wrist_terminator = self.model.fsq_wrist_term_train
        if wrist_terminator is not None:
            params = [
                parameter
                for parameter in wrist_terminator.parameters()
                if parameter.requires_grad
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": self.config.optimizer_lr
                        * self.config.wrist_only_terminator_lr_scale,
                        "lr_scale": self.config.wrist_only_terminator_lr_scale,
                        "group_name": "wrist_terminator",
                    }
                )
        state_terminator = self.model.fsq_state_term_train
        if state_terminator is not None:
            params = [
                parameter
                for parameter in state_terminator.parameters()
                if parameter.requires_grad
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": self.config.optimizer_lr
                        * self.config.state_only_terminator_lr_scale,
                        "lr_scale": self.config.state_only_terminator_lr_scale,
                        "group_name": "state_terminator",
                    }
                )
        state_rnn_terminator = self.model.fsq_state_rnn_term_train
        if state_rnn_terminator is not None:
            params = [
                parameter
                for parameter in state_rnn_terminator.parameters()
                if parameter.requires_grad
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": self.config.optimizer_lr
                        * self.config.state_rnn_terminator_lr_scale,
                        "lr_scale": self.config.state_rnn_terminator_lr_scale,
                        "group_name": "state_rnn_terminator",
                    }
                )
        predictor = self.model.skill_predictor
        if predictor is not None:
            reader_head = [
                parameter
                for parameter in predictor.reader_head_parameters()
                if parameter.requires_grad
            ]
            if reader_head:
                groups.append(
                    {
                        "params": reader_head,
                        "lr": self.config.optimizer_lr * self.config.skill_predictor_lr_scale,
                        "lr_scale": self.config.skill_predictor_lr_scale,
                        "group_name": "skill_predictor_reader_head",
                    }
                )
            lora = [
                parameter for parameter in predictor.lora_parameters() if parameter.requires_grad
            ]
            if lora:
                groups.append(
                    {
                        "params": lora,
                        "lr": self.config.optimizer_lr
                        * self.config.skill_predictor_lora_lr_scale,
                        "lr_scale": self.config.skill_predictor_lora_lr_scale,
                        "group_name": "skill_predictor_lora",
                    }
                )
            vlm = [
                parameter
                for parameter in predictor.vlm_parameters()
                if parameter.requires_grad
            ]
            if vlm:
                groups.append(
                    {
                        "params": vlm,
                        "lr": self.config.optimizer_lr
                        * self.config.skill_predictor_vlm_lr_scale,
                        "lr_scale": self.config.skill_predictor_vlm_lr_scale,
                        "group_name": "skill_predictor_vlm",
                    }
                )
        if not groups:
            raise RuntimeError("The auxiliary optimizer has no trainable parameters.")
        return groups

    def isolated_main_optimizer_grad_groups(self) -> dict[str, list[nn.Parameter]]:
        groups: dict[str, list[nn.Parameter]] = {}
        terminator = self.model.fsq_term_train
        if terminator is not None:
            params = [parameter for parameter in terminator.parameters() if parameter.requires_grad]
            if params:
                groups["terminator"] = params
        image_terminator = self.model.fsq_image_term_train
        if image_terminator is not None:
            params = [
                parameter
                for parameter in image_terminator.parameters()
                if parameter.requires_grad
            ]
            if params:
                groups["image_terminator"] = params
        wrist_terminator = self.model.fsq_wrist_term_train
        if wrist_terminator is not None:
            params = [
                parameter
                for parameter in wrist_terminator.parameters()
                if parameter.requires_grad
            ]
            if params:
                groups["wrist_terminator"] = params
        state_terminator = self.model.fsq_state_term_train
        if state_terminator is not None:
            params = [
                parameter
                for parameter in state_terminator.parameters()
                if parameter.requires_grad
            ]
            if params:
                groups["state_terminator"] = params
        state_rnn_terminator = self.model.fsq_state_rnn_term_train
        if state_rnn_terminator is not None:
            params = [
                parameter
                for parameter in state_rnn_terminator.parameters()
                if parameter.requires_grad
            ]
            if params:
                groups["state_rnn_terminator"] = params
        predictor = self.model.skill_predictor
        if predictor is not None:
            params = [
                parameter
                for parameter in predictor.parameters()
                if parameter.requires_grad
            ]
            if params:
                groups["skill_predictor"] = params
        return groups

    def optimizer_metrics(self, optimizer) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for group in optimizer.param_groups:
            name = group.get("group_name")
            if name == "terminator":
                metrics["terminator/lr"] = float(group["lr"])
            elif name == "image_terminator":
                metrics["image_terminator/lr"] = float(group["lr"])
            elif name == "wrist_terminator":
                metrics["wrist_terminator/lr"] = float(group["lr"])
            elif name == "state_terminator":
                metrics["state_terminator/lr"] = float(group["lr"])
            elif name == "state_rnn_terminator":
                metrics["state_rnn_terminator/lr"] = float(group["lr"])
            elif name == "skill_predictor_reader_head":
                metrics["skill_predictor/reader_head_lr"] = float(group["lr"])
            elif name == "skill_predictor_lora":
                metrics["skill_predictor/lora_lr"] = float(group["lr"])
            elif name == "skill_predictor_vlm":
                metrics["skill_predictor/vlm_lr"] = float(group["lr"])
        return metrics

    def parameter_counts(self) -> dict[str, int]:
        def count(module: nn.Module | None, trainable: bool = False) -> int:
            if module is None:
                return 0
            return sum(
                parameter.numel()
                for parameter in module.parameters()
                if not trainable or parameter.requires_grad
            )

        return {
            "total": count(self),
            "trainable": count(self, trainable=True),
            "terminator": count(self.model.fsq_term_train),
            "image_terminator": count(self.model.fsq_image_term_train),
            "wrist_terminator": count(self.model.fsq_wrist_term_train),
            "state_terminator": count(self.model.fsq_state_term_train),
            "state_rnn_terminator": count(self.model.fsq_state_rnn_term_train),
            "skill_predictor": count(self.model.skill_predictor),
        }

    def _load_terminator_warm_start(self, checkpoint_path: str | Path) -> None:
        terminator = self.model.fsq_term_train
        if terminator is None:
            return
        path = Path(checkpoint_path)
        config_path = path / "config.json"
        weights_path = path / "model.safetensors"
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(
                f"Incomplete auxiliary warm-start checkpoint: {path}"
            )
        source = json.loads(config_path.read_text())
        if source.get("type") != "skill_aux" or not source.get(
            "train_terminator", False
        ):
            raise ValueError(
                "Terminator warm-start requires a skill_aux checkpoint with "
                "train_terminator=true."
            )
        expected_contract = {
            "skill_fsq_levels": self.config.skill_fsq_levels,
            "skill_vocab_size": self.config.skill_vocab_size,
            "terminator_context": self.config.terminator_context,
            "terminator_cameras": self.config.terminator_cameras,
            "terminator_arch": self.config.terminator_arch,
            "terminator_vision_backbone": self.config.terminator_vision_backbone,
            "terminator_termination_only": self.config.terminator_termination_only,
            "terminator_progress_detach_backbone": (
                self.config.terminator_progress_detach_backbone
            ),
            "terminator_proprio_history": self.config.terminator_proprio_history,
            "terminator_history_mask_padding": self.config.terminator_history_mask_padding,
            "terminator_history_reset_on_skill": self.config.terminator_history_reset_on_skill,
            "terminator_start_proprio": self.config.terminator_start_proprio,
            "terminator_current_proprio": self.config.terminator_current_proprio,
            "terminator_proprio_conditioning": (
                self.config.terminator_proprio_conditioning
            ),
            "terminator_proprio_noise_magnitude": (
                self.config.terminator_proprio_noise_magnitude
            ),
            "terminator_proprio_noise_distribution": (
                self.config.terminator_proprio_noise_distribution
            ),
            "terminator_proprio_noise_exclude_last_n": (
                self.config.terminator_proprio_noise_exclude_last_n
            ),
            "terminator_proprio_noise_clamp": (
                self.config.terminator_proprio_noise_clamp
            ),
            "terminator_history_length": self.config.terminator_history_length,
            "terminator_history_dim": self.config.terminator_history_dim,
            "terminator_history_layers": self.config.terminator_history_layers,
            "terminator_history_heads": self.config.terminator_history_heads,
            "terminator_chunk_end_pose_mode": (
                self.config.terminator_chunk_end_pose_mode
            ),
            "terminator_chunk_end_state_dim": (
                self.config.terminator_chunk_end_state_dim
            ),
        }
        backward_defaults = {
            "terminator_cameras": "both",
            "terminator_progress_detach_backbone": False,
            "terminator_proprio_history": False,
            "terminator_history_mask_padding": False,
            "terminator_history_reset_on_skill": False,
            "terminator_start_proprio": False,
            "terminator_current_proprio": True,
            "terminator_proprio_conditioning": "tokens",
            "terminator_proprio_noise_magnitude": 0.0,
            "terminator_proprio_noise_distribution": "uniform",
            "terminator_proprio_noise_exclude_last_n": 2,
            "terminator_proprio_noise_clamp": True,
            "terminator_history_length": 20,
            "terminator_history_dim": 128,
            "terminator_history_layers": 2,
            "terminator_history_heads": 4,
            "terminator_chunk_end_pose_mode": "off",
            "terminator_chunk_end_state_dim": 8,
        }
        mismatches = []
        for field, value in expected_contract.items():
            checkpoint_value = source.get(field, backward_defaults.get(field))
            if checkpoint_value != value:
                mismatches.append(
                    f"{field}: checkpoint={checkpoint_value!r}, current={value!r}"
                )
        source_space = str(source.get("skill_code_space_id", "") or "").strip()
        current_space = str(self.config.skill_code_space_id or "").strip()
        if source_space and current_space and source_space != current_space:
            mismatches.append(
                "skill_code_space_id: "
                f"checkpoint={source_space!r}, current={current_space!r}"
            )
        if mismatches:
            raise ValueError(
                "Terminator warm-start contract mismatch: " + "; ".join(mismatches)
            )

        prefix = "model.fsq_term_train."
        target_state = terminator.state_dict()
        with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
            source_keys = {
                key.removeprefix(prefix)
                for key in checkpoint.keys()
                if key.startswith(prefix)
            }
            missing = set(target_state) - source_keys
            unexpected = source_keys - set(target_state)
            if missing or unexpected:
                raise RuntimeError(
                    "Terminator warm-start tensor mismatch: "
                    f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
                )
            with torch.no_grad():
                for key, target in target_state.items():
                    value = checkpoint.get_tensor(prefix + key)
                    if value.shape != target.shape:
                        raise RuntimeError(
                            f"Terminator warm-start shape mismatch for {key}: "
                            f"checkpoint={tuple(value.shape)}, current={tuple(target.shape)}"
                        )
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
        log.info(
            "Loaded %d terminator tensors from %s.", len(target_state), path
        )

    def _load_pi05_predictor_base(self, pretrained_path: str | Path) -> None:
        predictor = self.model.skill_predictor
        if predictor is None:
            return
        path = Path(pretrained_path)
        weights_path = path if path.is_file() else path / "model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(f"pi0.5 predictor base not found: {weights_path}")
        raw_prefix = "paligemma_with_expert.paligemma.model."
        target_prefix = "model.skill_predictor.vlm."
        expected = {
            target_prefix + key
            for key in predictor.vlm.state_dict()
            if ".adapters." not in key
        }
        mapped: dict[str, Tensor] = {}
        with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
            keys = set(checkpoint.keys())
            source_keys = {key.removeprefix('model.'): key for key in keys}
            keys = set(source_keys)
            for key in keys:
                if key.startswith(raw_prefix):
                    target = target_prefix + key.removeprefix(raw_prefix)
                    if target in expected or target.replace(".weight", ".base.weight") in expected:
                        mapped[target] = checkpoint.get_tensor(source_keys[key])
            embedding = target_prefix + "language_model.embed_tokens.weight"
            lm_head = "paligemma_with_expert.paligemma.lm_head.weight"
            if embedding not in mapped and lm_head in keys:
                mapped[embedding] = checkpoint.get_tensor(source_keys[lm_head])
        mapped, routed = route_plain_to_base(mapped, set(self.state_dict()))
        missing = expected - set(mapped)
        if missing:
            raise RuntimeError(
                "The pi0.5 checkpoint is incomplete for the predictor VLM; "
                f"missing={sorted(missing)[:20]}."
            )
        dtype = torch.bfloat16 if self.config.dtype == "bfloat16" else torch.float32
        unexpected = self.load_state_dict(
            {key: value.to(dtype) for key, value in mapped.items()}, strict=False
        ).unexpected_keys
        if unexpected:
            raise RuntimeError(f"Unexpected pi0.5 predictor tensors: {sorted(unexpected)}")
        log.info("Loaded pi0.5 predictor base (%d tensors, %d LoRA routes).", len(mapped), routed)

    def _load_predictor_warm_start(self, checkpoint_path: str | Path) -> None:
        predictor = self.model.skill_predictor
        if predictor is None:
            return
        path = Path(checkpoint_path)
        config_path = path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Predictor warm-start config not found: {config_path}")
        source = json.loads(config_path.read_text())
        if source.get("type") not in {"skill_expert", "skill_aux"}:
            raise ValueError(f"Unsupported predictor checkpoint type {source.get('type')!r}.")
        if not source.get("train_skill_predictor", False):
            raise ValueError("Predictor warm-start checkpoint has no trained predictor.")
        mismatches = [
            f"{field}: checkpoint={_predictor_contract_value(source, field)!r}, "
            f"current={getattr(self.config, field)!r}"
            for field in _PREDICTOR_CHECKPOINT_CONTRACT_FIELDS
            if _predictor_contract_value(source, field) != getattr(self.config, field)
        ]
        if mismatches:
            raise ValueError("Predictor warm-start contract mismatch: " + "; ".join(mismatches))
        if not bool(_predictor_contract_value(source, "skill_predictor_freeze_vlm")) or bool(
            _predictor_contract_value(source, "skill_predictor_train_vision_encoder")
        ):
            loaded = _load_complete_predictor_parameters(predictor, path)
        else:
            loaded = _load_learned_predictor_parameters(predictor, path)
        log.info("Loaded %d learned predictor tensors from %s.", loaded, path)

    def _load_complete_predictor_warm_start(
        self, checkpoint_path: str | Path
    ) -> None:
        predictor = self.model.skill_predictor
        if predictor is None:
            return
        path = Path(checkpoint_path)
        config_path = path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Predictor warm-start config not found: {config_path}"
            )
        source = json.loads(config_path.read_text())
        if source.get("type") != "skill_aux" or not source.get(
            "train_skill_predictor", False
        ):
            raise ValueError(
                "Complete predictor warm-start requires a skill_aux checkpoint "
                "with train_skill_predictor=true."
            )
        # Everything that fixes the module's shape must still match. How the VLM adapts does not,
        # so a NewTask FT run may re-choose it (predictor_ft in the FT YAML) and only gets told.
        mismatches = [
            f"{field}: checkpoint={_predictor_contract_value(source, field)!r}, "
            f"current={getattr(self.config, field)!r}"
            for field in _PREDICTOR_CHECKPOINT_CONTRACT_FIELDS
            if field not in _PREDICTOR_VLM_ADAPTATION_FIELDS
            and _predictor_contract_value(source, field) != getattr(self.config, field)
        ]
        readapted = [
            f"{field}: {_predictor_contract_value(source, field)!r} -> "
            f"{getattr(self.config, field)!r}"
            for field in _PREDICTOR_VLM_ADAPTATION_FIELDS
            if _predictor_contract_value(source, field) != getattr(self.config, field)
        ]
        if readapted:
            log.info("Predictor warm start re-adapts its VLM: %s.", "; ".join(readapted))
        source_space = str(source.get("skill_code_space_id", "") or "").strip()
        current_space = str(self.config.skill_code_space_id or "").strip()
        if source_space and current_space and source_space != current_space:
            mismatches.append(
                "skill_code_space_id: "
                f"checkpoint={source_space!r}, current={current_space!r}"
            )
        if mismatches:
            raise ValueError(
                "Predictor warm-start contract mismatch: " + "; ".join(mismatches)
            )
        # Adapters are the one thing an FT run may start fresh: a checkpoint trained without LoRA
        # has none, and a new adapter is zero-initialized on its B side, so it begins as the
        # identity and cannot disturb the inherited predictor.
        loaded = _load_complete_predictor_parameters(
            predictor,
            path,
            allowed_missing_substrings=(
                (".adapters.",) if self.config.skill_predictor_lora else ()
            ),
        )
        log.info("Loaded %d complete predictor tensors from %s.", loaded, path)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path,
        *,
        config=None,
        strict: bool = False,
        **kwargs,
    ):
        config_path = Path(pretrained_name_or_path) / "config.json"
        source_type = None
        if config_path.is_file():
            source_type = json.loads(config_path.read_text()).get("type")
        if source_type == "skill_aux":
            kwargs["_skip_auxiliary_warm_start"] = True
            return super().from_pretrained(
                pretrained_name_or_path,
                config=config,
                strict=strict,
                **kwargs,
            )
        if config is None:
            raise ValueError("A SkillAuxConfig is required when initializing from pi0.5.")
        policy = cls(config, **kwargs)
        if config.train_skill_predictor:
            if not getattr(config, "skillvla_backbone", "pi05").startswith("groot_"):
                policy._load_pi05_predictor_base(pretrained_name_or_path)
            predictor_checkpoint = str(
                config.skill_predictor_checkpoint_path
                or config.auxiliary_checkpoint_path
                or ""
            ).strip()
            if predictor_checkpoint:
                policy._load_predictor_warm_start(predictor_checkpoint)
        return policy

    def predict_action_chunk(self, batch: dict, **kwargs) -> Tensor:
        del batch, kwargs
        raise RuntimeError("skill_aux is training-only and has no action policy.")

    def select_action(self, batch: dict, **kwargs) -> Tensor:
        del batch, kwargs
        raise RuntimeError("skill_aux is training-only and has no action policy.")
