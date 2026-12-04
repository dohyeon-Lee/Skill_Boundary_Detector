"""pi0.5-VLM skill predictor used by Stage 1 and auxiliary training."""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lerobot.policies.pi05.lora import (
    NamedLoRALinear,
    inject_named_lora,
    set_active_adapters,
    target_names_from_spec,
)
from lerobot.policies.pi05.modeling_pi05 import (
    OPENPI_ATTENTION_MASK_VALUE,
    layernorm_forward,
    resize_with_pad_torch,
)
from lerobot.policies.skillVLA.skill_head import SkillHead
from lerobot.policies.skillVLA.skill_reader import SkillReader
from lerobot.configs.skill_predictor_modes import (
    PREDICTOR_TOP_ZOOM, predictor_relative_xyz, predictor_skill_conditions_xyz,
    predictor_uses_previous_skill, predictor_uses_proprio, predictor_uses_wrist, predictor_uses_top_crop,
)

from .configuration_skill_expert import SkillExpertConfig
from .modeling_utils import build_paligemma_model
from .predictor_image_crop import PredictorTopCrop


class FrozenVLMSkillPredictor(nn.Module):
    """Read skill-start observations and predict skill plus an optional spatial target.

    By default the pi0.5 VLM stays frozen and an optional named LoRA is trained.
    Auxiliary training may instead adapt the image stack or the complete VLM. The
    skill and spatial branches share one VLM forward but use independent readers.
    Both modes condition the spatial reader on selected FSQ coordinates; mode2
    additionally conditions the skill reader on the previous skill.
    """

    def __init__(self, config: SkillExpertConfig):
        super().__init__()
        self.config = config
        if getattr(config, "skillvla_backbone", "pi05").startswith("groot_"):
            from lerobot.policies.skill_groot.predictor import predictor_vlm
            self.vlm = predictor_vlm(config)
        else:
            self.vlm = build_paligemma_model(
                config.skill_predictor_vlm_variant,
                image_size=config.skill_predictor_image_size,
            )
        width = int(self.vlm.language_model.config.hidden_size)
        self.reader = SkillReader(
            width,
            depth=config.skill_predictor_reader_depth,
            heads=config.skill_predictor_reader_heads,
            num_probes=config.skill_predictor_reader_tokens,
        )
        self.head = SkillHead(
            width,
            config.skill_fsq_levels,
            deadzone_frac=config.skill_predictor_deadzone_frac,
        )
        self.previous_skill_projection: nn.Module | None = None
        self.register_parameter("previous_skill_bos", None)
        if self.uses_previous_skill:
            self.previous_skill_projection = nn.Sequential(
                nn.Linear(len(config.skill_fsq_levels), width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            self.previous_skill_bos = nn.Parameter(torch.zeros(width))
        self.focus_uv_reader: SkillReader | None = None
        self.focus_uv_skill_projection: nn.Module | None = None
        self.focus_uv_head: nn.Module | None = None
        self.end_state_reader: SkillReader | None = None
        self.end_state_skill_projection: nn.Module | None = None
        self.end_state_head: nn.Module | None = None
        self.start_proprio_skill_projection: nn.Linear | None = None
        self.start_proprio_end_state_projection: nn.Linear | None = None
        if getattr(config, "skill_predictor_start_proprio", False):
            proprio_dim = int(getattr(config, "skill_predictor_start_proprio_dim", 8))
            self.start_proprio_skill_projection = nn.Linear(proprio_dim, width)
            self.start_proprio_end_state_projection = nn.Linear(proprio_dim, width)
            # A warm-started image/language predictor is unchanged at step zero.
            nn.init.zeros_(self.start_proprio_skill_projection.weight)
            nn.init.zeros_(self.start_proprio_skill_projection.bias)
            nn.init.zeros_(self.start_proprio_end_state_projection.weight)
            nn.init.zeros_(self.start_proprio_end_state_projection.bias)
        if config.skill_predictor_focus_uv_enabled:
            self.focus_uv_reader = SkillReader(
                width,
                depth=config.skill_predictor_reader_depth,
                heads=config.skill_predictor_reader_heads,
                num_probes=config.skill_predictor_reader_tokens,
            )
            self.focus_uv_skill_projection = nn.Sequential(
                nn.Linear(len(config.skill_fsq_levels), width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            self.focus_uv_head = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, 4 if getattr(config, "bimanual_spatial_auxiliary", False) else 2),
                nn.Tanh(),
            )
        if config.skill_predictor_end_state_mode != "off":
            self.end_state_reader = SkillReader(
                width,
                depth=config.skill_predictor_reader_depth,
                heads=config.skill_predictor_reader_heads,
                num_probes=config.skill_predictor_reader_tokens,
            )
            if self.spatial_skill_conditioned:
                self.end_state_skill_projection = nn.Sequential(
                    nn.Linear(len(config.skill_fsq_levels), width),
                    nn.SiLU(),
                    nn.Linear(width, width),
                )
            output_dim = (
                3 if config.skill_predictor_end_state_mode == "xyz"
                else int(config.skill_predictor_end_state_dim)
            )
            self.end_state_head = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, output_dim),
            )

        levels = torch.tensor(config.skill_fsq_levels, dtype=torch.long)
        strides = torch.ones_like(levels)
        for index in range(1, len(config.skill_fsq_levels)):
            strides[index] = strides[index - 1] * levels[index - 1]
        self.register_buffer("_focus_fsq_levels", levels, persistent=False)
        self.register_buffer("_focus_fsq_strides", strides, persistent=False)
        self.register_buffer(
            "_focus_fsq_half", (levels - 1).float() / 2.0, persistent=False
        )

        self.lora_layer_count = 0
        if config.skill_predictor_lora:
            self.lora_layer_count = self.add_lora_adapter(
                "skill",
                config.skill_predictor_lora_targets,
                config.skill_predictor_lora_rank,
                config.skill_predictor_lora_alpha,
                config.skill_predictor_lora_dropout,
            )

        # The main Stage-1 optimizer must never register predictor parameters.
        self.vlm.requires_grad_(False)
        self.reader.requires_grad_(False)
        self.head.requires_grad_(False)
        if self.previous_skill_projection is not None:
            self.previous_skill_projection.requires_grad_(False)
            self.previous_skill_bos.requires_grad_(False)
        if self.focus_uv_reader is not None:
            self.focus_uv_reader.requires_grad_(False)
            self.focus_uv_skill_projection.requires_grad_(False)
            self.focus_uv_head.requires_grad_(False)
        if self.end_state_reader is not None:
            self.end_state_reader.requires_grad_(False)
            if self.end_state_skill_projection is not None:
                self.end_state_skill_projection.requires_grad_(False)
            self.end_state_head.requires_grad_(False)
        if self.start_proprio_skill_projection is not None:
            self.start_proprio_skill_projection.requires_grad_(False)
            self.start_proprio_end_state_projection.requires_grad_(False)
        self._train_vlm_base = False
        self._train_vision_encoder = False
        self._gradient_checkpointing_enabled = False
        self.vlm.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self._train_vlm_base:
            self.vlm.train(mode)
        else:
            self.vlm.eval()
            if self._train_vision_encoder:
                self.vlm.vision_tower.train(mode)
                self.vlm.multi_modal_projector.train(mode)
        # Frozen language weights still need an autograd path for the image
        # stack. Train mode enables LM checkpointing or adapter dropout without
        # unfreezing any base language parameters.
        if not self._train_vlm_base and (
            self._lora_attached_to_loss
            or (self._train_vision_encoder and self._gradient_checkpointing_enabled)
        ):
            self.vlm.language_model.train(mode)
        return self

    @property
    def _lora_attached_to_loss(self) -> bool:
        return bool(
            self.config.skill_predictor_lora
            and not self.config.skill_predictor_detach_vlm
        )

    @property
    def _vlm_attached_to_loss(self) -> bool:
        return self._train_vlm_base or self._train_vision_encoder or self._lora_attached_to_loss

    def set_train_vlm_base(self, enabled: bool) -> None:
        """Enable complete VLM co-training for the auxiliary predictor only."""
        enabled = bool(enabled)
        if enabled and self.config.skill_predictor_lora:
            raise ValueError("Complete predictor-VLM co-training cannot use LoRA.")
        self._train_vlm_base = enabled
        self._train_vision_encoder = False
        self.vlm.requires_grad_(enabled)
        if enabled:
            self.vlm.train(self.training)
        else:
            self.vlm.eval()

    def set_train_vision_encoder(self, enabled: bool) -> None:
        """Adapt SigLIP + image-language projector, keeping language-model base fixed.

        The frozen LM MUST still backpropagate to its image inputs: this is
        parameter freezing, not detaching the VLM memory from the loss.
        """
        if enabled and self._train_vlm_base:
            raise ValueError("Choose complete VLM or vision-only training, not both.")
        self._train_vision_encoder = bool(enabled)
        if not self._train_vlm_base:
            self.vlm.vision_tower.requires_grad_(enabled)
            self.vlm.multi_modal_projector.requires_grad_(enabled)
        self.train(self.training)

    def vlm_parameters(self) -> list[nn.Parameter]:
        if self._train_vlm_base:
            return list(self.vlm.parameters())
        if self._train_vision_encoder:
            return [*self.vlm.vision_tower.parameters(), *self.vlm.multi_modal_projector.parameters()]
        return []

    def reader_head_parameters(self) -> list[nn.Parameter]:
        parameters = [*self.reader.parameters(), *self.head.parameters()]
        if self.previous_skill_projection is not None:
            parameters.extend(self.previous_skill_projection.parameters())
            parameters.append(self.previous_skill_bos)
        if self.focus_uv_reader is not None:
            parameters.extend(self.focus_uv_reader.parameters())
            parameters.extend(self.focus_uv_skill_projection.parameters())
            parameters.extend(self.focus_uv_head.parameters())
        if self.end_state_reader is not None:
            parameters.extend(self.end_state_reader.parameters())
            if self.end_state_skill_projection is not None:
                parameters.extend(self.end_state_skill_projection.parameters())
            parameters.extend(self.end_state_head.parameters())
        if self.start_proprio_skill_projection is not None:
            parameters.extend(self.start_proprio_skill_projection.parameters())
            parameters.extend(self.start_proprio_end_state_projection.parameters())
        return parameters

    @property
    def uses_previous_skill(self) -> bool:
        return predictor_uses_previous_skill(getattr(self.config, "skill_predictor_mode", "mode1"))

    @property
    def spatial_skill_conditioned(self) -> bool:
        return predictor_skill_conditions_xyz(getattr(self.config, "skill_predictor_mode", "mode1"))

    @property
    def relative_xyz(self) -> bool:
        return predictor_relative_xyz(
            getattr(self.config, "skill_predictor_mode", "mode1"), self.config.skill_predictor_end_state_mode
        )

    @property
    def uses_top_crop(self) -> bool:
        return predictor_uses_top_crop(getattr(self.config, "skill_predictor_mode", "mode1"))

    @property
    def uses_wrist(self) -> bool:
        return predictor_uses_wrist(getattr(self.config, "skill_predictor_mode", "mode1"))

    @property
    def uses_proprio(self) -> bool:
        return predictor_uses_proprio(getattr(self.config, "skill_predictor_mode", "mode1"))

    def absolute_end_state(self, prediction: Tensor, start_xyz: Tensor) -> Tensor:
        """Restore the Predictor's displacement OUTSIDE the network, once per skill call.

        Both arguments use episode-grounded metre coordinates, never normalized state.
        The origin must be the observation used for this Predictor invocation.
        """
        if not self.relative_xyz:
            return prediction
        # Reconstruct in metres at FP32 precision, even for a BF16 VLM/head.
        prediction = prediction.float()
        origin = start_xyz.to(device=prediction.device, dtype=torch.float32)[..., :3]
        if origin.shape != prediction.shape:
            raise ValueError(f"Mode3 XYZ origin/output shapes differ: {origin.shape} vs {prediction.shape}.")
        return prediction + origin

    def top_crop(self, image: Tensor, *, training: bool | None = None) -> PredictorTopCrop:
        return PredictorTopCrop.sample(
            image, zoom=PREDICTOR_TOP_ZOOM,
            training=self.training if training is None else training,
            model_size=self.config.skill_predictor_image_size,
            uv_coordinate_frame=self.config.skill_predictor_uv_coordinate_frame,
        )

    def prepare_top_image(self, image: Tensor, *, top_crop: PredictorTopCrop | None = None) -> Tensor:
        """Mode3: 1.1x zoom, independent uniform integer crop per sample; center at eval.

        Operates on the original image before the ordinary model-size resize.
        A supplied draw also transforms the UV label; XYZ does not use that transform.
        """
        if not self.uses_top_crop:
            return image
        return (top_crop or self.top_crop(image)).apply(image)

    def focus_uv_in_original_frame(
        self, uv: Tensor, top_image: Tensor, *, top_crop: PredictorTopCrop | None = None,
    ) -> Tensor:
        """UV VSA consumes original-frame coordinates, never Predictor crop coordinates."""
        if not self.uses_top_crop:
            return uv
        crop = top_crop or self.top_crop(top_image, training=False)
        if getattr(self.config, "bimanual_spatial_auxiliary", False):
            points = uv.reshape(-1, 2, 2)
            return torch.stack([crop.to_original_uv(points[:, arm]) for arm in range(2)], dim=1).flatten(1)
        return crop.to_original_uv(uv)

    def skill_reader_hidden(
        self,
        memory: Tensor,
        key_ignore: Tensor,
        start_state: Tensor | None = None,
        previous_skill_code: Tensor | None = None,
    ) -> Tensor:
        """Read shared memory with independent start-proprio/previous-skill conditions.

        -1 explicitly denotes episode BOS; missing history is never silently
        treated as BOS. No history dropout or sampled previous predictions.
        """
        condition = self.start_proprio_condition(
            start_state, branch="skill", dtype=memory.dtype
        )
        if self.uses_previous_skill:
            if previous_skill_code is None:
                raise ValueError("Preskill Predictor requires skill_previous_code (-1 for BOS).")
            previous = previous_skill_code.to(device=memory.device).reshape(-1)
            if previous.is_floating_point() or previous.dtype == torch.bool:
                raise ValueError("skill_previous_code must contain integer FSQ codes or -1 for BOS.")
            if previous.shape != (memory.shape[0],):
                raise ValueError("skill_previous_code must contain one code per observation.")
            if bool(((previous < -1) | (previous >= self.config.skill_vocab_size)).any()):
                raise ValueError("skill_previous_code is outside the FSQ vocabulary/BOS range.")
            coordinates = self._skill_code_coordinates(previous.clamp_min(0), memory.dtype)
            projected = self.previous_skill_projection(coordinates)
            previous_condition = torch.where(
                (previous == -1)[:, None],
                self.previous_skill_bos.to(dtype=projected.dtype)[None],
                projected,
            ).to(dtype=memory.dtype)
            condition = previous_condition if condition is None else condition + previous_condition
        return self.reader(memory, key_ignore, probe_condition=condition)

    def start_proprio_condition(
        self,
        start_state: Tensor | None,
        *,
        branch: str,
        dtype: torch.dtype,
    ) -> Tensor | None:
        """Project skill-start proprioception into one reader's probe space."""
        projection = (
            self.start_proprio_skill_projection
            if branch == "skill"
            else self.start_proprio_end_state_projection
            if branch == "end_state"
            else None
        )
        if branch not in {"skill", "end_state"}:
            raise ValueError(f"Unknown Predictor proprio branch: {branch!r}.")
        if projection is None:
            if start_state is not None:
                raise RuntimeError(
                    "Predictor received start proprioception but its adapter is disabled."
                )
            return None
        if start_state is None:
            raise ValueError("Predictor start-proprioception adapter requires skill_start_state.")
        expected = int(getattr(self.config, "skill_predictor_start_proprio_dim", 8))
        state = start_state
        if state.ndim == 3:
            state = state[:, -1]
        if state.ndim != 2 or state.shape[1] < expected:
            raise ValueError(
                "skill_start_state must have shape [B,>=D], got "
                f"{tuple(state.shape)} for D={expected}."
            )
        return projection(
            state[:, :expected].to(
                device=projection.weight.device,
                dtype=projection.weight.dtype,
            )
        ).to(dtype=dtype)

    def add_lora_adapter(
        self,
        name: str,
        targets: str,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> int:
        """Attach one independently selectable LoRA branch to the frozen VLM."""
        target_names = target_names_from_spec(targets)
        wrapped = inject_named_lora(
            self.vlm.language_model,
            target_names,
            name,
            rank,
            alpha,
            dropout,
        )
        if wrapped == 0:
            raise RuntimeError(
                f"{name} LoRA did not match any VLM projection; targets={targets!r}."
            )
        qkvo = {"q_proj", "k_proj", "v_proj", "o_proj"}
        if target_names == qkvo:
            expected = 4 * int(
                self.vlm.language_model.config.num_hidden_layers
            )
            if wrapped != expected:
                raise RuntimeError(
                    f"{name} Q/K/V/O LoRA must cover every VLM layer; "
                    f"wrapped={wrapped}, expected={expected}."
                )
        return wrapped

    def adapter_parameters(self, name: str) -> list[nn.Parameter]:
        parameters: list[nn.Parameter] = []
        for module in self.vlm.language_model.modules():
            if isinstance(module, NamedLoRALinear) and name in module.adapters:
                parameters.extend(module.adapters[name].parameters())
        return parameters

    def lora_parameters(self) -> list[nn.Parameter]:
        return self.adapter_parameters("skill")

    def set_adapter_training(self, name: str, mode: bool) -> None:
        """Toggle only one adapter's dropout/training state, not the base VLM."""
        for module in self.vlm.language_model.modules():
            if isinstance(module, NamedLoRALinear) and name in module.adapters:
                module.adapters[name].train(mode)

    def auxiliary_parameters(self) -> list[nn.Parameter]:
        return [
            *self.reader_head_parameters(),
            *self.lora_parameters(),
            *self.vlm_parameters(),
        ]

    def gradient_checkpointing_enable(self, *, llm: bool = True, vision: bool = True) -> None:
        self._gradient_checkpointing_enabled = bool(llm or vision)
        # PiGemma decoder layers inherit Transformers' GradientCheckpointingLayer.
        # Calling the public enable method propagates both the flag and the
        # checkpoint function to every layer; setting only the top-level boolean
        # leaves the layer loop completely uncheckpointed.
        if llm:
            self.vlm.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if vision and (self._train_vlm_base or self._train_vision_encoder):
            self.vlm.vision_tower.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.train(self.training)

    @staticmethod
    def _activate_skill_adapter() -> None:
        # Sticky selection is required when a checkpointed forward is later
        # recomputed during backward.
        set_active_adapters({"skill"})

    def _preprocess_image(self, image: Tensor) -> Tensor:
        image = image.to(torch.float32)
        channels_first = image.shape[1] == 3
        if channels_first:
            image = image.permute(0, 2, 3, 1)
        target = (self.config.skill_predictor_image_size,) * 2
        if tuple(image.shape[1:3]) != target:
            image = resize_with_pad_torch(image, *target)
        image = image * 2.0 - 1.0
        return image.permute(0, 3, 1, 2) if channels_first else image

    def _embed_prefix(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        *,
        top_crop: PredictorTopCrop | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        embeddings: list[Tensor] = []
        padding: list[Tensor] = []
        is_language: list[bool] = []
        working_dtype = self.vlm.language_model.embed_tokens.weight.dtype

        selected = images if self.uses_wrist else images[:1]
        for index, image in enumerate(selected):
            if index == 0:
                image = self.prepare_top_image(image, top_crop=top_crop)
            image = self._preprocess_image(image)
            output_dtype = image.dtype
            image_output = self.vlm.get_image_features(image)
            image_embedding = image_output.pooler_output * math.sqrt(
                image_output.pooler_output.shape[-1]
            )
            image_embedding = image_embedding.to(output_dtype)
            token_count = image_embedding.shape[1]
            embeddings.append(image_embedding)
            padding.append(
                torch.ones(
                    image_embedding.shape[0],
                    token_count,
                    dtype=torch.bool,
                    device=image_embedding.device,
                )
            )
            is_language.extend([False] * token_count)

        language_embedding = self.vlm.language_model.embed_tokens(language_tokens)
        language_embedding = language_embedding * math.sqrt(language_embedding.shape[-1])
        embeddings.append(language_embedding)
        padding.append(language_mask.bool())
        is_language.extend([True] * language_embedding.shape[1])

        prefix = torch.cat([embedding.to(working_dtype) for embedding in embeddings], dim=1)
        valid = torch.cat(padding, dim=1)
        language_positions = torch.tensor(
            is_language, dtype=torch.bool, device=prefix.device
        )
        readable = torch.zeros_like(language_positions)
        if self.config.skill_predictor_attend_image:
            readable |= ~language_positions
        if self.config.skill_predictor_attend_language:
            readable |= language_positions
        if not bool(readable.any()):
            raise ValueError("Skill predictor must attend image and/or language tokens.")
        key_ignore = (~valid) | ~readable[None]
        return prefix, valid, key_ignore

    def _encode_prefix(
        self,
        prefix: Tensor,
        valid: Tensor,
        *,
        all_layers: bool | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        attention = valid[:, None, :] & valid[:, :, None]
        attention = torch.where(
            attention[:, None], 0.0, OPENPI_ATTENTION_MASK_VALUE
        ).to(prefix.dtype)
        positions = torch.cumsum(valid, dim=1) - 1
        if all_layers is None:
            all_layers = self.config.skill_predictor_all_layers
        output = self.vlm.language_model.forward(
            inputs_embeds=prefix,
            attention_mask=attention,
            position_ids=positions,
            past_key_values=None,
            use_cache=False,
            adarms_cond=None,
            output_hidden_states=all_layers,
        )
        if not all_layers:
            return output.last_hidden_state, None
        normalized = [
            layernorm_forward(self.vlm.language_model.norm, hidden, None)[0]
            for hidden in output.hidden_states[1:-1]
        ]
        normalized.append(output.last_hidden_state)
        return output.last_hidden_state, torch.stack(normalized, dim=1)

    @torch.no_grad()
    def encode_last_hidden(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return the skill-LoRA-adapted VLM's final joint token sequence."""
        self._activate_skill_adapter()
        return self._encode_last_hidden(images, language_tokens, language_mask)

    @torch.no_grad()
    def encode_base_last_hidden(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return pure frozen-base VLM memory with every named adapter disabled.

        Stage 2 uses this path for every likelihood block, while predictor
        ``loss``/``predict`` keep using the independently trained ``skill`` LoRA.
        """
        set_active_adapters(set())
        return self._encode_last_hidden(images, language_tokens, language_mask)

    @torch.no_grad()
    def encode_base_hidden_stack(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return the frozen-base VLM's per-layer memory stack, adapters disabled.

        Shapes: ``(B, num_layers, N, width)`` plus the ``(B, N)`` key-padding
        mask. Every intermediate layer is normalized with the final norm (the
        reader's ``all_layers`` contract) so Stage-2 layer mixing combines
        comparably scaled representations.
        """
        set_active_adapters(set())
        prefix, valid, _ = self._embed_prefix(images, language_tokens, language_mask)
        _, layer_stack = self._encode_prefix(prefix, valid, all_layers=True)
        return layer_stack.detach(), (~valid).detach()

    def encode_named_last_hidden(
        self,
        name: str,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Encode VLM memory with exactly one trainable named adapter active."""
        set_active_adapters({name})
        prefix, valid, _ = self._embed_prefix(
            images, language_tokens, language_mask
        )
        hidden, _ = self._encode_prefix(prefix, valid, all_layers=False)
        return hidden, (~valid).detach()

    def encode_named_hidden_stack(
        self,
        name: str,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Encode every VLM layer with exactly one named adapter active."""
        set_active_adapters({name})
        prefix, valid, _ = self._embed_prefix(
            images, language_tokens, language_mask
        )
        _, layer_stack = self._encode_prefix(prefix, valid, all_layers=True)
        return layer_stack, (~valid).detach()

    def _encode_last_hidden(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Encode joint image/language tokens under the caller-selected adapter route."""
        prefix, valid, _ = self._embed_prefix(images, language_tokens, language_mask)
        hidden, _ = self._encode_prefix(prefix, valid, all_layers=False)
        return hidden.detach(), (~valid).detach()

    def loss(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        skill_code: Tensor,
        *,
        previous_skill_code: Tensor | None = None,
    ) -> tuple[Tensor, float]:
        memory, key_ignore = self.reader_memory(images, language_tokens, language_mask)
        reader_hidden = self.skill_reader_hidden(memory, key_ignore, previous_skill_code=previous_skill_code)
        loss = self.head.loss(reader_hidden, skill_code)
        with torch.no_grad():
            accuracy = (self.head.decode(reader_hidden) == skill_code).float().mean().item()
        return loss, accuracy

    def loss_with_focus_uv(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        skill_code: Tensor,
        focus_uv: Tensor,
        focus_valid: Tensor,
        *,
        previous_skill_code: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Joint skill/UV objective using GT skill to condition the UV branch."""
        if self.focus_uv_reader is None:
            raise RuntimeError("Focus-UV prediction is not enabled.")
        # One draw drives BOTH image pixels and the absolute UV target. Never
        # re-sample a crop in either the spatial or skill branch.
        crop = self.top_crop(images[0]) if self.uses_top_crop else None
        memory_kwargs = {"top_crop": crop} if crop is not None else {}
        memory, key_ignore = self.reader_memory(images, language_tokens, language_mask, **memory_kwargs)
        skill_hidden = self.skill_reader_hidden(memory, key_ignore, previous_skill_code=previous_skill_code)
        skill_loss = self.head.loss(skill_hidden, skill_code)
        with torch.no_grad():
            accuracy = (
                self.head.decode(skill_hidden) == skill_code
            ).float().mean().item()

        predicted_uv = self.predict_focus_uv_from_memory(
            memory, key_ignore, skill_code
        )
        bimanual = bool(getattr(self.config, "bimanual_spatial_auxiliary", False))
        if bimanual:
            predicted_uv = predicted_uv.reshape(-1, 2, 2)
        target_uv = focus_uv.to(device=predicted_uv.device).reshape_as(predicted_uv)
        source_valid = focus_valid.to(device=predicted_uv.device).reshape(predicted_uv.shape[:-1]).bool()
        if target_uv.shape[0] != predicted_uv.shape[0] or source_valid.shape[0] != predicted_uv.shape[0]:
            raise ValueError(
                "Focus-UV batch shape mismatch: "
                f"predicted={tuple(predicted_uv.shape)}, target={tuple(target_uv.shape)}, "
                f"valid={tuple(source_valid.shape)}."
            )
        # ``source_valid`` historically meant that the raw projection was
        # already inside the original frame.  A finite clipped coordinate is
        # still a useful nearest-border target and must receive UV loss.
        finite = torch.isfinite(target_uv).all(-1)
        target_uv = torch.where(
            finite[..., None], target_uv.float(), torch.zeros_like(target_uv).float()
        ).clamp(-1.0, 1.0)
        valid = finite & source_valid if bimanual else finite
        crop_clipped = torch.zeros_like(valid)
        if crop is not None:
            if bimanual:
                transformed = [crop.to_model_uv_with_clipping(target_uv[:, arm]) for arm in range(2)]
                target_uv, crop_valid, crop_clipped = (
                    torch.stack([result[i] for result in transformed], dim=1) for i in range(3)
                )
            else:
                target_uv, crop_valid, crop_clipped = crop.to_model_uv_with_clipping(target_uv)
            valid = valid & crop_valid
        else:
            target_uv = target_uv.to(dtype=predicted_uv.dtype)
        if bool(valid.any()):
            predicted_for_loss = predicted_uv.float() if crop is not None else predicted_uv
            uv_loss = F.smooth_l1_loss(predicted_for_loss[valid], target_uv[valid])
            uv_mae = (predicted_uv[valid] - target_uv[valid]).abs().mean()
        else:
            # Keep a differentiable zero so a batch containing only invalid
            # projections does not contaminate the skill objective.
            uv_loss = predicted_uv.sum() * 0.0
            uv_mae = predicted_uv.detach().new_zeros(())
        total = skill_loss + self.config.skill_predictor_focus_uv_loss_weight * uv_loss
        return total, {
            "skill_loss": float(skill_loss.detach()),
            "skill_accuracy": float(accuracy),
            "focus_uv_loss": float(uv_loss.detach()),
            "focus_uv_mae": float(uv_mae.detach()),
            "focus_uv_valid_fraction": float(valid.float().mean().detach()),
            "focus_uv_original_valid_fraction": float(source_valid.float().mean().detach()),
            "focus_uv_clipped_supervision_fraction": float((finite & ~source_valid).float().mean().detach()),
            "focus_uv_crop_clipped_fraction": float((finite & crop_clipped).float().mean().detach()),
            "focus_uv_crop_masked_fraction": float((finite & ~valid).float().mean().detach()),
            "total_loss": float(total.detach()),
        }

    def loss_with_end_state(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        skill_code: Tensor,
        end_state: Tensor,
        end_state_valid: Tensor,
        *,
        predicted_skill_probability: float = 0.0,
        previous_skill_code: Tensor | None = None,
        start_xyz: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Joint objective; the Predictor supervises raw endpoint minus actual jittered start XYZ."""
        if self.end_state_reader is None:
            raise RuntimeError("End-state prediction is not enabled.")
        if not 0.0 <= predicted_skill_probability <= 1.0:
            raise ValueError("predicted_skill_probability must be in [0, 1].")
        skill_conditioned = self.spatial_skill_conditioned
        if not skill_conditioned:
            predicted_skill_probability = 0.0
        memory, key_ignore = self.reader_memory(images, language_tokens, language_mask)
        skill_hidden = self.skill_reader_hidden(memory, key_ignore, previous_skill_code=previous_skill_code)
        skill_loss = self.head.loss(skill_hidden, skill_code)
        with torch.no_grad():
            decoded_skill = self.head.decode(skill_hidden).reshape(-1)
            accuracy = (decoded_skill == skill_code).float().mean().item()
            if predicted_skill_probability <= 0.0:
                use_predicted = torch.zeros_like(skill_code, dtype=torch.bool)
            elif predicted_skill_probability >= 1.0:
                use_predicted = torch.ones_like(skill_code, dtype=torch.bool)
            else:
                use_predicted = torch.rand(
                    skill_code.shape,
                    device=skill_code.device,
                ) < predicted_skill_probability
            conditioning_skill = torch.where(
                use_predicted,
                decoded_skill.to(device=skill_code.device, dtype=skill_code.dtype),
                skill_code,
            )

        predicted = self.predict_end_state_from_memory(
            memory, key_ignore, conditioning_skill if skill_conditioned else None
        ).float()
        target = end_state.to(device=predicted.device, dtype=torch.float32)
        if self.config.skill_predictor_end_state_mode == "xyz":
            target = target[..., :3]
        if self.relative_xyz:
            if start_xyz is None:
                raise ValueError("Mode3 training requires raw jittered skill-start XYZ.")
            origin = start_xyz.to(device=predicted.device, dtype=torch.float32)[..., :3]
            if origin.shape != target.shape:
                raise ValueError("Mode3 target and skill-start XYZ shapes must agree.")
            target = target - origin
        valid = end_state_valid.to(device=predicted.device).reshape(-1).bool()
        if target.shape != predicted.shape or valid.shape != (predicted.shape[0],):
            raise ValueError(
                "End-state predictor batch shape mismatch: "
                f"predicted={tuple(predicted.shape)}, target={tuple(target.shape)}, "
                f"valid={tuple(valid.shape)}."
            )
        if bool(valid.any()):
            spatial_loss = F.smooth_l1_loss(predicted[valid], target[valid])
            with torch.no_grad():
                selected_prediction = predicted[valid].detach()
                selected_target = target[valid]
                spatial_mae = (selected_prediction - selected_target).abs().mean()
                xyz_loss = F.smooth_l1_loss(
                    selected_prediction[:, :3], selected_target[:, :3]
                )
                xyz_mae = (selected_prediction[:, :3] - selected_target[:, :3]).abs().mean()
                if predicted.shape[-1] > 3:
                    rest_loss = F.smooth_l1_loss(
                        selected_prediction[:, 3:], selected_target[:, 3:]
                    )
                    rest_mae = (selected_prediction[:, 3:] - selected_target[:, 3:]).abs().mean()
        else:
            spatial_loss = predicted.sum() * 0.0
            spatial_mae = predicted.detach().new_zeros(())
            xyz_loss = spatial_mae
            xyz_mae = spatial_mae
            if predicted.shape[-1] > 3:
                rest_loss = spatial_mae
                rest_mae = spatial_mae
        total = skill_loss + self.config.skill_predictor_end_state_loss_weight * spatial_loss
        metrics = {
            "skill_loss": float(skill_loss.detach()),
            "skill_accuracy": float(accuracy),
            "end_state_loss": float(spatial_loss.detach()),
            "end_state_mae": float(spatial_mae.detach()),
            "end_xyz_loss": float(xyz_loss.detach()),
            "end_xyz_mae": float(xyz_mae.detach()),
            "end_state_valid_fraction": float(valid.float().mean().detach()),
            "end_state_predicted_skill_probability": float(
                predicted_skill_probability
            ),
            "end_state_predicted_skill_fraction": float(
                use_predicted.float().mean().detach()
            ),
            "end_state_condition_skill_accuracy": float(
                (conditioning_skill == skill_code).float().mean().detach()
            ) if skill_conditioned else 0.0,
            "end_state_skill_conditioned": float(skill_conditioned),
            "total_loss": float(total.detach()),
        }
        if predicted.shape[-1] > 3:
            metrics["end_rest_loss"] = float(rest_loss.detach())
            metrics["end_rest_mae"] = float(rest_mae.detach())
        return total, metrics

    def reader_memory(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        *,
        top_crop: PredictorTopCrop | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute the shared VLM memory once for all predictor heads."""
        self._activate_skill_adapter()
        context = nullcontext() if self._vlm_attached_to_loss else torch.no_grad()
        with context:
            embed_kwargs = {"top_crop": top_crop} if top_crop is not None else {}
            prefix, valid, key_ignore = self._embed_prefix(
                images, language_tokens, language_mask, **embed_kwargs
            )
            hidden, layer_stack = self._encode_prefix(prefix, valid)
        if not self._vlm_attached_to_loss:
            hidden = hidden.detach()
            layer_stack = None if layer_stack is None else layer_stack.detach()

        if layer_stack is not None:
            batch, layers, tokens, width = layer_stack.shape
            return (
                layer_stack.reshape(batch, layers * tokens, width),
                key_ignore.repeat(1, layers),
            )
        return hidden, key_ignore

    def reader_hidden(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        start_state: Tensor | None = None,
        *,
        previous_skill_code: Tensor | None = None,
    ) -> Tensor:
        """Return the trainable reader output over frozen (or LoRA) VLM memory."""
        memory, key_ignore = self.reader_memory(images, language_tokens, language_mask)
        return self.skill_reader_hidden(memory, key_ignore, start_state, previous_skill_code)

    def _skill_code_coordinates(self, skill_code: Tensor, dtype: torch.dtype) -> Tensor:
        index = skill_code.reshape(-1, 1).long()
        level_ids = (
            torch.div(index, self._focus_fsq_strides[None], rounding_mode="floor")
            % self._focus_fsq_levels[None]
        )
        return (
            (level_ids.float() - self._focus_fsq_half[None])
            / self._focus_fsq_half[None]
        ).to(dtype=dtype)

    def predict_focus_uv_from_memory(
        self,
        memory: Tensor,
        key_ignore: Tensor,
        skill_code: Tensor,
    ) -> Tensor:
        """Raw normalized UV: the Predictor uses cropped model-image coordinates.

        Public predict_focus_uv restores original-frame UV for a UV-based VSA.
        Legacy modes already predict original-frame coordinates directly.
        """
        if (
            self.focus_uv_reader is None
            or self.focus_uv_skill_projection is None
            or self.focus_uv_head is None
        ):
            raise RuntimeError("Focus-UV prediction is not enabled.")
        coordinates = self._skill_code_coordinates(skill_code, memory.dtype)
        skill_condition = self.focus_uv_skill_projection(coordinates)
        uv_hidden = self.focus_uv_reader(
            memory, key_ignore, probe_condition=skill_condition
        )
        return self.focus_uv_head(uv_hidden)

    def predict_focus_uv(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        skill_code: Tensor | None = None,
        *,
        previous_skill_code: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Infer with a center crop and return ORIGINAL-frame UV for the UV VSA."""
        crop = self.top_crop(images[0], training=False) if self.uses_top_crop else None
        memory_kwargs = {"top_crop": crop} if crop is not None else {}
        memory, key_ignore = self.reader_memory(images, language_tokens, language_mask, **memory_kwargs)
        skill_hidden = self.skill_reader_hidden(memory, key_ignore, previous_skill_code=previous_skill_code)
        if skill_code is None:
            skill_code = self.head.decode(skill_hidden)
        skill_code = skill_code.reshape(-1).long()
        uv = self.predict_focus_uv_from_memory(memory, key_ignore, skill_code)
        if crop is not None:
            uv = self.focus_uv_in_original_frame(uv, images[0], top_crop=crop)
        return skill_code, uv

    def predict_end_state_from_memory(
        self,
        memory: Tensor,
        key_ignore: Tensor,
        skill_code: Tensor | None,
        start_state: Tensor | None = None,
    ) -> Tensor:
        """Predict the head target: a displacement relative to the input XYZ."""
        if (
            self.end_state_reader is None
            or self.end_state_head is None
        ):
            raise RuntimeError("End-state prediction is not enabled.")
        skill_condition = None
        if self.end_state_skill_projection is not None:
            if skill_code is None:
                raise ValueError("Predictor mode1 spatial reader requires a skill code.")
            if skill_code.is_floating_point():
                expected = len(self.config.skill_fsq_levels)
                if skill_code.ndim != 2 or skill_code.shape[1] != expected:
                    raise ValueError(
                        "Continuous Predictor skill condition must have shape [B,D], "
                        f"got {tuple(skill_code.shape)} for D={expected}."
                    )
                coordinates = skill_code.to(dtype=memory.dtype)
            else:
                coordinates = self._skill_code_coordinates(skill_code, memory.dtype)
            skill_condition = self.end_state_skill_projection(coordinates)
        proprio = self.start_proprio_condition(
            start_state, branch="end_state", dtype=memory.dtype
        )
        if proprio is not None:
            skill_condition = proprio if skill_condition is None else skill_condition + proprio
        hidden = self.end_state_reader(
            memory, key_ignore, probe_condition=skill_condition
        )
        return self.end_state_head(hidden)

    def predict_end_state(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        skill_code: Tensor | None = None,
        start_state: Tensor | None = None,
        *,
        previous_skill_code: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Predict both raw outputs; both modes feed selected skill into XYZ.

        XYZ callers must restore the measured start origin with absolute_end_state.
        """
        memory, key_ignore = self.reader_memory(images, language_tokens, language_mask)
        skill_hidden = self.skill_reader_hidden(memory, key_ignore, start_state, previous_skill_code)
        if skill_code is None:
            skill_code = self.head.decode(skill_hidden)
        skill_code = skill_code.reshape(-1).long()
        return skill_code, self.predict_end_state_from_memory(
            memory, key_ignore, skill_code, start_state
        )

    def predict_continuous(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        start_state: Tensor | None = None,
        *,
        previous_skill_code: Tensor | None = None,
    ) -> Tensor:
        """Predict differentiable normalized FSQ coordinates in ``[-1, 1]``."""
        return self.head.predict_continuous(
            self.reader_hidden(
                images, language_tokens, language_mask, start_state,
                previous_skill_code=previous_skill_code,
            )
        )

    def predict_continuous_from_hidden_stack(
        self,
        layer_stack: Tensor,
        key_ignore: Tensor,
        *,
        language_token_count: int,
        previous_skill_code: Tensor | None = None,
    ) -> Tensor:
        """Read continuous skills from one already-computed base-VLM stack.

        Stage 2 uses this to share the expensive frozen VLM forward between
        its self-routed skill predictor and the noise reader.
        """
        if layer_stack.ndim != 4:
            raise ValueError(
                "VLM hidden stack must have shape [B,L,N,D], got "
                f"{tuple(layer_stack.shape)}."
            )
        if key_ignore.shape != layer_stack.shape[:1] + layer_stack.shape[2:3]:
            raise ValueError(
                "VLM key mask must have shape [B,N], got "
                f"{tuple(key_ignore.shape)} for stack {tuple(layer_stack.shape)}."
            )
        language_token_count = int(language_token_count)
        if not 0 <= language_token_count <= layer_stack.shape[2]:
            raise ValueError(
                "language_token_count must fit the VLM token sequence, got "
                f"{language_token_count} for {layer_stack.shape[2]} tokens."
            )
        key_ignore = key_ignore.clone()
        image_token_count = layer_stack.shape[2] - language_token_count
        if not self.config.skill_predictor_attend_image:
            key_ignore[:, :image_token_count] = True
        if not self.config.skill_predictor_attend_language:
            key_ignore[:, image_token_count:] = True
        if self.config.skill_predictor_all_layers:
            batch, layers, tokens, width = layer_stack.shape
            hidden = layer_stack.reshape(batch, layers * tokens, width)
            mask = key_ignore.repeat(1, layers)
        else:
            hidden = layer_stack[:, -1]
            mask = key_ignore
        reader_hidden = self.skill_reader_hidden(hidden, mask, previous_skill_code=previous_skill_code)
        return self.head.predict_continuous(reader_hidden)

    @torch.no_grad()
    def predict(
        self,
        images: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        start_state: Tensor | None = None,
        *,
        previous_skill_code: Tensor | None = None,
    ) -> Tensor:
        """Predict one FSQ skill code from a runtime skill-start observation."""
        coordinates = self.predict_continuous(
            images, language_tokens, language_mask, start_state,
            previous_skill_code=previous_skill_code,
        )
        code, _, _ = self.head.quantize_coordinates(coordinates)
        return code
