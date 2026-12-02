#!/usr/bin/env python

from __future__ import annotations

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

if TYPE_CHECKING:
    from lerobot.optim.optimizers import AdamWConfig
    from lerobot.optim.schedulers import LRSchedulerConfig

DEFAULT_IMAGE_SIZE = 224


@PreTrainedConfig.register_subclass("pi05")
@dataclass
class PI05Config(PreTrainedConfig):
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "float32"  # Options: "bfloat16", "float32"

    n_obs_steps: int = 1
    # chunk_size: int = 50  # Number of action steps to predict, in openpi called "action_horizon"
    # n_action_steps: int = 50  # Number of action steps to execute
    chunk_size: int = 10 
    n_action_steps: int = 10 
    
    # Shorter state and action vectors will be padded to these dimensions
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching parameters: see openpi `PI0Pytorch`
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None

    image_resolution: tuple[int, int] = (
        DEFAULT_IMAGE_SIZE,
        DEFAULT_IMAGE_SIZE,
    )  # see openpi `preprocessing_pytorch.py`

    # Add empty images. Used to add empty cameras when no image features are present.
    empty_cameras: int = 0

    tokenizer_max_length: int = 200  # see openpi `__post_init__`
    language_prompt: str | None = None  # None keeps each episode's recorded task.
    # Prefer a project-local PaliGemma tokenizer so gated Hub access is never
    # required on compute nodes. None retains the upstream Hub fallback.
    tokenizer_path: str | None = None

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for state
            "ACTION": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for action
        }
    )

    # Training settings
    gradient_checkpointing: bool = False  # Enable gradient checkpointing for memory optimization
    gradient_checkpointing_expert: bool | None = None
    gradient_checkpointing_llm: bool | None = None
    gradient_checkpointing_vision: bool | None = None
    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode
    device: str | None = None  # Device to use for the model (None = auto-detect)

    # Finetuning settings. Expert and VLM freezing are independent.
    #   freeze_vision_encoder × freeze_language_model → full_unfreeze / freeze-vision / freeze_LANG / ~freeze_VLM.
    freeze_vision_encoder: bool = False  # Freeze only the SigLIP vision tower (projector stays trainable)
    freeze_language_model: bool = False  # Freeze only the Gemma LLM backbone; vision tower + projector + expert train
    freeze_action_expert: bool = False  # Freeze Expert incl. final norm, action I/O and time MLPs
    train_expert_only: bool = False  # (legacy) freeze the ENTIRE VLM incl. projector; superseded by the two probes
    probe_freeze: bool = True  # Log a per-component trainable/frozen param breakdown at model init (verification)

    # Episode-relative proprio: subtract each episode's first EEF xyz from observation.state[:3]
    # before normalization, so the absolute start pose cannot identify the task/scene. Training
    # grounds the raw dataset at load time (datasets/proprio_grounding.py, global exact grounded
    # stats); lerobot-eval reads this saved field and grounds rollouts the same way.
    proprio_grounding: str = "none"  # none | episode_start_xyz

    # Optimizer settings: see openpi `AdamW`
    optimizer_lr: float = 2.5e-5  # see openpi `CosineDecaySchedule: peak_lr`
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    # Scheduler settings. warmup_constant matches SkillVLA Stage 1/2: linearly
    # warm up, then hold optimizer_lr flat for the rest of training.
    scheduler_mode: str = "cosine_decay"
    # Note: These will auto-scale if --steps < scheduler_decay_steps
    # For example, --steps=3000 will scale warmup to 100 and decay to 3000
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    tokenizer_max_length: int = 200  # see openpi `__post_init__`

    _REMOVED_LORA_FIELDS = (
        "lora_enable", "lora_rank", "lora_alpha", "lora_dropout",
        "lora_llm", "lora_vision", "lora_targets",
    )

    @classmethod
    def _migrate_legacy_config(cls, config: dict) -> dict:
        """Load removed-LoRA and compatible external checkpoint metadata without changing weights."""
        migrated = super()._migrate_legacy_config(config)
        if migrated.get("lora_enable", False):
            raise ValueError(
                "This pi05 checkpoint was trained with the removed LoRA probe; its "
                "adapter-wrapped weights cannot be loaded by the current policy."
            )
        for name in cls._REMOVED_LORA_FIELDS:
            migrated.pop(name, None)
        # Official converted DROID weights include a disabled relative-action
        # option from a newer LeRobot config. This implementation already uses
        # absolute gripper + joint velocity commands; never silently enable an
        # unsupported subtraction of joint positions from those commands.
        if migrated.get('use_relative_actions') not in (None, False):
            raise ValueError('Enabled external pi05 use_relative_actions is unsupported.')
        for name in ('use_relative_actions', 'relative_exclude_joints', 'action_feature_names'):
            migrated.pop(name, None)
        # Preserve supported component overrides (including LLM-only training).
        # Only discard disabled external fields if this implementation lacks them.
        for name in ("gradient_checkpointing_expert", "gradient_checkpointing_llm", "gradient_checkpointing_vision"):
            if name in cls.__dataclass_fields__:
                continue
            if name not in migrated:
                continue
            if migrated[name] is not False and migrated[name] is not None:
                raise ValueError(f"Enabled per-component {name} is unsupported by this pi05 implementation.")
            migrated.pop(name)
        return migrated

    def __post_init__(self):
        super().__post_init__()
        if self.language_prompt is not None and (
            not isinstance(self.language_prompt, str) or not self.language_prompt.strip()
        ):
            raise ValueError('language_prompt must be a nonempty string or null.')
        if not isinstance(self.freeze_action_expert, bool):
            raise ValueError("freeze_action_expert must be a boolean.")
        if self.freeze_action_expert and self.train_expert_only:
            raise ValueError("freeze_action_expert conflicts with train_expert_only: no component would train.")
        for name in ("gradient_checkpointing", "gradient_checkpointing_expert",
                     "gradient_checkpointing_llm", "gradient_checkpointing_vision"):
            value = getattr(self, name)
            if not isinstance(value, bool) and not (name != "gradient_checkpointing" and value is None):
                raise ValueError(f"{name} must be a boolean (component overrides may be null).")
        self.proprio_grounding = str(self.proprio_grounding or "none").strip().lower().replace("-", "_")
        if self.proprio_grounding not in {"none", "episode_start_xyz"}:
            raise ValueError(
                f"proprio_grounding must be none|episode_start_xyz, got {self.proprio_grounding!r}."
            )

        # Validate configuration
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )

        if self.paligemma_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid paligemma_variant: {self.paligemma_variant}")

        if self.action_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid action_expert_variant: {self.action_expert_variant}")

        if self.dtype not in ["bfloat16", "float32"]:
            raise ValueError(f"Invalid dtype: {self.dtype}")

        if self.scheduler_mode not in {"cosine_decay", "warmup_constant"}:
            raise ValueError(
                "scheduler_mode must be 'cosine_decay' or 'warmup_constant', got "
                f"{self.scheduler_mode!r}."
            )
        if self.scheduler_warmup_steps < 0:
            raise ValueError("scheduler_warmup_steps must be non-negative.")
        if self.scheduler_decay_steps <= 0:
            raise ValueError("scheduler_decay_steps must be positive.")

    @property
    def checkpointing_components(self) -> dict[str, bool]:
        return {
            name: self.gradient_checkpointing if getattr(self, f"gradient_checkpointing_{name}") is None
            else getattr(self, f"gradient_checkpointing_{name}")
            for name in ("expert", "llm", "vision")
        }

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        for i in range(self.empty_cameras):
            key = OBS_IMAGES + f".empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),  # Use configured image resolution
            )
            self.input_features[key] = empty_camera

        if OBS_STATE not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),  # Padded to max_state_dim
            )
            self.input_features[OBS_STATE] = state_feature

        if ACTION not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),  # Padded to max_action_dim
            )
            self.output_features[ACTION] = action_feature

    def get_optimizer_preset(self) -> AdamWConfig:
        from lerobot.optim.optimizers import AdamWConfig

        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> LRSchedulerConfig:
        from lerobot.optim.schedulers import (
            CosineDecayWithWarmupSchedulerConfig,
            WarmupConstantSchedulerConfig,
        )

        if self.scheduler_mode == "warmup_constant":
            return WarmupConstantSchedulerConfig(
                num_warmup_steps=self.scheduler_warmup_steps
            )
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
