#!/usr/bin/env python
"""Multi-checkpoint closed-loop LIBERO evaluation for Stage 1 and Stage 2."""

import copy
import gc
import json
import logging
import math
import os
import sys
from collections import deque
from contextlib import nullcontext
from itertools import cycle, islice
from pathlib import Path

import numpy as np
import torch

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.uv_fullskill import VANILA_REVISIONS, VANILA_LEGACY_REVISIONS
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.eval_gpu_memory import apply_limit as apply_eval_gpu_memory_limit
from lerobot.utils.model_load_lock import serialized_model_load
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.skill_expert.configuration_skill_expert import (
    RESIDUAL_PATCH_ARCH_LABELS,
    RESIDUAL_PATCH_REVISION,
    DIRECT_PATCH_ARCH_LABELS,
    DIRECT_PATCH_REVISION,
    FULLSKILL_1_REVISION,
    FULLSKILL_2_REVISION,
    FULLSKILL_VIS_ARCH_LABELS,
    FULLSKILL_VIS_REVISIONS,
    FULLSKILL_VIS_LEGACY_REVISIONS,
    FULLSKILL_VIS_SPLIT_REVISIONS,
    START_VISION_ARCH_LABELS,
    BSPLINE_REVISIONS,
    BSPLINE_LEGACY_REVISIONS,
    COND_GEMMA_ARCHITECTURE,
    COND_GEMMA_ARCHITECTURE_REVISION,
    FIXED_VISUAL_BOTTLENECK_ARCHITECTURE,
    FIXED_VISUAL_BOTTLENECK_REVISION,
    LAYERWISE_COND_BOTTLENECK_ARCHITECTURE,
    LAYERWISE_COND_BOTTLENECK_CORE_EXIT_REVISION,
    LAYERWISE_COND_BOTTLENECK_LATENT_UV_REVISION,
    LAYERWISE_COND_BOTTLENECK_LATENT_XYZ_REVISION,
    LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_REVISION,
    LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_COND_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_EXPERT_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_NORM_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_REVISION,
    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_SKILL_DELTA_REVISION,
    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_REVISION,
    LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_COND_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_COND_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_GOAL_FREE_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_1_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_1_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_2_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_2_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_3_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_3_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_4_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_5_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_5_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_6_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_7_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_DEDICATED_REVISION,
    LAYERWISE_COND_BOTTLENECK_UV_REVISION,
    LAYERWISE_COND_BOTTLENECK_REVISION,
    LATE_VISUAL_BOTTLENECK_REVISION,
    WRIST_ONLY_ARCH_PREFIXES,
    SkillExpertConfig,
    normalize_conditioning_route,
)
from lerobot.policies.skill_expert.modeling_utils import build_fsq_terminator
from lerobot.policies.skillVLA.dataset_skillVLA import (
    SKILL_END_STATE,
    SKILL_START_STATE,
    SKILL_END_XYZ,
    SKILL_EXPERT_XYZ_OVERRIDE,
    SKILL_FOCUS_UV,
    SKILL_FOCUS_VALID,
)
from lerobot.policies.skillVLA.foveated_augmentation import (
    FoveatedVisionAugmentationConfig,
    augment_camera_pair,
)
from lerobot.scripts.lerobot_skillvla_eval import (
    _libero_task_descriptions,
    close_envs,
    eval_policy_all,
)
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
    SKILL_FLOW_MODE_LATENT_OVERRIDE,
    SKILL_FLOW_NOISE_OVERRIDE,
    STAGE2_MODE_LATENT_OVERRIDE,
    STAGE2_VLM_CACHE_ID,
)
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.random_utils import set_seed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from eval_oracle import (  # noqa: E402
    load_episode_exact_data,
    load_sequences_by_language,
    map_sequences_to_tasks,
)
from goal_noise import GoalNoisePerturber  # noqa: E402
from cond_goal_ablation import install_cond_goal_ablation  # noqa: E402

RAW_STATE = "skill_decoder_state"
RAW_IMAGE = "skill_decoder_image"
RAW_WRIST = "skill_decoder_wrist"
CURRENT_IMAGE = "observation.images.image"
CURRENT_WRIST = "observation.images.wrist_image"
# Bump this string whenever the Stage-2 VLM snapshot semantics change so
# completed eval artifacts are never silently reused under a different input
# contract.
STAGE2_VLM_START_CONTRACT = (
    "skill_boundary_image_state_external_predictor_base_v2"
)
log = logging.getLogger(__name__)

_INLINE_CUDA_GUARD_EXIT_CODE = 86


def _architecture_uses_vsa_top_view(architecture_label: str) -> bool:
    """Whether the action policy consumes the top-camera input."""
    return not str(architecture_label).startswith(WRIST_ONLY_ARCH_PREFIXES)


def _image_batch_to_video_rgb(images: torch.Tensor) -> np.ndarray:
    """Convert the policy's BCHW top-camera tensor to uint8 BHWC frames."""
    tensor = torch.as_tensor(images).detach().cpu()
    if tensor.ndim != 4:
        raise ValueError(
            "VSA top-input capture expects a BCHW/BHWC tensor, got "
            f"{tuple(tensor.shape)}."
        )
    if tensor.shape[1] in {1, 3}:
        tensor = tensor.permute(0, 2, 3, 1)
    elif tensor.shape[-1] not in {1, 3}:
        raise ValueError(
            "VSA top-input capture expects one or three image channels, got "
            f"{tuple(tensor.shape)}."
        )
    if tensor.shape[-1] == 1:
        tensor = tensor.expand(*tensor.shape[:-1], 3)
    if tensor.dtype == torch.uint8:
        return tensor.contiguous().numpy().copy()
    tensor = torch.nan_to_num(tensor.float(), nan=0.0, posinf=1.0, neginf=0.0)
    return (
        tensor.clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .contiguous()
        .numpy()
    )


class _OracleSkillVideoReader:
    """Decode exact-demo frames needed by the full-skill latent oracle."""

    def __init__(self, dataset_dir: str | Path):
        from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
        from lerobot.datasets.dataset_reader import DatasetReader

        self.dataset_dir = Path(dataset_dir)
        info_path = self.dataset_dir / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        repo_id = str(info.get("repo_id") or "").strip()
        if not repo_id:
            raise ValueError(f"Oracle video dataset has no repo_id: {info_path}")
        video_keys = [CURRENT_IMAGE, CURRENT_WRIST]
        features = info.get("features") or {}
        missing = [key for key in video_keys if key not in features]
        if missing:
            raise ValueError(
                f"Full-skill oracle needs top and wrist videos; missing={missing} "
                f"in {info_path}."
            )
        metadata = LeRobotDatasetMetadata(repo_id, root=self.dataset_dir)
        self._reader = DatasetReader(
            metadata,
            root=self.dataset_dir,
            episodes=None,
            tolerance_s=1e-4,
            video_backend="pyav",
            delta_timestamps=None,
            image_transforms=None,
            video_keys_to_load=video_keys,
        )

    def read(
        self, episode_index: int, timestamps: np.ndarray
    ) -> dict[str, torch.Tensor]:
        values = [float(value) for value in np.asarray(timestamps).reshape(-1)]
        if not values:
            raise ValueError("Full-skill oracle received no video timestamps.")
        decoded = self._reader._query_videos(  # noqa: SLF001
            {CURRENT_IMAGE: values, CURRENT_WRIST: values},
            int(episode_index),
        )
        for key, tensor in decoded.items():
            if tensor.ndim == 3:
                decoded[key] = tensor.unsqueeze(0)
        return decoded


def _run_inline_cuda_guard() -> None:
    """Validate CUDA in the real evaluator process to avoid a second torch import."""
    if os.environ.get("LEROBOT_INLINE_CUDA_GUARD", "0") != "1":
        return
    if torch.cuda.is_available():
        return

    marker = os.environ.get("LEROBOT_CUDA_GUARD_FAILURE_MARKER", "")
    if marker:
        try:
            Path(marker).write_text(
                "torch.cuda.is_available()=false\n", encoding="utf-8"
            )
        except OSError as error:
            print(
                f"GPU GUARD: could not write failure marker {marker}: {error}",
                flush=True,
            )
    print(
        "GPU GUARD: torch.cuda.is_available() is false; refusing CPU fallback.",
        flush=True,
    )
    raise SystemExit(_INLINE_CUDA_GUARD_EXIT_CODE)


def _mark_startup_ready() -> None:
    """Tell the Slurm parent that imports and CUDA initialization completed."""
    marker = os.environ.get("LEROBOT_STARTUP_READY_MARKER", "")
    if marker:
        Path(marker).touch()


def _normalize_skill_source(value: str) -> str:
    aliases = {
        "gt": "gt",
        "oracle": "oracle",
        "own": "own",
        "pred": "own",
        "predicted": "own",
        "predictor": "own",
        "external": "external",
    }
    normalized = aliases.get(str(value).strip().lower())
    if normalized is None:
        raise ValueError(
            f"skill_source must be external|own|gt|oracle, got {value!r}."
        )
    return normalized


def _normalize_focus_source(value: str) -> str:
    normalized = str(value or "gt").strip().lower().replace("-", "_")
    aliases = {
        "gt": "gt",
        "oracle": "gt",
        "predictor": "predictor",
        "predicted": "predictor",
        "external": "predictor",
        "own": "predictor",
    }
    normalized = aliases.get(normalized)
    if normalized is None:
        raise ValueError(
            f"focus_source must be gt|predictor, got {value!r}."
        )
    return normalized


def _normalize_advance_mode(value: str) -> str:
    aliases = {
        "gt": "gt",
        "own": "own",
        "terminator": "own",
        "external": "external",
        "original": "original",
    }
    normalized = aliases.get(str(value).strip().lower())
    if normalized is None:
        raise ValueError(
            f"advance_mode must be external|own|original|gt, got {value!r}."
        )
    return normalized


def _normalize_terminator_variant(value: str) -> str:
    aliases = {
        "normal": "state_image",
        "state_image": "state_image",
        "state+image": "state_image",
        "image": "image_only",
        "image_only": "image_only",
        "image-only": "image_only",
    }
    normalized = aliases.get(str(value).strip().lower())
    if normalized is None:
        raise ValueError(
            f"terminator_variant must be state_image|image_only, got {value!r}."
        )
    return normalized


class VLMCheckpointTerminator:
    """Integrated VSA head with the same normalized current-state prefix."""
    use_wrist = True
    requires_state = True
    requires_goal_uv = True
    requires_goal_xyz = False
    requires_start_proprio = False
    termination_only = True
    proprio_history = False
    history_length = 1
    uses_vsa_prefix = True

    def __init__(self, policy):
        self.policy = policy
        self.requires_start_proprio = bool(getattr(getattr(policy, "config", None), "vlm_termination_start_proprio", False))

    def reset(self):
        pass

    def reset_skill(self, indices, state, *, seed_current=False):
        pass

    @torch.no_grad()
    def terminate(self, codes, state, image, wrist_image, *, normalized_state, goal_uv, **kwargs):
        batch = {
            OBS_STATE: normalized_state,
            "skill_code": codes,
            "skill_focus_uv": goal_uv,
            "skill_focus_valid": torch.isfinite(goal_uv).all(-1),
            "observation.images.image": image,
            "observation.images.wrist_image": wrist_image,
        }
        if self.requires_start_proprio:
            batch["skill_start_state_normalized"] = kwargs["normalized_start_state"]
        probability = self.policy.predict_termination_probability(batch)
        return torch.zeros_like(probability), probability


class CheckpointTerminator:
    """Inference adapter around the terminator currently attached to a policy."""

    use_wrist = True

    def __init__(self, policy, variant: str = "state_image"):
        self.variant = _normalize_terminator_variant(variant)
        self.requires_state = self.variant == "state_image"
        if self.requires_state:
            if policy.model.fsq_term_train is None:
                raise ValueError("The policy checkpoint has no co-trained terminator.")
        elif getattr(policy.model, "fsq_image_term_train", None) is None:
            raise ValueError("The policy has no attached image-only terminator.")
        self.policy = policy
        module = (
            policy.model.fsq_term_train
            if self.requires_state
            else policy.model.fsq_image_term_train
        )
        # Exposed so progress-gated advance modes can reject a terminator whose
        # progress output is a constant zero by construction.
        self.termination_only = bool(getattr(module, "termination_only", False))
        self.context_mode = str(getattr(module, "context_mode", "proprio"))
        self.requires_goal_xyz = bool(getattr(module, "goal_xyz", False))
        self.requires_goal_uv = bool(getattr(module, "goal_uv", False))
        self.requires_start_proprio = bool(
            getattr(module, "start_proprio", False)
        )
        self.proprio_history = bool(getattr(module, "proprio_history", False))
        self.history_length = int(getattr(module, "history_length", 1))
        self.history_mask_padding = bool(getattr(module, "history_mask_padding", False))
        self.history_reset_on_skill = bool(getattr(module, "history_reset_on_skill", False))
        self._state_history: deque[torch.Tensor] = deque(
            maxlen=self.history_length
        )
        self._state_history_valid: deque[torch.Tensor] = deque(maxlen=self.history_length)
        self._history_valid_mask: torch.Tensor | None = None

    def reset(self) -> None:
        self._state_history.clear()
        self._state_history_valid.clear()
        self._history_valid_mask = None

    def reset_skill(self, indices, state: torch.Tensor | None, *, seed_current=False) -> None:
        """Reset accepted transition rows, preserving other envs' histories."""
        if not self.history_reset_on_skill or state is None or not indices:
            return
        if state.ndim != 2:
            raise ValueError("Skill history reset requires current state (B,D).")
        indices = list(indices)
        current = state.detach()
        if self._state_history and self._state_history[-1].shape != current.shape:
            self.reset()
        while len(self._state_history) < self.history_length:
            self._state_history.appendleft(torch.zeros_like(current))
            self._state_history_valid.appendleft(torch.zeros(current.shape[0], device=current.device, dtype=torch.bool))
        for position in range(len(self._state_history)):
            history = self._state_history[position].clone()
            valid = self._state_history_valid[position].clone()
            history[indices] = 0
            valid[indices] = False
            self._state_history[position] = history
            self._state_history_valid[position] = valid
        # Keep a boundary observation only if its history forward already ran.
        # Otherwise the upcoming forward appends it once, avoiding duplicates.
        if seed_current:
            self._state_history[-1][indices] = current[indices]
            self._state_history_valid[-1][indices] = True
        self._history_valid_mask = None

    def _history_context(self, state: torch.Tensor | None) -> torch.Tensor | None:
        if not self.proprio_history or state is None:
            return state
        if state.ndim == 3:
            if self.history_mask_padding:
                raise ValueError("Masked rollout history expects a current (B,D) state.")
            return state
        if state.ndim != 2:
            raise ValueError(
                f"Terminator proprio history expects (B,D), got {tuple(state.shape)}."
            )
        current = state.detach()
        if self._state_history and self._state_history[-1].shape != current.shape:
            self.reset()
        self._state_history.append(current)
        if self.history_mask_padding:
            self._state_history_valid.append(torch.ones(current.shape[0], device=current.device, dtype=torch.bool))
            while len(self._state_history) < self.history_length:
                self._state_history.appendleft(torch.zeros_like(current))
                self._state_history_valid.appendleft(torch.zeros(current.shape[0], device=current.device, dtype=torch.bool))
            self._history_valid_mask = torch.stack(tuple(self._state_history_valid), dim=1)
            return torch.stack(tuple(self._state_history), dim=1)
        # Match DP's episode-start behavior: repeat the first available state
        # until the fixed observation window is full.
        while len(self._state_history) < self.history_length:
            self._state_history.appendleft(current)
        return torch.stack(tuple(self._state_history), dim=1)

    @torch.no_grad()
    def terminate(
        self,
        codes: torch.Tensor,
        state: torch.Tensor | None,
        image: torch.Tensor,
        wrist_image: torch.Tensor,
        previous_action: torch.Tensor | None = None,
        goal_xyz: torch.Tensor | None = None,
        start_state: torch.Tensor | None = None,
        goal_uv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.variant == "image_only":
            progress, logits = self.policy.image_only_terminator_predict(
                codes, image, wrist_image
            )
        elif self.context_mode == "prev_action":
            module = self.policy.model.fsq_term_train
            if previous_action is None:
                context = torch.zeros(
                    codes.shape[0],
                    int(module.state_dim),
                    device=codes.device,
                    dtype=next(module.parameters()).dtype,
                )
            else:
                context = module.normalize_previous_action(previous_action)
            z_q = self.policy.model._code_to_zq(
                codes.to(self.policy.model._fsq_strides.device)
            ).to(device=next(module.parameters()).device, dtype=next(module.parameters()).dtype)
            progress, logits = module(
                z_q,
                context.to(device=z_q.device, dtype=z_q.dtype),
                image.to(device=z_q.device, dtype=z_q.dtype),
                wrist_image.to(device=z_q.device, dtype=z_q.dtype),
                **(
                    {
                        "goal_xyz": goal_xyz.to(
                            device=z_q.device, dtype=z_q.dtype
                        )[..., :3]
                    }
                    if self.requires_goal_xyz and goal_xyz is not None
                    else {}
                ),
            )
        elif self.history_mask_padding:
            module = self.policy.model.fsq_term_train
            module_device = next(module.parameters()).device
            module_dtype = next(module.parameters()).dtype
            history = self._history_context(state)
            if history is None:
                raise ValueError("Masked history terminator requires a current state.")
            z_q = self.policy.model._code_to_zq(codes.to(self.policy.model._fsq_strides.device))
            kwargs = {"history_mask": self._history_valid_mask.to(module_device)}
            if self.requires_goal_xyz:
                kwargs["goal_xyz"] = goal_xyz.to(device=module_device, dtype=module_dtype)[..., :3]
            if self.requires_start_proprio:
                kwargs["start_state"] = start_state.to(device=module_device, dtype=module_dtype)
            progress, logits = module(
                z_q.to(device=module_device, dtype=module_dtype),
                history.to(device=module_device, dtype=module_dtype),
                image.to(device=module_device, dtype=module_dtype),
                wrist_image.to(device=module_device, dtype=module_dtype),
                **kwargs,
            )
        else:
            kwargs = {"goal_xyz": goal_xyz} if self.requires_goal_xyz else {}
            if self.requires_goal_uv:
                kwargs["goal_uv"] = goal_uv
            if self.requires_start_proprio:
                kwargs["start_state"] = start_state
            progress, logits = self.policy.model.terminator_predict(
                codes, self._history_context(state), image, wrist_image, **kwargs
            )
        return progress, torch.sigmoid(logits)


def _attach_original_terminator(policy, fsq_path: str | Path) -> None:
    """Replace any co-trained terminator with the pristine one saved by FSQ."""
    path = Path(fsq_path)
    if not path.is_file():
        raise FileNotFoundError(f"Original FSQ terminator checkpoint not found: {path}")
    terminator = build_fsq_terminator(path)
    device = next(policy.parameters()).device
    terminator.to(device=device, dtype=torch.float32)
    terminator.requires_grad_(False).eval()
    policy.model.fsq_term_train = terminator


# Predictor-driven panels keep the GT sequence only as a per-env placeholder: the
# skill comes from the predictor and the boundary from the terminator. Evaluating a
# suite the skill dataset never covered (e.g. libero_10 against libero_90 skills)
# therefore only needs a stand-in of the right shape, flagged so the HTML report
# does not render it as a real GT timeline.
_SYNTHETIC_SKILL = {"token": 0, "gt_length": 0, "synthetic": True}


def _is_synthetic_sequences(sequences) -> bool:
    return any(
        isinstance(skill, dict) and skill.get("synthetic")
        for sequence in sequences
        for skill in sequence
    )


def _parse_sequences(
    sequences,
) -> tuple[
    list[list[int]],
    list[list[int]],
    list[list[dict | None]],
    list[list[np.ndarray | None]],
    list[list[np.ndarray | None]],
]:
    codes, lengths, oracle_actions, focus_uvs, end_states = [], [], [], [], []
    for sequence in sequences:
        episode_codes, episode_lengths, episode_oracle_actions = [], [], []
        episode_focus_uvs = []
        episode_end_states = []
        for skill in sequence:
            episode_codes.append(
                int(skill["token"] if isinstance(skill, dict) else skill)
            )
            episode_lengths.append(
                int(skill.get("gt_length", 0)) if isinstance(skill, dict) else 0
            )
            if isinstance(skill, dict) and "gt_actions" in skill:
                payload = {
                    "actions": np.asarray(skill["gt_actions"], dtype=np.float32),
                    "valid": np.asarray(skill["gt_action_valid"], dtype=bool),
                }
                for source_key, target_key, dtype in (
                    ("gt_window_states", "states", np.float32),
                    ("gt_window_timestamps", "timestamps", np.float64),
                    ("gt_episode_start_state", "episode_start_state", np.float32),
                ):
                    if source_key in skill:
                        payload[target_key] = np.asarray(
                            skill[source_key], dtype=dtype
                        )
                if "gt_episode_index" in skill:
                    payload["episode_index"] = int(skill["gt_episode_index"])
                episode_oracle_actions.append(payload)
            else:
                episode_oracle_actions.append(None)
            focus_uv = skill.get("focus_uv") if isinstance(skill, dict) else None
            if focus_uv is None:
                episode_focus_uvs.append(None)
            else:
                focus_uv = np.asarray(focus_uv, dtype=np.float32).reshape(-1)
                if focus_uv.shape != (2,) or not np.isfinite(focus_uv).all():
                    raise ValueError(
                        "Each GT skill focus must contain two finite UV values; "
                        f"got {focus_uv}."
                    )
                episode_focus_uvs.append(focus_uv.copy())
            end_state = skill.get("end_state") if isinstance(skill, dict) else None
            if end_state is None:
                episode_end_states.append(None)
            else:
                end_state = np.asarray(end_state, dtype=np.float32).reshape(-1)
                if end_state.size < 6 or not np.isfinite(end_state[:6]).all():
                    raise ValueError("Each GT skill end state needs finite XYZ and axis-angle values.")
                episode_end_states.append(end_state.copy())
        if not episode_codes:
            raise ValueError("Every reference skill sequence must be non-empty.")
        codes.append(episode_codes)
        lengths.append(episode_lengths)
        oracle_actions.append(episode_oracle_actions)
        focus_uvs.append(episode_focus_uvs)
        end_states.append(episode_end_states)
    return codes, lengths, oracle_actions, focus_uvs, end_states


class Stage1OraclePolicy(PreTrainedPolicy):
    """Run a skill-conditioned policy with GT skills or its learned predictor."""

    config_class = SkillExpertConfig
    name = "stage1_oracle"

    def __init__(
        self,
        policy,
        terminator,
        *,
        skill_source: str = "gt",
        focus_source: str = "gt",
        pose_source: str = "gt",
        expert_xyz_source: str = "auto",
        predictor_diagnostics: bool = False,
        advance_mode: str,
        end_mode: str,
        end_threshold: float,
        progress_threshold: float,
        max_skill_length: int,
        n_action_steps: int,
        immediate_replan_on_skill_end: bool = False,
        gt_termination_min_fraction: float = 0.0,
        min_skill_steps: int = 0,
        reject_same_skill_transition: bool = False,
        latent_source: str = "predicted",
        oracle_latent_target: str = "start_chunk",
        oracle_latent_grid_size: int = 3,
        oracle_latent_timesteps: int = 2,
        oracle_skill_timesteps: int = 2,
        oracle_action_q01: list[float] | None = None,
        oracle_action_q99: list[float] | None = None,
        oracle_state_q01: list[float] | None = None,
        oracle_state_q99: list[float] | None = None,
        oracle_dataset_dir: str | Path | None = None,
        goal_noise_std_m: float = 0.0,
        goal_noise_target: str = "none",
        goal_noise_seed: int = 0,
    ):
        super().__init__(policy.config)
        skill_source = _normalize_skill_source(skill_source)
        focus_source = _normalize_focus_source(focus_source)
        pose_source = _normalize_focus_source(pose_source)
        expert_xyz_source = str(expert_xyz_source or "auto").strip().lower()
        supports_start_predicted_expert_xyz = bool(
            getattr(policy.config, "uses_start_predicted_expert_xyz", False)
        )
        if expert_xyz_source == "auto":
            expert_xyz_source = (
                "predicted" if supports_start_predicted_expert_xyz else "native"
            )
        if expert_xyz_source not in {"native", "predicted", "gt"}:
            raise ValueError(
                "expert_xyz_source must be auto|native|predicted|gt."
            )
        if expert_xyz_source in {"predicted", "gt"} and not supports_start_predicted_expert_xyz:
            raise ValueError(
                f"expert_xyz_source={expert_xyz_source} requires a diffaux3/4 "
                "checkpoint with a start-image XYZ head."
            )
        if expert_xyz_source == "gt" and pose_source != "gt":
            raise ValueError("expert_xyz_source=gt requires pose_source=gt.")
        if focus_source == "predictor" and skill_source not in {"own", "external"}:
            raise ValueError(
                "focus_source=predictor requires skill_source=own|external so "
                "skill and UV come from the same runtime predictor call."
            )
        if pose_source == "predictor" and skill_source not in {"own", "external", "gt"}:
            raise ValueError("pose_source=predictor requires skill_source=gt|own|external.")
        if predictor_diagnostics and skill_source not in {"gt", "external"}:
            raise ValueError(
                "predictor_diagnostics currently requires skill_source=gt|external."
            )
        advance_mode = _normalize_advance_mode(advance_mode)
        if advance_mode != "gt" and terminator is None:
            raise ValueError(
                f"advance_mode={advance_mode} requires a terminator."
            )
        allowed_end_modes = {"termination", "progress", "or", "and"}
        # Terminator-free skill/noise evaluation uses the wrapper only to load
        # the action policy. Its outer rollout loop enforces the per-occurrence
        # GT-length cap, so no end signal is queried in this mode.
        if advance_mode == "gt":
            allowed_end_modes.add("max_length")
        if end_mode not in allowed_end_modes:
            raise ValueError(
                "end_mode must be termination|progress|or|and"
                f"{'|max_length' if advance_mode == 'gt' else ''}, "
                f"got {end_mode!r}."
            )
        self.policy = policy
        self.terminator = terminator
        self.skill_source = skill_source
        self.focus_source = focus_source
        self.pose_source = pose_source
        self.expert_xyz_source = expert_xyz_source
        self.predictor_diagnostics = bool(predictor_diagnostics)
        self.advance_mode = advance_mode
        self.end_mode = end_mode
        self.end_threshold = float(end_threshold)
        self.progress_threshold = float(progress_threshold)
        self.max_skill_length = int(max_skill_length)
        self.n_action_steps = int(n_action_steps)
        # A terminator boundary marks the final skill as complete, but LIBERO
        # can expose task success only after one or more additional actions.
        # Keep this last skill active until success or the environment's total
        # episode horizon. The per-skill cap only advances non-final skills.
        self.wait_for_success_after_final_skill = True
        self.immediate_replan_on_skill_end = bool(immediate_replan_on_skill_end)
        self.gt_termination_min_fraction = float(gt_termination_min_fraction)
        if not 0.0 <= self.gt_termination_min_fraction <= 1.0:
            raise ValueError(
                "gt_termination_min_fraction must be between 0 and 1."
            )
        self.min_skill_steps = int(min_skill_steps)
        if self.min_skill_steps < 0:
            raise ValueError("min_skill_steps must be non-negative.")
        self.reject_same_skill_transition = bool(reject_same_skill_transition)
        self.latent_source = str(latent_source).strip().lower()
        if self.latent_source not in {"predicted", "random", "oracle"}:
            raise ValueError("latent_source must be predicted|random|oracle.")
        self.oracle_latent_target = str(oracle_latent_target).strip().lower()
        if self.oracle_latent_target not in {
            "start_chunk",
            "full_skill",
            "per_chunk",
        }:
            raise ValueError(
                "oracle_latent_target must be start_chunk|full_skill|per_chunk."
            )
        if (
            self.oracle_latent_target == "full_skill"
            and getattr(policy, "name", None)
            not in {"skill_expert", "skill_vla_stage2"}
        ):
            raise ValueError(
                "oracle_latent_target=full_skill requires a Stage-1 or Stage-2 "
                "skill policy."
            )
        self.oracle_latent_grid_size = int(oracle_latent_grid_size)
        self.oracle_latent_timesteps = int(oracle_latent_timesteps)
        if self.oracle_latent_grid_size < 2:
            raise ValueError("oracle_latent_grid_size must be at least 2.")
        if self.oracle_latent_timesteps <= 0:
            raise ValueError("oracle_latent_timesteps must be positive.")
        self.oracle_skill_timesteps = int(oracle_skill_timesteps)
        if self.oracle_skill_timesteps <= 0:
            raise ValueError("oracle_skill_timesteps must be positive.")
        if self.skill_source == "oracle":
            if getattr(policy, "name", None) != "skill_vla_stage2":
                raise ValueError(
                    "Oracle skill selection is supported only by a Stage-2 policy."
                )
            if not callable(getattr(policy, "select_hindsight_skill_code", None)):
                raise ValueError(
                    "The Stage-2 policy has no hindsight skill selector."
                )
        if self.latent_source == "oracle" or self.skill_source == "oracle":
            if oracle_action_q01 is None or oracle_action_q99 is None:
                raise ValueError(
                    "Oracle latent/skill evaluation requires action quantiles."
                )
            self._oracle_action_q01 = torch.as_tensor(
                oracle_action_q01, dtype=torch.float32
            )
            self._oracle_action_q99 = torch.as_tensor(
                oracle_action_q99, dtype=torch.float32
            )
            needs_full_skill_main_inputs = self.skill_source == "oracle" or (
                self.latent_source == "oracle"
                and self.oracle_latent_target == "full_skill"
            )
            if needs_full_skill_main_inputs:
                if oracle_state_q01 is None or oracle_state_q99 is None:
                    raise ValueError(
                        "Full-skill main-route oracle evaluation requires state quantiles."
                    )
                if oracle_dataset_dir is None:
                    raise ValueError(
                        "Full-skill main-route oracle evaluation requires its skill dataset."
                    )
                self._oracle_state_q01 = torch.as_tensor(
                    oracle_state_q01, dtype=torch.float32
                )
                self._oracle_state_q99 = torch.as_tensor(
                    oracle_state_q99, dtype=torch.float32
                )
                self._oracle_video_reader = _OracleSkillVideoReader(
                    oracle_dataset_dir
                )
            else:
                self._oracle_state_q01 = None
                self._oracle_state_q99 = None
                self._oracle_video_reader = None
        else:
            self._oracle_action_q01 = None
            self._oracle_action_q99 = None
            self._oracle_state_q01 = None
            self._oracle_state_q99 = None
            self._oracle_video_reader = None
        self._foveated_vision = FoveatedVisionAugmentationConfig.from_policy(
            policy.config,
            # Training augmentation must never be sampled during evaluation.
            randomization_enabled=False,
        )
        self._requires_focus_uv_condition = str(
            getattr(policy.config, "architecture_label", "")
        ).startswith(("arch8_1", "arch8_2")) or bool(getattr(policy.config, "uses_top_uv_goal", False))
        self._terminator_requires_focus_uv = bool(getattr(self.terminator, "requires_goal_uv", False))
        architecture_label = str(getattr(policy.config, "architecture_label", ""))
        extra_end_pose_labels = {
            "wristonly_1", "wristonly_2", "both_1", "both_2", "both_3", "both_4", "both_5", "fullskill_1", "fullskill_2", *START_VISION_ARCH_LABELS,
            "wristonly_lit_1", "both_lit_1", "wristonly_lit_2",
            "both_lit_2", "wristonly_lit_3", "both_lit_3",
            "wristonly_lit_4", "both_lit_4", "both_lit_4_dedicated", "wristonly_lit_5", "both_lit_5", "both_lit_6", "both_lit_7",
        }
        extra_end_pose_labels.update(RESIDUAL_PATCH_ARCH_LABELS)
        extra_end_pose_labels.update(DIRECT_PATCH_ARCH_LABELS)
        self._requires_end_pose_condition = architecture_label.startswith(
            ("arch9_1", "arch9_2", "arch10_1", "arch10_2", "arch11_1", "arch11_2", "arch12_1", "arch12_2", "arch16", "arch17", "arch18")
        ) or architecture_label in extra_end_pose_labels
        if getattr(policy.config, "uses_top_uv_goal", False):
            self._requires_end_pose_condition = bool(
                getattr(policy.config, "uses_gt_expert_xyz", False)
                and not getattr(policy.config, "uses_start_predicted_expert_xyz", False)
            )
        if self.expert_xyz_source == "gt":
            self._requires_end_pose_condition = True
        # Arch16/Arch17/Arch19 condition the Expert on (skill-end xyz - skill-start xyz). The start is
        # not predicted: it is the grounded proprio observed when the active skill began.
        self._requires_skill_start_condition = architecture_label.startswith(
            ("arch16", "arch17", "arch18", "arch19")
        ) or architecture_label in {
            "wristonly_lit_1", "both_lit_1", "wristonly_lit_2", "both_lit_2",
            "wristonly_lit_4", "both_lit_4", "both_lit_4_dedicated", "wristonly_lit_5", "both_lit_5", "both_lit_6", "both_lit_7",
            "both_3", "both_4", "both_5", "fullskill_1", "fullskill_2", *START_VISION_ARCH_LABELS, *RESIDUAL_PATCH_ARCH_LABELS, *DIRECT_PATCH_ARCH_LABELS,
        }
        if getattr(policy.config, "uses_uniform_pi05_vanila_expert", False):
            self._requires_skill_start_condition = False
        self._requires_end_xyz_condition = str(
            getattr(policy.config, "architecture_label", "")
        ).startswith(("arch13", "arch14", "arch15", "arch19", "arch20"))
        self._requires_any_end_pose_condition = (
            self._requires_end_pose_condition
            or self._requires_end_xyz_condition
            or bool(getattr(self.terminator, "requires_goal_xyz", False))
        )
        # Arch9--Arch12 generate actions from wrist vision only. Keep the top
        # observation available to predictors/terminators, but render its VSA
        # input panel as black so the evaluation video does not imply that the
        # action policy consumed it.
        self._uses_vsa_top_view = _architecture_uses_vsa_top_view(
            architecture_label
        )
        self._sequences: list[list[int]] | None = None
        self._gt_lengths: list[list[int]] | None = None
        self._oracle_actions: list[list[dict | None]] | None = None
        self._focus_uvs: list[list[np.ndarray | None]] | None = None
        self._end_states: list[list[np.ndarray | None]] | None = None
        self._references: list[list[int]] | None = None
        self._reference_lengths: list[list[int]] | None = None
        self._reference_oracle_actions: list[list[dict | None]] | None = None
        self._reference_focus_uvs: list[list[np.ndarray | None]] | None = None
        self._focus_valids = self._reference_focus_valids = None
        self._reference_end_states: list[list[np.ndarray | None]] | None = None
        self._references_synthetic = False
        self._action_queue: deque = deque(maxlen=self.n_action_steps)
        self._capture_vsa_top_inputs = False
        self._goal_noise = GoalNoisePerturber(
            std_m=goal_noise_std_m,
            target=goal_noise_target,
            seed=goal_noise_seed,
        )
        self.reset()

    def set_forced_skill_token_sequences(self, sequences) -> None:
        self._focus_valids = [[bool(s.get("focus_valid", True)) if isinstance(s, dict) else False
                               for s in sequence] for sequence in sequences]
        (
            self._sequences,
            self._gt_lengths,
            self._oracle_actions,
            self._focus_uvs,
            self._end_states,
        ) = _parse_sequences(sequences)
        self.reset()

    def set_reference_skill_token_sequences(self, sequences) -> None:
        self._reference_focus_valids = [[bool(s.get("focus_valid", True)) if isinstance(s, dict) else False
                                        for s in sequence] for sequence in sequences]
        self._references_synthetic = _is_synthetic_sequences(sequences)
        (
            self._references,
            self._reference_lengths,
            self._reference_oracle_actions,
            self._reference_focus_uvs,
            self._reference_end_states,
        ) = _parse_sequences(sequences)
        self.reset()

    def reset(self) -> None:
        intervention = getattr(self, "task0_intervention", None)
        if intervention is not None:
            intervention.reset()
        if hasattr(self, "policy"):
            self.policy.reset()
        if self.terminator is not None and hasattr(self.terminator, "reset"):
            self.terminator.reset()
        runtime_preprocessor = getattr(self, "_runtime_preprocessor", None)
        if runtime_preprocessor is not None:
            runtime_preprocessor.reset()
        self._action_queue.clear()
        goal_noise = getattr(self, "_goal_noise", None)
        if goal_noise is not None:
            goal_noise.reset()
        source = self._sequences if self.skill_source == "gt" else self._references
        count = len(source) if source is not None else 0
        self._cursor = [0] * count
        self._skill_step = [0] * count
        # Unlike ``_skill_step``, this counter advances only after an action is
        # actually sent to the environment.  It therefore provides an exact
        # minimum-dwell guard without the first-step off-by-one in termination
        # evaluation.
        self._executed_skill_steps = [0] * count
        self._skill_order = [-1] * count
        self._skill_start_states: list[torch.Tensor | None] = [None] * count
        self._start_vision_inputs: list[dict | None] = [None] * count
        self._preskill_last_observations: list[dict | None] = [None] * count
        self._preskill_inputs: list[dict | None] = [None] * count
        self._terminator_start_states: list[torch.Tensor | None] = [None] * count
        self._terminator_normalized_start_states: list[torch.Tensor | None] = [None] * count
        self._active_trace = [None] * count
        self._pending_advance: set[int] = set()
        self._pending_episode_done: set[int] = set()
        self._episode_done = [False] * count
        self._skill_end_fired = [False] * count
        self._predicted_codes: torch.Tensor | None = None
        self._predictor_previous_codes: torch.Tensor | None = None
        self._predicted_focus_uvs: torch.Tensor | None = None
        self._predicted_end_states: torch.Tensor | None = None
        self._diagnostic_predicted_codes: torch.Tensor | None = None
        self._diagnostic_gt_end_states: torch.Tensor | None = None
        self._diagnostic_predicted_end_states: torch.Tensor | None = None
        self._stage2_vlm_start: dict[str, torch.Tensor] | None = None
        self._oracle_mode_latent_cache: torch.Tensor | None = None
        self._oracle_mode_latent_orders: list[int] = [-1] * count
        self._pending_oracle_skill_metadata: dict[int, dict] = {}
        self._active_vsa_top_input: np.ndarray | None = None
        self._active_vsa_wrist_input: np.ndarray | None = None
        self._vsa_top_input_frames: list[np.ndarray] = []
        self._vsa_wrist_input_frames: list[np.ndarray] = []
        # Updated through ``record_executed_action`` after both the policy and
        # environment postprocessors have run.  A prev-action terminator was
        # trained on this raw action space, not on the policy-normalized chunk.
        self._last_executed_action: torch.Tensor | None = None
        self._trace: list[dict] = []
        self._pending_motion_plan = None
        self._motion_full_skill_cache = {}
        # One raw (pre-normalization, grounded) EEF pose per environment step. The video overlay
        # needs the pose at every rendered frame, while the trace only records skill boundaries.
        self._eef_pose_log: list[np.ndarray] = []
        self._pending_gripper_chunks: list[dict] = []
        self._episode_step = 0
        self._started = False

    def set_capture_vsa_top_inputs(self, enabled: bool) -> None:
        """Enable bounded capture of the actual top and wrist VSA inputs."""
        self._capture_vsa_top_inputs = bool(enabled)
        self._active_vsa_top_input = None
        self._active_vsa_wrist_input = None
        self._vsa_top_input_frames = []
        self._vsa_wrist_input_frames = []

    def get_vsa_top_input_frames(self) -> np.ndarray | None:
        """Return the VSA top input used at every policy step as (B,T,H,W,C)."""
        if not self._vsa_top_input_frames:
            return None
        return np.stack(self._vsa_top_input_frames, axis=1)

    def set_capture_motion_plans(self, enabled: bool, samples_per_skill: int = 4, independent_base: bool = False) -> None:
        model = getattr(self.policy, "model", None)
        window = bool(getattr(self.policy.config, "uses_motion_window", False))
        bspline = bool(getattr(self.policy.config, "uses_bspline_plan", False))
        canonical = (bool(getattr(self.policy.config, "skill_flow_enabled", False))
                     and getattr(self.policy.config, "skill_flow_target", "") == "canonical"
                     and callable(getattr(self.policy, "predict_skill_only_action_chunk", None)))
        if enabled and not (window or canonical or bspline):
            raise ValueError("Motion-plan images require a 4H, canonical full-skill, or Bspline checkpoint.")
        if enabled and canonical and self.skill_source != "gt":
            raise ValueError("Canonical motion diagnostics require GT skills and their lengths.")
        if samples_per_skill <= 0:
            raise ValueError("Motion-plan samples_per_skill must be positive.")
        self.capture_motion_plans = bool(enabled)
        self.motion_plan_samples_per_skill = int(samples_per_skill)
        if model is not None:
            model.capture_motion_plans = bool(enabled and window)
            model.capture_independent_motion_base = bool(enabled and window and independent_base)
        self._pending_motion_plan = None
        self._motion_full_skill_cache = {}

    def _capture_motion_plan(self, action_batch: dict, chunk: torch.Tensor) -> None:
        """Capture real H; sample canonical auxiliaries once per skill in a forked RNG."""
        if bool(getattr(self.policy.config, "uses_bspline_plan", False)):
            # Read the auxiliary head from the ACTUAL deployed action forward.
            # No extra inference, RNG draws, cache consumption, or teacher plan.
            prediction = getattr(self.policy.model, "_bspline_prediction", None)
            if prediction is None:
                raise RuntimeError("Bspline action sampler did not expose its proprio readout.")
            grounding = str(getattr(self.policy.config, "proprio_grounding", "none"))
            offset = self.get_grounding_offset() if grounding == "episode_start_xyz" else np.zeros((len(chunk), 3))
            if offset is None:
                raise RuntimeError("Bspline visualization requires the runtime episode grounding origin.")
            plan = {
                "kind": "bspline", "proprio_normalized": prediction.detach().clone(),
                "state_q01": list(self.policy.config.chunk_end_state_q01),
                "state_q99": list(self.policy.config.chunk_end_state_q99),
                "grounding_offset": np.asarray(offset).copy(),
                "flow_time": 1.0 / int(self.policy.config.num_inference_steps),
            }
            for key in (RAW_STATE, SKILL_START_STATE, SKILL_END_STATE):
                if key in action_batch:
                    plan[key] = action_batch[key].detach().clone()
        elif bool(getattr(self.policy.config, "uses_motion_window", False)):
            plan = self.policy.model._last_motion_plan
            if plan is None:
                raise RuntimeError("Motion-window sampler did not expose its readouts.")
            self.policy.model._last_motion_plan = None
        else:
            full_skills = []
            for index, order in enumerate(self._skill_order):
                key = (index, order)
                if key not in self._motion_full_skill_cache:
                    if self._gt_lengths is None or not (0 <= order < len(self._gt_lengths[index])):
                        raise ValueError("Full-skill diagnostics need an exact GT occurrence length.")
                    length = int(self._gt_lengths[index][order])
                    maximum = int(self.policy.config.skill_flow_max_length)
                    if not 0 < length <= maximum:
                        raise ValueError(f"Diagnostic GT length {length} is outside trained horizon 1..{maximum}.")
                    subset = self._batch_rows(action_batch, torch.tensor([index], device=chunk.device), len(chunk))
                    extra = {}
                    latent = getattr(self.policy, "_last_eval_mode_latent", None)
                    if latent is not None:
                        extra["mode_latent"] = latent[index:index + 1]
                    # A dedicated deterministic diagnostic stream, not the
                    # noise that the next real H prediction will consume.
                    # Seed CPU/current CUDA only; torch.manual_seed would
                    # also mutate CUDA devices not saved by this fork.
                    devices = [chunk.device.index] if chunk.device.type == "cuda" else []
                    with torch.random.fork_rng(devices=devices):
                        seed = (torch.initial_seed() + 0x4D4F54494F4E
                                + (index + 1) * 1000003 + (order + 1) * 1000033) % (2**63 - 1)
                        torch.default_generator.manual_seed(seed)
                        if devices:
                            with torch.cuda.device(chunk.device):
                                torch.cuda.manual_seed(seed)
                        full = self.policy.predict_skill_only_action_chunk(subset, horizon=length, **extra)
                    self._motion_full_skill_cache[key] = {
                        "actions": full[0].detach(), "gt_length": length,
                        "skill_start_step": self._episode_step,
                    }
                full_skills.append(self._motion_full_skill_cache[key])
            plan = {"kind": "canonical", "full_skills": full_skills}
        self._pending_motion_plan = {
            **plan, "episode_step": self._episode_step,
            "skill_indices": list(self._skill_order),
            "tokens": [int(self._trace[index]["codebook_token"]) if index is not None else -1
                       for index in self._active_trace],
            "chunk": chunk.detach(), "n_action_steps": self.n_action_steps,
        }

    def pop_motion_plan(self):
        plan = self._pending_motion_plan
        self._pending_motion_plan = None
        return plan

    def get_vsa_wrist_input_frames(self) -> np.ndarray | None:
        """Return the VSA wrist input used at every policy step as (B,T,H,W,C)."""
        if not self._vsa_wrist_input_frames:
            return None
        return np.stack(self._vsa_wrist_input_frames, axis=1)

    def uses_vsa_top_view(self) -> bool:
        """Return whether the action policy consumes its captured top-camera input."""
        return self._uses_vsa_top_view

    def record_executed_action(self, action: torch.Tensor) -> None:
        """Remember the action actually sent to the environment for obs_(t+1)."""
        self._last_executed_action = action.detach().clone()
        if not self._started:
            return
        for batch_index in range(min(len(self._executed_skill_steps), action.shape[0])):
            if not self._episode_done[batch_index]:
                self._executed_skill_steps[batch_index] += 1

    def _predict_codes(self, batch: dict) -> torch.Tensor:
        return self.policy.predict_skill_code(self._predictor_context_batch(batch)).view(-1).long()

    def _predictor_context_batch(self, batch: dict) -> dict:
        """One held previous executed skill per environment, never the new prediction."""
        state = batch[OBS_STATE]
        if self._predictor_previous_codes is None:
            self._predictor_previous_codes = torch.full(
                (state.shape[0],), -1, dtype=torch.long, device=state.device
            )
        return {**batch, "skill_previous_code": self._predictor_previous_codes.clone()}

    def _predict_codes_and_focus_uv(
        self, batch: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        predictor = getattr(self.policy, "predict_skill_code_and_focus_uv", None)
        if not callable(predictor):
            raise RuntimeError(
                "focus_source=predictor requires a policy with joint skill/UV "
                "predictor inference."
            )
        codes, focus_uv = predictor(self._predictor_context_batch(batch))
        codes = codes.view(-1).long()
        focus_uv = focus_uv.reshape(-1, 2).float()
        if codes.shape[0] != focus_uv.shape[0]:
            raise RuntimeError(
                "Predictor returned inconsistent skill/focus batches: "
                f"codes={tuple(codes.shape)}, focus_uv={tuple(focus_uv.shape)}."
            )
        if not bool(torch.isfinite(focus_uv).all()):
            raise RuntimeError("Predictor returned non-finite focus UV values.")
        if bool((focus_uv.abs() > 1.0001).any()):
            raise RuntimeError(
                "Predictor focus UV must be normalized to [-1, 1], got "
                f"range=[{float(focus_uv.min()):.4f}, "
                f"{float(focus_uv.max()):.4f}]."
            )
        return codes, focus_uv

    def _predict_codes_and_end_state(
        self, batch: dict, skill_code: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        predictor = getattr(self.policy, "predict_skill_code_and_end_state", None)
        if not callable(predictor):
            raise RuntimeError("pose_source=predictor requires a joint skill/end-state predictor.")
        # Only the new GT-skill mode needs the extended signature; every existing caller and any
        # policy that still takes the batch alone must keep working unchanged.
        batch = self._predictor_context_batch(batch)
        codes, end_state = (
            predictor(batch) if skill_code is None else predictor(batch, skill_code=skill_code)
        )
        codes = codes.view(-1).long()
        end_state = end_state.float()
        pose_dim = 3 if self.policy.config.skill_end_pose_mode == "xyz" else 6
        if end_state.ndim != 2 or end_state.shape[0] != codes.shape[0] or end_state.shape[1] < pose_dim:
            raise RuntimeError(f"Predictor end state must have shape [batch, >={pose_dim}].")
        if not bool(torch.isfinite(end_state[:, :pose_dim]).all()):
            raise RuntimeError("Predictor returned a non-finite skill-end pose.")
        return codes, end_state[:, :pose_dim]

    def _refresh_predictor_diagnostics(
        self,
        batch: dict,
        indices: list[int],
        device: torch.device,
    ) -> None:
        """Evaluate both spatial conditions once at each selected replan."""
        if not self.predictor_diagnostics:
            return
        diagnostic = getattr(
            self.policy, "predict_skill_and_end_state_diagnostics", None
        )
        if not callable(diagnostic):
            raise RuntimeError(
                "predictor_diagnostics requires "
                "predict_skill_and_end_state_diagnostics()."
            )
        source = self._sequences if self.skill_source == "gt" else self._references
        if source is None or len(source) != len(self._skill_order):
            raise RuntimeError(
                "Predictor diagnostics require one GT skill sequence per rollout."
            )
        advancing = set(indices)
        gt_codes = []
        for batch_index, sequence in enumerate(source):
            if not sequence:
                raise RuntimeError(
                    f"Predictor diagnostics found an empty GT sequence for batch={batch_index}."
                )
            if self.skill_source == "gt":
                order = self._cursor[batch_index]
            else:
                order = self._skill_order[batch_index]
                if batch_index in advancing:
                    order += 1
                order = max(0, order)
            gt_codes.append(int(sequence[min(order, len(sequence) - 1)]))
        predicted, gt_conditioned, predicted_conditioned = diagnostic(
            self._predictor_context_batch(batch),
            torch.tensor(gt_codes, dtype=torch.long, device=device),
        )
        predicted = predicted.reshape(-1).long().to(device)
        gt_conditioned = gt_conditioned.to(device)
        predicted_conditioned = predicted_conditioned.to(device)
        pose_dim = 3 if self.policy.config.skill_end_pose_mode == "xyz" else 6
        expected_pose = (len(source), pose_dim)
        if (
            tuple(gt_conditioned.shape) != expected_pose
            or tuple(predicted_conditioned.shape) != expected_pose
            or tuple(predicted.shape) != (len(source),)
        ):
            raise RuntimeError(
                "Predictor diagnostic output shape mismatch: "
                f"skill={tuple(predicted.shape)}, "
                f"gt_pose={tuple(gt_conditioned.shape)}, "
                f"pred_pose={tuple(predicted_conditioned.shape)}, "
                f"expected_pose={expected_pose}."
            )
        if self._diagnostic_predicted_codes is None:
            self._diagnostic_predicted_codes = predicted.clone()
            self._diagnostic_gt_end_states = gt_conditioned.clone()
            self._diagnostic_predicted_end_states = predicted_conditioned.clone()
            return
        selected = torch.as_tensor(indices, dtype=torch.long, device=device)
        self._diagnostic_predicted_codes.index_copy_(
            0, selected, predicted.index_select(0, selected)
        )
        self._diagnostic_gt_end_states.index_copy_(
            0, selected, gt_conditioned.index_select(0, selected)
        )
        self._diagnostic_predicted_end_states.index_copy_(
            0, selected, predicted_conditioned.index_select(0, selected)
        )

    def _current_codes(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.skill_source != "gt":
            if self._predicted_codes is None or len(self._predicted_codes) != batch_size:
                raise RuntimeError("Predictor skill codes have not been initialized.")
            return self._predicted_codes.to(device)
        if self._sequences is None or len(self._sequences) != batch_size:
            raise RuntimeError(
                "set_forced_skill_token_sequences must provide one sequence per environment."
            )
        return torch.tensor(
            [
                self._sequences[index][self._cursor[index]]
                for index in range(batch_size)
            ],
            dtype=torch.long,
            device=device,
        )

    def _focus_uv_at(self, batch_index: int, skill_order: int) -> np.ndarray:
        """Return the exact demonstration's GT focus for one skill occurrence."""
        source = (
            self._focus_uvs
            if self.skill_source == "gt"
            else self._reference_focus_uvs
        )
        if source is None or batch_index >= len(source):
            raise RuntimeError(
                "Foveated evaluation has no GT focus sequence for "
                f"batch_index={batch_index}. Use oracle.episode_exact=true."
            )
        if skill_order < 0 or skill_order >= len(source[batch_index]):
            raise RuntimeError(
                "Foveated evaluation advanced outside its GT focus sequence: "
                f"batch_index={batch_index}, skill_order={skill_order}, "
                f"available={len(source[batch_index])}."
            )
        focus_uv = source[batch_index][skill_order]
        if focus_uv is None:
            raise RuntimeError(
                "Foveated evaluation found no GT focus UV for "
                f"batch_index={batch_index}, skill_order={skill_order}. "
                "Rebuild the SkillVLA focus artifact."
            )
        return focus_uv

    def _current_focus_uvs(self, batch_size: int) -> list[np.ndarray]:
        if self.focus_source == "predictor":
            if (
                self._predicted_focus_uvs is None
                or self._predicted_focus_uvs.shape != (batch_size, 2)
            ):
                raise RuntimeError(
                    "Predicted focus UVs have not been initialized for the "
                    "current skill occurrences."
                )
            return [
                row.detach().float().cpu().numpy().copy()
                for row in self._predicted_focus_uvs
            ]
        if self.skill_source == "gt":
            if len(self._cursor) != batch_size:
                raise RuntimeError("GT focus cursor batch size is inconsistent.")
            orders = self._cursor
        else:
            if len(self._skill_order) != batch_size:
                raise RuntimeError("Reference focus cursor batch size is inconsistent.")
            orders = self._skill_order
        return [
            self._focus_uv_at(batch_index, int(orders[batch_index]))
            for batch_index in range(batch_size)
        ]

    def _current_focus_valids(self, batch_size: int) -> list[bool]:
        if self.focus_source == "predictor":
            return [True] * batch_size
        forced = self.skill_source == "gt"
        source = getattr(self, "_focus_valids" if forced else "_reference_focus_valids", None)
        orders = self._cursor if forced else self._skill_order
        return [bool(source[i][int(orders[i])]) if source is not None else True
                for i in range(batch_size)]

    def _current_end_poses(self, batch_size: int) -> list[np.ndarray]:
        pose_dim = 3 if self.policy.config.skill_end_pose_mode == "xyz" else 6
        if self.pose_source == "predictor":
            predicted = self._predicted_end_states
            if predicted is None or predicted.shape != (batch_size, pose_dim):
                raise RuntimeError("Predicted end poses have not been initialized for this skill.")
            result = [row.detach().float().cpu().numpy().copy() for row in predicted]
            orders = self._skill_order
            return [
                self._apply_goal_noise(
                    pose,
                    target="end",
                    batch_index=index,
                    skill_order=int(orders[index]),
                )
                for index, pose in enumerate(result)
            ]
        source = self._end_states if self.skill_source == "gt" else self._reference_end_states
        orders = self._cursor if self.skill_source == "gt" else self._skill_order
        if source is None or len(source) != batch_size:
            raise RuntimeError("GT end-pose sequence is unavailable; use episode_exact=true.")
        result = []
        for index, order in enumerate(orders):
            if not 0 <= order < len(source[index]) or source[index][order] is None:
                raise RuntimeError(f"GT end pose is missing for batch={index}, skill={order}.")
            result.append(source[index][order][:pose_dim].copy())
        return [
            self._apply_goal_noise(
                pose,
                target="end",
                batch_index=index,
                skill_order=int(orders[index]),
            )
            for index, pose in enumerate(result)
        ]

    def _apply_goal_noise(
        self,
        state: np.ndarray | torch.Tensor,
        *,
        target: str,
        batch_index: int,
        skill_order: int,
    ) -> np.ndarray | torch.Tensor:
        """Perturb XYZ in raw metres before policy-side goal normalization."""
        noise = self._goal_noise.noise_xyz(
            target=target,
            batch_index=batch_index,
            skill_order=skill_order,
        )
        if torch.is_tensor(state):
            perturbed = state.clone()
            perturbed[:3] += torch.as_tensor(
                noise, device=perturbed.device, dtype=perturbed.dtype
            )
            return perturbed
        perturbed = np.asarray(state).copy()
        perturbed[:3] += noise.astype(perturbed.dtype, copy=False)
        return perturbed

    def _apply_foveated_vision(
        self,
        batch: dict,
        *,
        focus_uvs: list[np.ndarray] | None = None,
    ) -> None:
        """Apply deterministic checkpoint-owned foveation to VSA inputs only."""
        if not self._foveated_vision.enabled:
            return
        missing = [
            key for key in (CURRENT_IMAGE, CURRENT_WRIST) if key not in batch
        ]
        if missing:
            raise ValueError(
                f"Foveated Stage-1 evaluation is missing image inputs {missing}."
            )
        top = batch[CURRENT_IMAGE]
        wrist = batch[CURRENT_WRIST]
        if top.ndim != 4 or wrist.ndim != 4 or top.shape[0] != wrist.shape[0]:
            raise ValueError(
                "Foveated evaluation expects top/wrist BCHW tensors with equal "
                f"batch size, got {tuple(top.shape)} and {tuple(wrist.shape)}."
            )
        batch_size = int(top.shape[0])
        focus_uvs = (
            self._current_focus_uvs(batch_size)
            if focus_uvs is None
            else focus_uvs
        )
        if len(focus_uvs) != batch_size:
            raise ValueError(
                f"Expected {batch_size} focus UV rows, got {len(focus_uvs)}."
            )
        top_rows, wrist_rows = [], []
        for index, focus_uv in enumerate(focus_uvs):
            foveated_top, foveated_wrist = augment_camera_pair(
                top[index].detach().cpu(),
                wrist[index].detach().cpu(),
                focus_uv,
                self._foveated_vision,
            )
            top_rows.append(foveated_top)
            wrist_rows.append(foveated_wrist)
        batch[CURRENT_IMAGE] = torch.stack(top_rows).to(
            device=top.device, dtype=top.dtype
        )
        batch[CURRENT_WRIST] = torch.stack(wrist_rows).to(
            device=wrist.device, dtype=wrist.dtype
        )

    def _start_skill(self, batch_index: int, codes: torch.Tensor) -> None:
        if hasattr(self, "_preskill_inputs"):
            # Saved on EVERY observed frame, not just action-chunk replans.
            self._preskill_inputs[batch_index] = self._preskill_last_observations[batch_index]
        self._skill_order[batch_index] += 1
        if hasattr(self, "_executed_skill_steps"):
            self._executed_skill_steps[batch_index] = 0
        # Re-latched from the observation that plans this skill's first action chunk.
        self._skill_start_states[batch_index] = None
        if hasattr(self, "_start_vision_inputs"):
            self._start_vision_inputs[batch_index] = None
        if not hasattr(self, "_terminator_start_states"):
            self._terminator_start_states = [None] * len(self._skill_order)
        self._terminator_start_states[batch_index] = None
        if hasattr(self, "_terminator_normalized_start_states"):
            self._terminator_normalized_start_states[batch_index] = None
        skill_index = self._skill_order[batch_index]
        record = {
            "batch_index": batch_index,
            "codebook_token": int(codes[batch_index]),
            "skill_index": skill_index,
            "episode_timestep": self._episode_step,
            "length": 0,
            "end_probs": [],
            "skill_source": self.skill_source,
        }
        if self.predictor_diagnostics:
            labels = self._sequences if self.skill_source == "gt" else self._references
            lengths = self._gt_lengths if self.skill_source == "gt" else self._reference_lengths
            end_states = self._end_states if self.skill_source == "gt" else self._reference_end_states
            has_label = bool(
                labels is not None
                and batch_index < len(labels)
                and skill_index < len(labels[batch_index])
            )
            predicted_code = int(self._diagnostic_predicted_codes[batch_index])
            gt_code = int(labels[batch_index][skill_index]) if has_label else None
            gt_boundary = (
                int(sum(lengths[batch_index][:skill_index]))
                if has_label and lengths is not None
                else None
            )
            record.update(
                {
                    "predictor_diagnostics": True,
                    "gt_skill_code": gt_code,
                    "predicted_skill_code": predicted_code,
                    "predicted_skill_correct": (
                        predicted_code == gt_code if gt_code is not None else None
                    ),
                    "actual_replan_timestep": self._episode_step,
                    "gt_boundary_timestep": gt_boundary,
                    "replan_timing_error_steps": (
                        self._episode_step - gt_boundary
                        if gt_boundary is not None
                        else None
                    ),
                }
            )
            has_end_state = bool(
                has_label
                and end_states is not None
                and batch_index < len(end_states)
                and skill_index < len(end_states[batch_index])
                and end_states[batch_index][skill_index] is not None
            )
            if has_end_state:
                gt_xyz = np.asarray(
                    end_states[batch_index][skill_index][:3], dtype=np.float32
                )
                gt_conditioned_xyz = (
                    self._diagnostic_gt_end_states[batch_index, :3]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )
                predicted_conditioned_xyz = (
                    self._diagnostic_predicted_end_states[batch_index, :3]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )
                record["gt_end_xyz"] = gt_xyz.tolist()
                for condition, xyz in (
                    ("gt_skill", gt_conditioned_xyz),
                    ("pred_skill", predicted_conditioned_xyz),
                ):
                    error = xyz - gt_xyz
                    prefix = f"predictor_{condition}_conditioned_xyz"
                    record[f"{prefix}_prediction"] = xyz.tolist()
                    record[f"{prefix}_error_m"] = error.tolist()
                    record[f"{prefix}_l2_m"] = float(np.linalg.norm(error))
                    record[f"{prefix}_mae_m"] = float(np.abs(error).mean())
        self._trace.append(record)
        self._active_trace[batch_index] = len(self._trace) - 1
        self._trace[-1]["expert_xyz_source"] = self.expert_xyz_source
        if self._foveated_vision.enabled or self._requires_focus_uv_condition or getattr(self, "_terminator_requires_focus_uv", False):
            focus_uv = self._current_focus_uvs(len(self._skill_order))[batch_index]
            self._trace[-1]["focus_uv"] = focus_uv.tolist()
            self._trace[-1]["focus_source"] = self.focus_source
        if self._requires_any_end_pose_condition:
            pose = self._current_end_poses(len(self._skill_order))[batch_index]
            self._trace[-1]["end_pose"] = pose.tolist()
            self._trace[-1]["pose_source"] = self.pose_source
            if self.expert_xyz_source == "gt":
                self._trace[-1]["expert_end_xyz_m"] = np.asarray(pose)[:3].tolist()
            cond_mode = getattr(self, "cond_goal_mode", "normal")
            if cond_mode != "normal":
                self._trace[-1]["cond_goal_mode"] = cond_mode
                self._trace[-1]["expert_end_xyz_m"] = np.asarray(pose)[:3].tolist()
                self._trace[-1]["cond_end_xyz_m"] = (
                    None if cond_mode == "off" else
                    (np.asarray(pose)[:3] + np.asarray(self.cond_goal_offset_m)).tolist()
                )
            if self._goal_noise.applies_to("end"):
                noise = self._goal_noise.noise_xyz(
                    target="end",
                    batch_index=batch_index,
                    skill_order=self._skill_order[batch_index],
                )
                clean_pose = np.asarray(pose).copy()
                clean_pose[:3] -= noise
                self._trace[-1]["end_pose_clean"] = clean_pose.tolist()
                self._trace[-1]["goal_noise_end_xyz_m"] = noise.tolist()
        metadata = self._pending_oracle_skill_metadata.pop(batch_index, None)
        if metadata is not None:
            self._trace[-1].update(metadata)

    def _capture_stage2_vlm_start(
        self, batch: dict, batch_indices: list[int]
    ) -> None:
        """Snapshot one VLM condition per skill; keep the VSA observation live."""
        if getattr(self.policy, "name", None) != "skill_vla_stage2":
            return
        source_keys = (
            CURRENT_IMAGE,
            CURRENT_WRIST,
            OBS_LANGUAGE_TOKENS,
            OBS_LANGUAGE_ATTENTION_MASK,
        )
        missing = [key for key in source_keys if key not in batch]
        if missing:
            raise ValueError(
                "Stage-2 evaluation requires current images and state-tokenized "
                f"language at each skill boundary; missing={missing}."
            )
        if self._stage2_vlm_start is None:
            self._stage2_vlm_start = {
                key: batch[key].detach().clone() for key in source_keys
            }
            return
        for key in source_keys:
            current = batch[key]
            cached = self._stage2_vlm_start[key]
            if current.shape[0] != cached.shape[0]:
                raise ValueError(
                    "Stage-2 evaluation batch size changed within an episode: "
                    f"{current.shape[0]} != {cached.shape[0]}."
                )
            index = torch.as_tensor(batch_indices, device=current.device, dtype=torch.long)
            cached[index] = current[index].detach()

    def _apply_stage2_vlm_start(self, action_batch: dict) -> None:
        if self._stage2_vlm_start is None:
            return
        action_batch["skill_start_image"] = self._stage2_vlm_start[CURRENT_IMAGE]
        action_batch["skill_start_wrist_image"] = self._stage2_vlm_start[CURRENT_WRIST]
        # These tokens already contain the discretized proprio state. Replacing
        # them here keeps the state prompt fixed while current OBS_STATE remains
        # available to the VSA.
        action_batch[OBS_LANGUAGE_TOKENS] = self._stage2_vlm_start[
            OBS_LANGUAGE_TOKENS
        ]
        action_batch[OBS_LANGUAGE_ATTENTION_MASK] = self._stage2_vlm_start[
            OBS_LANGUAGE_ATTENTION_MASK
        ]

    def _terminator_fired(self, progress: float, probability: float) -> bool:
        progress_high = progress >= self.progress_threshold
        termination_high = probability >= self.end_threshold
        if self.end_mode == "progress":
            return progress_high
        if self.end_mode == "termination":
            return termination_high
        if self.end_mode == "and":
            return progress_high and termination_high
        return progress_high or termination_high

    @staticmethod
    def _batch_rows(batch: dict, indices: torch.Tensor, batch_size: int) -> dict:
        """Select vector-environment rows while preserving scalar metadata."""
        selected = {}
        for key, value in batch.items():
            if (
                isinstance(value, torch.Tensor)
                and value.ndim > 0
                and value.shape[0] == batch_size
            ):
                selected[key] = value.index_select(0, indices.to(value.device))
            else:
                selected[key] = value
        return selected

    def _oracle_action_payload_at(
        self, batch_index: int, skill_order: int
    ) -> dict | None:
        source = (
            self._oracle_actions
            if self.skill_source == "gt"
            else self._reference_oracle_actions
        )
        if source is None or batch_index >= len(source):
            return None
        if skill_order < 0 or skill_order >= len(source[batch_index]):
            return None
        return source[batch_index][skill_order]

    def _oracle_action_payload(self, batch_index: int) -> dict | None:
        return self._oracle_action_payload_at(
            batch_index, self._skill_order[batch_index]
        )

    @staticmethod
    def _quantile_normalize(
        values: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor
    ) -> torch.Tensor:
        denominator = q99 - q01
        denominator = torch.where(
            denominator == 0,
            torch.full_like(denominator, 1e-8),
            denominator,
        )
        return 2.0 * (values - q01) / denominator - 1.0

    def _select_oracle_skill_codes(
        self,
        action_batch: dict,
        batch_indices: list[int],
        skill_orders: list[int],
        device: torch.device,
    ) -> dict[int, int]:
        """Choose one code per new skill from its exact GT trajectory."""
        if self.skill_source != "oracle":
            raise RuntimeError("Oracle skill selection requested for a non-oracle panel.")
        if len(batch_indices) != len(skill_orders):
            raise ValueError("Oracle skill indices/orders must have equal lengths.")
        selector = getattr(self.policy, "select_hindsight_skill_code", None)
        if not callable(selector):
            raise ValueError("The Stage-2 policy has no hindsight skill selector.")
        batch_size = int(action_batch[OBS_STATE].shape[0])
        selected_codes: dict[int, int] = {}
        for batch_index, skill_order in zip(
            batch_indices, skill_orders, strict=True
        ):
            full_batch, normalized, valid = self._full_skill_oracle_inputs(
                action_batch,
                batch_index,
                skill_order,
                device,
            )
            selected, scores = selector(
                full_batch,
                normalized,
                valid,
                timesteps=self.oracle_skill_timesteps,
                aggregate_windows=True,
            )
            code = int(selected.reshape(-1)[0].item())
            selected_codes[batch_index] = code
            reference_code = int(self._references[batch_index][skill_order])
            row_scores = scores[0].detach().float().cpu()
            self._pending_oracle_skill_metadata[batch_index] = {
                "oracle_skill_gt_code": reference_code,
                "oracle_skill_score": float(row_scores[code].item()),
                "oracle_skill_candidate_scores": row_scores.tolist(),
                "oracle_skill_score_metric": "main_route_full_skill_flow_mse",
                "oracle_skill_timesteps": self.oracle_skill_timesteps,
                "oracle_skill_target_steps": int(valid.sum().item()),
                "oracle_skill_windows": int(normalized.shape[0]),
            }
        return selected_codes

    def _full_skill_oracle_inputs(
        self,
        action_batch: dict,
        batch_index: int,
        skill_order: int,
        device: torch.device,
    ) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """Build teacher-forced main-route windows for one exact-demo skill."""
        payload = self._oracle_action_payload_at(batch_index, skill_order)
        if payload is None:
            raise RuntimeError(
                "Full-skill oracle has no exact GT action payload for "
                f"batch={batch_index}, skill_order={skill_order}."
            )
        required = {
            "actions",
            "valid",
            "states",
            "timestamps",
            "episode_start_state",
            "episode_index",
        }
        missing = sorted(required.difference(payload))
        if missing:
            raise ValueError(
                f"Full-skill oracle payload is missing {missing}. Rebuild its "
                "episode-exact action map."
            )
        raw_actions = torch.as_tensor(
            payload["actions"], dtype=torch.float32, device=device
        )
        valid = torch.as_tensor(payload["valid"], dtype=torch.bool, device=device)
        if raw_actions.ndim != 3 or valid.shape != raw_actions.shape[:2]:
            raise ValueError(
                "Full-skill oracle expects actions [W,C,A] and valid [W,C], "
                f"got {tuple(raw_actions.shape)} and {tuple(valid.shape)}."
            )
        if not bool(valid.any()):
            raise ValueError("Full-skill oracle trajectory has no valid actions.")
        assert self._oracle_action_q01 is not None
        assert self._oracle_action_q99 is not None
        normalized_actions = self._quantile_normalize(
            raw_actions,
            self._oracle_action_q01.to(device=device)[None, None],
            self._oracle_action_q99.to(device=device)[None, None],
        )

        states = torch.as_tensor(
            payload["states"], dtype=torch.float32, device=device
        )
        episode_start_state = torch.as_tensor(
            payload["episode_start_state"], dtype=torch.float32, device=device
        )
        grounding = str(
            getattr(self.policy.config, "proprio_grounding", "none") or "none"
        ).strip().lower().replace("-", "_")
        if grounding == "episode_start_xyz":
            states = states.clone()
            states[:, :3] -= episode_start_state[:3]
        elif grounding != "none":
            raise ValueError(
                f"Full-skill oracle does not support proprio_grounding={grounding!r}."
            )
        assert self._oracle_state_q01 is not None
        assert self._oracle_state_q99 is not None
        normalized_states = self._quantile_normalize(
            states,
            self._oracle_state_q01.to(device=device)[None],
            self._oracle_state_q99.to(device=device)[None],
        )

        if self._oracle_video_reader is None:
            raise RuntimeError("Full-skill oracle video reader is unavailable.")
        decoded = self._oracle_video_reader.read(
            int(payload["episode_index"]), np.asarray(payload["timestamps"])
        )
        window_count = int(raw_actions.shape[0])
        full_batch = {
            OBS_STATE: normalized_states,
            CURRENT_IMAGE: decoded[CURRENT_IMAGE].to(device=device),
            CURRENT_WRIST: decoded[CURRENT_WRIST].to(device=device),
        }
        if self._requires_focus_uv_condition:
            full_batch[SKILL_FOCUS_UV] = action_batch[SKILL_FOCUS_UV][
                batch_index : batch_index + 1
            ].expand(window_count, 2)
        if self._requires_end_pose_condition or self._requires_end_xyz_condition:
            if SKILL_END_STATE not in action_batch:
                # select_action injects the goal only once the skill it belongs to has started,
                # so the skill-code lookahead cannot score a goal-conditioned family.
                raise ValueError(
                    f"{getattr(self.policy.config, 'architecture_label', '?')} conditions on the "
                    "skill-end pose, which is not available while the oracle is still choosing "
                    "the next skill code; skill_source=oracle is unsupported for this family."
                )
            end_pose = action_batch[SKILL_END_STATE][batch_index : batch_index + 1]
            full_batch[SKILL_END_STATE] = end_pose.expand(window_count, -1)
            if self._requires_end_xyz_condition:
                full_batch[SKILL_END_XYZ] = full_batch[SKILL_END_STATE][:, :3]
            if self.expert_xyz_source == "gt":
                full_batch[SKILL_EXPERT_XYZ_OVERRIDE] = full_batch[
                    SKILL_END_STATE
                ][:, :3]
        if self._requires_skill_start_condition:
            # Arch16--Arch18 build the Expert goal from the skill's START xyz as well, so a
            # teacher-forced replay has to carry it too. Here that start is the skill's first
            # window, in the same raw grounded metres the runtime latches from the observation.
            full_batch[SKILL_START_STATE] = states[:1].expand(window_count, -1)
        if self._foveated_vision.enabled:
            focus_uv = self._focus_uv_at(batch_index, skill_order)
            self._apply_foveated_vision(
                full_batch,
                focus_uvs=[focus_uv] * window_count,
            )
        if getattr(self.policy, "name", None) == "skill_vla_stage2":
            for key in (
                "skill_start_image",
                "skill_start_wrist_image",
                OBS_LANGUAGE_TOKENS,
                OBS_LANGUAGE_ATTENTION_MASK,
            ):
                if key not in action_batch:
                    raise ValueError(
                        f"Full-skill Stage-2 oracle is missing {key!r}."
                    )
                value = action_batch[key][batch_index : batch_index + 1]
                full_batch[key] = value.expand(window_count, *value.shape[1:])
            # Unique across exact episodes/skills but shared by all windows and
            # candidate codes, allowing candidate-independent VLM memory reuse.
            cache_id = int(payload["episode_index"]) * 10000 + int(skill_order)
            full_batch[STAGE2_VLM_CACHE_ID] = torch.full(
                (window_count,), cache_id, dtype=torch.long, device=device
            )
        return full_batch, normalized_actions, valid

    def _select_full_skill_oracle(
        self,
        action_batch: dict,
        batch_index: int,
        device: torch.device,
        selector,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Score one shared z over every main-route window of one GT skill."""
        full_batch, normalized_actions, valid = self._full_skill_oracle_inputs(
            action_batch,
            batch_index,
            self._skill_order[batch_index],
            device,
        )
        window_count = int(normalized_actions.shape[0])
        code = action_batch["skill_code"][batch_index].reshape(1).expand(
            window_count
        )
        full_batch["skill_code"] = code
        full_batch["skill_sequence"] = code[:, None]
        full_batch["skill_index"] = torch.zeros(
            window_count, dtype=torch.long, device=device
        )
        selected, scores = selector(
            full_batch,
            normalized_actions,
            valid,
            grid_size=self.oracle_latent_grid_size,
            timesteps=self.oracle_latent_timesteps,
            aggregate_windows=True,
        )
        selected_noise = getattr(self.policy, "_last_hindsight_mode_noise", None)
        return selected, scores, selected_noise

    def _apply_oracle_mode_latent(
        self, action_batch: dict, device: torch.device
    ) -> None:
        """Select a hindsight z per skill or per online action chunk."""
        if self.latent_source != "oracle":
            return
        selector = getattr(self.policy, "select_hindsight_mode_latent", None)
        if not callable(selector):
            raise ValueError(
                "latent_source=oracle requires a latent-enabled Stage-1 or "
                "Stage-2 policy."
            )
        batch_size = int(action_batch[OBS_STATE].shape[0])
        latent_dim = int(getattr(self.policy.config, "skill_flow_latent_dim", 0))
        if latent_dim <= 0:
            raise ValueError("Oracle latent evaluation found no latent dimension.")
        if (
            self._oracle_mode_latent_cache is None
            or self._oracle_mode_latent_cache.shape != (batch_size, latent_dim)
            or self._oracle_mode_latent_cache.device != device
        ):
            self._oracle_mode_latent_cache = torch.full(
                (batch_size, latent_dim),
                float("nan"),
                device=device,
                dtype=torch.float32,
            )
            self._oracle_mode_latent_orders = [-1] * batch_size

        stale = [
            index
            for index in range(batch_size)
            if self._oracle_mode_latent_orders[index] != self._skill_order[index]
        ]
        available = [
            index for index in stale if self._oracle_action_payload(index) is not None
        ]
        for index in stale:
            self._oracle_mode_latent_orders[index] = self._skill_order[index]
            if index not in available:
                self._oracle_mode_latent_cache[index].fill_(float("nan"))

        # start_chunk/full_skill select once when a new skill becomes active.
        # per_chunk deliberately reselects at every action replanning point;
        # this method is called only when the shared action queue is empty.
        if self.oracle_latent_target == "per_chunk":
            available = [
                index
                for index in range(batch_size)
                if self._oracle_action_payload(index) is not None
            ]

        if available and self.oracle_latent_target == "full_skill":
            full_noise = None
            for batch_index in available:
                selected, scores, selected_noise = self._select_full_skill_oracle(
                    action_batch, batch_index, device, selector
                )
                self._oracle_mode_latent_cache[batch_index] = selected[0].to(
                    device=device, dtype=torch.float32
                )
                if selected_noise is not None:
                    expected_noise_shape = (
                        1,
                        int(getattr(self.policy.config, "chunk_size", 0)),
                        int(getattr(self.policy.config, "max_action_dim", 0)),
                    )
                    if tuple(selected_noise.shape) != expected_noise_shape:
                        raise RuntimeError(
                            "Full-skill hindsight selector returned an "
                            "incompatible first-window noise: expected "
                            f"{expected_noise_shape}, got {tuple(selected_noise.shape)}."
                        )
                    if full_noise is None:
                        full_noise = torch.full(
                            (batch_size, *expected_noise_shape[1:]),
                            float("nan"),
                            device=device,
                            dtype=torch.float32,
                        )
                    full_noise[batch_index] = selected_noise[0].to(
                        device=device, dtype=torch.float32
                    )
                trace_index = self._active_trace[batch_index]
                if trace_index is not None:
                    candidate_scores = scores[0]
                    self._trace[trace_index]["oracle_latent"] = (
                        selected[0].detach().cpu().tolist()
                    )
                    self._trace[trace_index]["oracle_latent_score"] = float(
                        candidate_scores.min().item()
                    )
                    self._trace[trace_index]["predicted_latent_score"] = float(
                        candidate_scores[0].item()
                    )
                    self._trace[trace_index]["oracle_latent_target"] = "full_skill"
            if full_noise is not None:
                action_batch[SKILL_FLOW_NOISE_OVERRIDE] = full_noise
            available = []

        if available:
            indices = torch.as_tensor(available, dtype=torch.long, device=device)
            subset = self._batch_rows(action_batch, indices, batch_size)
            oracle_window_indices: dict[int, int] = {}

            def _current_payload_value(index: int, field: str):
                value = np.asarray(self._oracle_action_payload(index)[field])
                if self.oracle_latent_target != "per_chunk":
                    return value
                if value.ndim < 2:
                    raise ValueError(
                        "Per-chunk oracle requires a leading GT-window axis for "
                        f"{field!r}, got shape {value.shape}."
                    )
                # select_action increments _skill_step before planning. Subtract
                # one to recover the number of actions already executed in the
                # current skill, then map it to the loader's n_action_steps
                # window stride.
                executed = max(0, int(self._skill_step[index]) - 1)
                window_index = min(
                    executed // max(1, self.n_action_steps),
                    int(value.shape[0]) - 1,
                )
                oracle_window_indices[index] = window_index
                return value[window_index]

            raw_actions = torch.stack(
                [
                    torch.as_tensor(
                        _current_payload_value(index, "actions"),
                        dtype=torch.float32,
                        device=device,
                    )
                    for index in available
                ]
            )
            valid = torch.stack(
                [
                    torch.as_tensor(
                        _current_payload_value(index, "valid"),
                        dtype=torch.bool,
                        device=device,
                    )
                    for index in available
                ]
            )
            assert self._oracle_action_q01 is not None
            assert self._oracle_action_q99 is not None
            q01 = self._oracle_action_q01.to(device=device)[None, None]
            q99 = self._oracle_action_q99.to(device=device)[None, None]
            denominator = q99 - q01
            denominator = torch.where(
                denominator == 0,
                torch.full_like(denominator, 1e-8),
                denominator,
            )
            normalized_actions = 2.0 * (raw_actions - q01) / denominator - 1.0
            selected, scores = selector(
                subset,
                normalized_actions,
                valid,
                grid_size=self.oracle_latent_grid_size,
                timesteps=self.oracle_latent_timesteps,
            )
            self._oracle_mode_latent_cache.index_copy_(
                0, indices, selected.to(dtype=torch.float32)
            )
            selected_noise = getattr(
                self.policy, "_last_hindsight_mode_noise", None
            )
            if selected_noise is not None:
                expected_noise_shape = (
                    len(available),
                    int(getattr(self.policy.config, "chunk_size", 0)),
                    int(getattr(self.policy.config, "max_action_dim", 0)),
                )
                if tuple(selected_noise.shape) != expected_noise_shape:
                    raise RuntimeError(
                        "Stage-1 hindsight selector returned an incompatible "
                        "source-noise shape: expected "
                        f"{expected_noise_shape}, got {tuple(selected_noise.shape)}."
                    )
                full_noise = torch.full(
                    (batch_size, *expected_noise_shape[1:]),
                    float("nan"),
                    device=device,
                    dtype=torch.float32,
                )
                full_noise.index_copy_(
                    0, indices, selected_noise.to(device=device, dtype=torch.float32)
                )
                action_batch[SKILL_FLOW_NOISE_OVERRIDE] = full_noise
            for local_index, batch_index in enumerate(available):
                trace_index = self._active_trace[batch_index]
                if trace_index is None:
                    continue
                candidate_scores = scores[local_index]
                self._trace[trace_index]["oracle_latent"] = (
                    selected[local_index].detach().cpu().tolist()
                )
                self._trace[trace_index]["oracle_latent_score"] = float(
                    candidate_scores.min().item()
                )
                self._trace[trace_index]["predicted_latent_score"] = float(
                    candidate_scores[0].item()
                )
                if self.oracle_latent_target == "per_chunk":
                    self._trace[trace_index]["oracle_latent_target"] = "per_chunk"
                    self._trace[trace_index]["oracle_window_index"] = int(
                        oracle_window_indices[batch_index]
                    )

        latent_override_key = (
            STAGE2_MODE_LATENT_OVERRIDE
            if getattr(self.policy, "name", None) == "skill_vla_stage2"
            else SKILL_FLOW_MODE_LATENT_OVERRIDE
        )
        action_batch[latent_override_key] = self._oracle_mode_latent_cache.clone()

    def set_capture_fullskill_video(self, enabled: bool, *, max_batch_episodes: int | None = None) -> None:
        """Capture deployed plans, or a visualization-only auxiliary denoising plan."""
        self._fullskill_video_batch_limit = max_batch_episodes
        enabled = bool(enabled and (max_batch_episodes is None or max_batch_episodes > 0))
        config = self.policy.config
        independent_auxiliary = bool(
            getattr(config, "uses_independent_skill_planner", False)
            and not config.reads_bspline_plan
        )
        diagnostic = bool(
            independent_auxiliary
            and getattr(config, "skill_planner_mode", "") == "denoising"
            and callable(getattr(
                self.policy, "predict_independent_plan_for_visualization", None
            ))
        )
        exposed = bool(
            getattr(config, "uses_bspline_plan", False)
            and not independent_auxiliary
        )
        self.capture_fullskill_video = bool(enabled and (exposed or diagnostic))
        self._capture_diagnostic_fullskill = bool(enabled and diagnostic)
        if enabled and not self.capture_fullskill_video:
            logging.warning("Fullskill video overlay requires an exposed Bspline plan; skipping overlay for this panel.")

    def _record_fullskill_video(self, action_batch: dict | None = None) -> None:
        """Save each rendered episode's replan, without sampling unrendered slots."""
        diagnostic = bool(getattr(self, "_capture_diagnostic_fullskill", False))
        limit = getattr(self, "_fullskill_video_batch_limit", None)
        selected = [
            batch_index for batch_index, trace_index in enumerate(self._active_trace)
            if trace_index is not None
            and (limit is None or batch_index < limit)
            and not (
                diagnostic and getattr(self.policy.config, "dual_uses_start_proprio", False)
                and self._trace[trace_index].get("fullskill_plans")
            )
        ]
        if not selected:
            return
        if diagnostic:
            if action_batch is None:
                raise ValueError(
                    "Visualization-only fullskill capture requires the action batch."
                )
            device = next(self.policy.parameters()).device
            devices = [device.index] if device.type == "cuda" else []
            # The overlay must not perturb the paired Action/terminator RNG
            # stream. A fixed diagnostic stream also makes rerendered plans
            # reproducible for the same rollout seed.
            with torch.random.fork_rng(devices=devices):
                seed = (torch.initial_seed() + 0x46554C4C534B494C) % (2**63 - 1)
                torch.default_generator.manual_seed(seed)
                if devices:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
                prediction = self.policy.predict_independent_plan_for_visualization(
                    action_batch, batch_indices=selected,
                )
        else:
            prediction = getattr(self.policy.model, "_bspline_prediction", None)
            if prediction is not None:
                prediction = prediction[selected]
        if prediction is None:
            logging.warning("Fullskill video overlay: action forward exposed no Bspline prediction.")
            return
        config = self.policy.config
        normalized_state = prediction.detach().float().cpu().numpy()
        xyz = normalized_state[..., :3].copy()
        q01 = np.asarray(config.chunk_end_state_q01, dtype=np.float64)[:3]
        q99 = np.asarray(config.chunk_end_state_q99, dtype=np.float64)[:3]
        xyz = (xyz + 1) * .5 * np.maximum(q99 - q01, 1e-6) + q01
        if str(getattr(config, "proprio_grounding", "none")) == "episode_start_xyz":
            offset = self.get_grounding_offset()
            if offset is None:
                logging.warning("Fullskill video overlay: missing episode grounding origin; skipping plan.")
                return
            xyz = xyz + np.asarray(offset).reshape(-1, 1, 3)[selected]
        for prediction_index, batch_index in enumerate(selected):
            trace_index = self._active_trace[batch_index]
            point = {
                "episode_timestep": int(self._episode_step),
                "xyz_world": xyz[prediction_index].tolist(),
            }
            if getattr(config, "bspline_gripper_action", False):
                if normalized_state.shape[-1] != 7:
                    raise ValueError("Gripper-action fullskill prediction must be 7D.")
                commands = normalized_state[prediction_index, :, 6]
                point["gripper_action"] = commands.tolist()
                point["gripper_open_fraction"] = np.clip((1 - commands) / 2, 0, 1).tolist()
            elif normalized_state.shape[-1] == 8:
                # LIBERO/Coffee: left/right finger qpos have opposite signs.
                # Their normalized opening fractions are (left+1)/2 and
                # (1-right)/2. This describes predicted state, not action.
                fingers = normalized_state[prediction_index, :, 6:8]
                limits_low = np.asarray(config.chunk_end_state_q01)[6:8]
                limits_high = np.asarray(config.chunk_end_state_q99)[6:8]
                point["gripper_qpos"] = (
                    (fingers + 1) * .5 * np.maximum(limits_high - limits_low, 1e-6)
                    + limits_low
                ).tolist()
                point["gripper_open_fraction"] = np.clip(
                    (2 + fingers[:, 0] - fingers[:, 1]) / 4, 0, 1,
                ).tolist()
            self._trace[trace_index].setdefault("fullskill_plans", []).append(point)

    def _record_video_goals(self, action_batch: dict) -> None:
        """Record actual chunk inputs without another prediction or a GT fallback."""
        config = self.policy.config
        xyz = action_batch.get(SKILL_EXPERT_XYZ_OVERRIDE)
        if xyz is None and (
            getattr(config, "uses_start_predicted_expert_xyz", False)
            or getattr(config, "uses_predicted_expert_xyz", False)
        ):
            getter = getattr(self.policy, "get_inference_goal_xyz", None)
            if callable(getter):
                try:
                    xyz = getter()
                except RuntimeError as error:
                    logging.warning("Video Expert XYZ unavailable: %s", error)
        uv = action_batch.get(SKILL_FOCUS_UV)
        if xyz is None and uv is None:
            return
        xyz = None if xyz is None else xyz.detach().float().cpu()
        if uv is not None:
            uv = uv.detach().float().cpu()
            uv = torch.where(torch.isfinite(uv).all(-1, keepdim=True),
                             uv.clamp(-1, 1), torch.full_like(uv, float("nan")))
        model_uv = None
        crop = getattr(self.policy, "_vsa_top_crop", None)
        if crop is not None and uv is not None:
            from lerobot.policies.skill_expert.vsa_top_crop import map_uv

            model_uv = map_uv(crop, uv)[0]
        for batch_index, trace_index in enumerate(self._active_trace):
            if trace_index is None:
                continue
            record = self._trace[trace_index]
            point = {"episode_timestep": int(self._episode_step)}
            if model_uv is not None:
                point["focus_uv_model"] = model_uv[batch_index].tolist()
            for field, values in (("expert_end_xyz_m", xyz), ("focus_uv", uv)):
                if values is not None and batch_index < len(values):
                    row = values[batch_index].tolist()
                    point[field] = row
                    record.setdefault(field, row)
            record.setdefault("goal_points", []).append(point)

    def _record_mode_latents(self) -> None:
        """Attach the current chunk's baseline/predicted and actually-used z.

        The top-level fields are retained as a backward-compatible snapshot of
        the most recently planned chunk.  ``latent_points`` is the temporal
        record used by video rendering; without it a per-chunk predictor's
        latest value would be painted over the entire skill.
        """
        predicted = getattr(
            self.policy, "_last_eval_predicted_mode_latent", None
        )
        baseline = getattr(
            self.policy, "_last_eval_baseline_mode_latent", None
        )
        used = getattr(self.policy, "_last_eval_mode_latent", None)
        reference = predicted if predicted is not None else baseline
        if reference is None:
            return
        reference = reference.detach().float().cpu()
        used = None if used is None else used.detach().float().cpu()
        for batch_index, trace_index in enumerate(self._active_trace):
            if trace_index is None or batch_index >= reference.shape[0]:
                continue
            reference_values = reference[batch_index].tolist()
            if predicted is not None:
                self._trace[trace_index]["predicted_latent"] = reference_values
            else:
                self._trace[trace_index]["baseline_latent"] = reference_values
            used_values = (
                reference_values
                if used is None or batch_index >= used.shape[0]
                else used[batch_index].tolist()
            )
            self._trace[trace_index]["used_latent"] = used_values

            point = {
                "episode_timestep": int(self._episode_step),
                "skill_step": int(self._skill_step[batch_index]),
                "used_latent": used_values,
            }
            if predicted is not None:
                point["predicted_latent"] = reference_values
            else:
                point["baseline_latent"] = reference_values
            # Copy the currently selected oracle z into the same temporal
            # record. It is constant for skill-level targets and can change at
            # every point for the per-chunk target.
            oracle_values = self._trace[trace_index].get("oracle_latent")
            if oracle_values is not None:
                point["oracle_latent"] = oracle_values
            self._trace[trace_index].setdefault("latent_points", []).append(point)

    def _can_advance(self, batch_index: int) -> bool:
        if self.skill_source == "gt":
            return self._cursor[batch_index] < len(self._sequences[batch_index]) - 1
        if self.skill_source == "oracle":
            return self._skill_order[batch_index] < len(
                self._references[batch_index]
            ) - 1
        if self.advance_mode == "gt":
            return self._cursor[batch_index] < len(self._references[batch_index]) - 1
        # A predicted skill stream may outlive its finite GT reference. That is
        # valid when every runtime condition is predicted, but a GT pose has no
        # defined value after the final reference occurrence. Treat a boundary
        # on that occurrence as episode completion instead of starting an
        # impossible extra skill.
        if self.pose_source == "gt" and self._requires_any_end_pose_condition:
            if self._reference_end_states is None:
                return False
            return self._skill_order[batch_index] < len(
                self._reference_end_states[batch_index]
            ) - 1
        # A learned predictor/terminator can otherwise emit an unbounded number
        # of skill occurrences. GT-focus evaluation has one exact focus per
        # reference occurrence, so there is no valid focus for an extra one.
        # Predicted focus has no such reference-sequence limit.
        if (self._foveated_vision.enabled or self._requires_focus_uv_condition or getattr(self, "_terminator_requires_focus_uv", False)) and self.focus_source == "gt":
            if self._reference_focus_uvs is None:
                return False
            return self._skill_order[batch_index] < len(
                self._reference_focus_uvs[batch_index]
            ) - 1
        return True

    def _reset_terminator_history(self, indices, batch, *, seed_current):
        reset_skill = getattr(self.terminator, "reset_skill", None)
        if callable(reset_skill) and indices:
            reset_skill(indices, batch.get(RAW_STATE), seed_current=seed_current)

    def _activate_pending_advances(
        self, batch: dict, device: torch.device, *, seed_history=False
    ) -> set[int]:
        indices = sorted(self._pending_advance)
        if not indices:
            return set()
        previous_codes = self._current_codes(len(self._cursor), device).detach().clone()
        self._predictor_context_batch(batch)
        held_previous_codes = self._predictor_previous_codes.clone()
        task0 = getattr(self, "task0_intervention", None)
        held_task0_uv = self._predicted_focus_uvs.clone() if task0 is not None and task0.mode in {"uv_only", "skill_uv"} else None
        self._predictor_previous_codes[indices] = previous_codes[indices].to(
            self._predictor_previous_codes.device
        )
        if self.skill_source == "gt":
            for batch_index in indices:
                self._cursor[batch_index] += 1
        else:
            if self.advance_mode == "gt":
                for batch_index in indices:
                    self._cursor[batch_index] += 1
        self._capture_stage2_vlm_start(batch, indices)
        if self.predictor_diagnostics:
            self._refresh_predictor_diagnostics(batch, indices, device)
            if self.skill_source == "external":
                if self._predicted_codes is None:
                    self._predicted_codes = self._diagnostic_predicted_codes.clone()
                self._predicted_codes[indices] = self._diagnostic_predicted_codes[
                    indices
                ]
            if self.pose_source == "predictor" and self._requires_any_end_pose_condition:
                diagnostic_end_states = (
                    self._diagnostic_gt_end_states
                    if self.skill_source == "gt"
                    else self._diagnostic_predicted_end_states
                )
                if self._predicted_end_states is None:
                    self._predicted_end_states = diagnostic_end_states.clone()
                self._predicted_end_states[indices] = diagnostic_end_states[indices]
        elif self.skill_source != "gt":
            if self.skill_source == "oracle":
                action_batch = dict(batch)
                self._apply_stage2_vlm_start(action_batch)
                selected = self._select_oracle_skill_codes(
                    action_batch,
                    indices,
                    [self._skill_order[index] + 1 for index in indices],
                    device,
                )
                for batch_index, code in selected.items():
                    self._predicted_codes[batch_index] = code
            else:
                if self.focus_source == "predictor":
                    new_codes, new_focus_uvs = self._predict_codes_and_focus_uv(batch)
                    new_codes = new_codes.to(device)
                    new_focus_uvs = new_focus_uvs.to(device)
                    if self._predicted_focus_uvs is None:
                        self._predicted_focus_uvs = new_focus_uvs.clone()
                    self._predicted_focus_uvs[indices] = new_focus_uvs[indices]
                elif self.pose_source == "predictor" and self._requires_any_end_pose_condition:
                    new_codes, new_end_states = self._predict_codes_and_end_state(batch)
                    new_codes = new_codes.to(device)
                    new_end_states = new_end_states.to(device)
                    if self._predicted_end_states is None:
                        self._predicted_end_states = new_end_states.clone()
                    self._predicted_end_states[indices] = new_end_states[indices]
                else:
                    new_codes = self._predict_codes(batch).to(device)
                self._predicted_codes[indices] = new_codes[indices]
        elif self.pose_source == "predictor" and self._requires_any_end_pose_condition:
            # GT skills with a PREDICTED goal. The spatial head is skill-conditioned, so handing it
            # the GT code measures the predicted goal on its own, with the skill choice taken out.
            gt_codes = self._current_codes(len(self._cursor), device)
            _, new_end_states = self._predict_codes_and_end_state(batch, skill_code=gt_codes)
            new_end_states = new_end_states.to(device)
            if self._predicted_end_states is None:
                self._predicted_end_states = new_end_states.clone()
            self._predicted_end_states[indices] = new_end_states[indices]
        proposal = None
        intervention = getattr(self, "task0_intervention", None)
        if intervention is not None:
            if indices != [0]:
                raise ValueError("Task0 intervention requires single-environment boundaries.")
            raw_code = int(self._predicted_codes[0])
            raw_uv = self._predicted_focus_uvs[0].detach().float().cpu().numpy().copy()
            proposal = intervention.propose(raw_code, raw_uv, self._episode_step,
                                            current_code=int(previous_codes[0]))
            if proposal is not None and intervention.mode != "baseline":
                self._predicted_codes[0] = proposal["applied_skill"]
                self._predicted_focus_uvs[0] = self._predicted_focus_uvs.new_tensor(proposal["applied_uv"])
        codes = self._current_codes(len(self._cursor), device)
        accepted_indices = indices
        if (
            self.reject_same_skill_transition
            and self.skill_source in {"own", "external"}
            and self.advance_mode != "gt"
        ):
            accepted_indices = []
            for batch_index in indices:
                if int(codes[batch_index]) == int(previous_codes[batch_index]):
                    if intervention is not None:
                        intervention.reject(proposal)
                        if proposal is not None:
                            # Do not inject a reference goal or consume a reference
                            # phase at a boundary rejected by the existing policy.
                            self._predicted_focus_uvs[0] = (
                                held_task0_uv[0] if held_task0_uv is not None
                                else self._predicted_focus_uvs.new_tensor(raw_uv)
                            )
                    # A boundary followed by the same predicted code is a
                    # within-skill replan, not a new skill occurrence.  Keep
                    # the original start state/order/dwell counter intact.
                    self._skill_end_fired[batch_index] = False
                    self._predictor_previous_codes[batch_index] = held_previous_codes[batch_index]
                    trace_index = self._active_trace[batch_index]
                    if trace_index is not None:
                        self._trace[trace_index].setdefault(
                            "same_skill_transition_rejections", []
                        ).append(
                            {
                                "episode_timestep": int(self._episode_step),
                                "skill_step": int(self._skill_step[batch_index]),
                                "codebook_token": int(codes[batch_index]),
                            }
                        )
                    continue
                accepted_indices.append(batch_index)
        raw_start_source = batch.get(RAW_STATE)
        for batch_index in accepted_indices:
            self._skill_step[batch_index] = 0
            self._start_skill(batch_index, codes)
            if intervention is not None and proposal is not None:
                intervention.commit(proposal)
                self._trace[self._active_trace[batch_index]]["task0_intervention"] = proposal
            # Latch the Terminator start proprio at the exact transition
            # observation.  Previously this happened on the next policy call,
            # after the first action of the new skill had already executed.
            if (
                (bool(getattr(self.terminator, "requires_start_proprio", False))
                 or bool(getattr(self.policy.config, "vlm_termination_start_proprio", False)))
                and raw_start_source is not None
            ):
                self._terminator_start_states[batch_index] = (
                    raw_start_source[batch_index]
                    .detach()
                    .to(device=device, dtype=torch.float32)
                    .clone()
                )
                if getattr(self.policy.config, "vlm_termination_start_proprio", False):
                    self._terminator_normalized_start_states[batch_index] = batch[OBS_STATE][batch_index].detach().clone()
        self._reset_terminator_history(accepted_indices, batch, seed_current=seed_history)
        self._pending_advance.clear()
        # All requested indices were handled in this observation.  Returning
        # rejected rows too prevents fixed-chunk mode from querying and
        # rejecting the same boundary twice before an action executes.
        return set(indices)

    @torch.no_grad()
    def select_action(self, batch: dict) -> torch.Tensor:
        device = next(self.policy.parameters()).device
        batch_size = int(batch[OBS_STATE].shape[0])
        if len(self._episode_done) != batch_size:
            self._episode_done = [False] * batch_size
        self._skill_end_fired = [False] * batch_size
        if not self._started:
            if self.skill_source != "gt":
                if self._references is None or len(self._references) != batch_size:
                    raise RuntimeError(
                        "Predictor evaluation needs one GT reference sequence per environment."
                    )
            self._capture_stage2_vlm_start(batch, list(range(batch_size)))
            if self.predictor_diagnostics:
                self._refresh_predictor_diagnostics(
                    batch, list(range(batch_size)), device
                )
                if self.skill_source == "external":
                    self._predicted_codes = self._diagnostic_predicted_codes.clone()
                if (
                    self.pose_source == "predictor"
                    and self._requires_any_end_pose_condition
                ):
                    self._predicted_end_states = (
                        self._diagnostic_gt_end_states
                        if self.skill_source == "gt"
                        else self._diagnostic_predicted_end_states
                    ).clone()
            elif self.skill_source == "oracle":
                action_batch = dict(batch)
                self._apply_stage2_vlm_start(action_batch)
                selected = self._select_oracle_skill_codes(
                    action_batch,
                    list(range(batch_size)),
                    [0] * batch_size,
                    device,
                )
                self._predicted_codes = torch.tensor(
                    [selected[index] for index in range(batch_size)],
                    dtype=torch.long,
                    device=device,
                )
            elif self.skill_source != "gt":
                if self.focus_source == "predictor":
                    codes, focus_uvs = self._predict_codes_and_focus_uv(batch)
                    self._predicted_codes = codes.to(device)
                    self._predicted_focus_uvs = focus_uvs.to(device)
                elif self.pose_source == "predictor" and self._requires_any_end_pose_condition:
                    codes, end_states = self._predict_codes_and_end_state(batch)
                    self._predicted_codes = codes.to(device)
                    self._predicted_end_states = end_states.to(device)
                else:
                    self._predicted_codes = self._predict_codes(batch).to(device)
            elif self.pose_source == "predictor" and self._requires_any_end_pose_condition:
                # GT skills, predicted goal: ask the spatial head for the GT skill's goal.
                gt_codes = self._current_codes(batch_size, device)
                _, end_states = self._predict_codes_and_end_state(batch, skill_code=gt_codes)
                self._predicted_end_states = end_states.to(device)
            codes = self._current_codes(batch_size, device)
            for batch_index in range(batch_size):
                self._start_skill(batch_index, codes)
            self._started = True

        # Fixed mode activates a previously detected boundary only after every
        # queued action has run. Immediate mode discards the shared batch queue
        # and replans from the current observation instead.
        activated_at_start = set()
        if self._pending_advance and (
            not self._action_queue or self.immediate_replan_on_skill_end
        ):
            if self.immediate_replan_on_skill_end:
                self._action_queue.clear()
            activated_at_start = self._activate_pending_advances(batch, device)
        if self._pending_episode_done and (
            not self._action_queue or self.immediate_replan_on_skill_end
        ):
            if self.immediate_replan_on_skill_end:
                self._action_queue.clear()
            for batch_index in self._pending_episode_done:
                self._episode_done[batch_index] = True
            self._pending_episode_done.clear()

        codes = self._current_codes(batch_size, device)
        progress = probability = None
        if self.advance_mode != "gt":
            required = [RAW_IMAGE, RAW_WRIST]
            if getattr(self.terminator, "requires_state", True):
                required.insert(0, RAW_STATE)
            missing = [key for key in required if key not in batch]
            if missing:
                raise ValueError(
                    "The saved policy preprocessor must preserve raw terminator inputs; "
                    f"missing={missing}."
                )
            terminator_kwargs = {
                "previous_action": self._last_executed_action,
            }
            if getattr(self.terminator, "uses_vsa_prefix", False):
                terminator_kwargs["normalized_state"] = batch[OBS_STATE]
            if bool(getattr(self.terminator, "requires_start_proprio", False)):
                if RAW_STATE not in batch:
                    raise ValueError(
                        "Start-proprio terminator requires preserved raw proprio state."
                    )
                raw_start_source = batch[RAW_STATE].detach().to(
                    device=device, dtype=torch.float32
                )
                for batch_index in range(batch_size):
                    if self._terminator_start_states[batch_index] is None:
                        self._terminator_start_states[batch_index] = (
                            raw_start_source[batch_index].clone()
                        )
                terminator_kwargs["start_state"] = torch.stack(
                    [
                        self._terminator_start_states[index]
                        for index in range(batch_size)
                    ]
                )
                if getattr(self.terminator, "uses_vsa_prefix", False):
                    for index in range(batch_size):
                        if self._terminator_normalized_start_states[index] is None:
                            self._terminator_normalized_start_states[index] = batch[OBS_STATE][index].detach().clone()
                    terminator_kwargs["normalized_start_state"] = torch.stack(self._terminator_normalized_start_states)
            if bool(getattr(self.terminator, "requires_goal_xyz", False)):
                terminator_kwargs["goal_xyz"] = torch.as_tensor(
                    np.stack(self._current_end_poses(batch_size)),
                    device=device,
                    dtype=torch.float32,
                )[..., :3]
            if bool(getattr(self.terminator, "requires_goal_uv", False)):
                terminator_kwargs["goal_uv"] = torch.as_tensor(
                    np.stack(self._current_focus_uvs(batch_size)), device=device, dtype=torch.float32,
                )
            progress, probability = self.terminator.terminate(
                codes,
                batch.get(RAW_STATE),
                batch[RAW_IMAGE],
                batch[RAW_WRIST],
                **terminator_kwargs,
            )

        for batch_index in range(batch_size):
            trace = self._trace[self._active_trace[batch_index]]
            if self.advance_mode != "gt":
                trace["end_probs"].append(
                    {
                        "episode_timestep": self._episode_step,
                        "skill_step": self._skill_step[batch_index],
                        "prob": float(probability[batch_index]),
                        "progress": float(progress[batch_index]),
                    }
                )
            self._skill_step[batch_index] += 1
            trace["length"] = self._skill_step[batch_index]
            if batch_index in activated_at_start:
                continue
            if batch_index in self._pending_advance:
                continue
            if self.advance_mode == "gt":
                lengths = (
                    self._gt_lengths
                    if self.skill_source == "gt"
                    else self._reference_lengths
                )
                target = lengths[batch_index][self._cursor[batch_index]]
                fired = self._skill_step[batch_index] >= max(1, int(target))
            else:
                fired = self._terminator_fired(
                    float(progress[batch_index]), float(probability[batch_index])
                )
                if self._executed_skill_steps[batch_index] < self.min_skill_steps:
                    fired = False
                # GT-skill panels know the canonical skill duration. Ignore a
                # noisy terminator firing during the configurable initial
                # fraction of that duration, while leaving predicted/external
                # skill panels untouched.
                if (
                    fired
                    and self.skill_source in {"gt", "oracle"}
                    and self.gt_termination_min_fraction > 0.0
                ):
                    if self.skill_source == "gt":
                        target = self._gt_lengths[batch_index][
                            self._cursor[batch_index]
                        ]
                    else:
                        target = self._reference_lengths[batch_index][
                            self._skill_order[batch_index]
                        ]
                    minimum_step = max(
                        1,
                        int(
                            math.ceil(
                                max(1, int(target))
                                * self.gt_termination_min_fraction
                            )
                        ),
                    )
                    if self._skill_step[batch_index] < minimum_step:
                        fired = False
                if self.max_skill_length > 0 and self._can_advance(batch_index):
                    fired |= self._skill_step[batch_index] >= self.max_skill_length

            if not fired:
                continue
            self._skill_end_fired[batch_index] = True
            if self._can_advance(batch_index):
                self._pending_advance.add(batch_index)
            elif self.immediate_replan_on_skill_end or not self._action_queue:
                self._episode_done[batch_index] = True
            else:
                self._pending_episode_done.add(batch_index)

        # Immediate mode interrupts the current action chunk as soon as this
        # observation fires the boundary. Fixed mode preserves the old behavior:
        # activate only when the queue has naturally reached a replanning point.
        if self._pending_advance and (
            not self._action_queue or self.immediate_replan_on_skill_end
        ):
            if self.immediate_replan_on_skill_end:
                self._action_queue.clear()
            self._activate_pending_advances(batch, device, seed_history=True)

        if not self._action_queue:
            codes = self._current_codes(batch_size, device)
            action_batch = dict(batch)
            action_batch["skill_code"] = codes
            action_batch["skill_sequence"] = codes[:, None]
            action_batch["skill_index"] = torch.zeros(
                batch_size, dtype=torch.long, device=device
            )
            self._apply_stage2_vlm_start(action_batch)
            # The predictor, terminator, and Stage-2 VLM consume the original
            # simulator views. Only the VSA current-image route receives the
            # deterministic selected-focus image used by Stage-1 training.
            self._apply_foveated_vision(action_batch)
            if self._requires_focus_uv_condition:
                action_batch[SKILL_FOCUS_UV] = torch.as_tensor(
                    np.stack(self._current_focus_uvs(batch_size)),
                    device=device,
                    dtype=torch.float32,
                )
                action_batch[SKILL_FOCUS_VALID] = torch.tensor(
                    self._current_focus_valids(batch_size), device=device, dtype=torch.bool,
                )
            if self._requires_end_pose_condition or self._requires_end_xyz_condition:
                action_batch[SKILL_END_STATE] = torch.as_tensor(
                    np.stack(self._current_end_poses(batch_size)),
                    device=device, dtype=torch.float32,
                )
                if self._requires_end_xyz_condition:
                    action_batch[SKILL_END_XYZ] = action_batch[SKILL_END_STATE][:, :3]
                if self.expert_xyz_source == "gt":
                    action_batch[SKILL_EXPERT_XYZ_OVERRIDE] = action_batch[
                        SKILL_END_STATE
                    ][:, :3]
            if self._requires_skill_start_condition:
                if RAW_STATE not in batch:
                    raise ValueError(
                        "Arch16/Arch17 need the preserved raw (grounded) proprio to latch the "
                        f"skill-start xyz; missing batch[{RAW_STATE!r}]."
                    )
                raw_state = batch[RAW_STATE].detach().to(device=device, dtype=torch.float32)
                # A skill activates in the same call that plans its first chunk, so the first
                # planning observation after _start_skill is the skill-start proprio. It then
                # stays fixed until the next skill, exactly like the dataset's per-skill start.
                for batch_index in range(batch_size):
                    if self._skill_start_states[batch_index] is None:
                        clean_start = raw_state[batch_index].clone()
                        perturbed_start = self._apply_goal_noise(
                            clean_start,
                            target="start",
                            batch_index=batch_index,
                            skill_order=self._skill_order[batch_index],
                        )
                        self._skill_start_states[batch_index] = perturbed_start
                        active = self._active_trace[batch_index]
                        if active is not None:
                            self._trace[active]["skill_start_xyz"] = (
                                perturbed_start[:3].cpu().tolist()
                            )
                            if self._goal_noise.applies_to("start"):
                                self._trace[active]["skill_start_xyz_clean"] = (
                                    clean_start[:3].cpu().tolist()
                                )
                                self._trace[active]["goal_noise_start_xyz_m"] = (
                                    self._goal_noise.noise_xyz(
                                        target="start",
                                        batch_index=batch_index,
                                        skill_order=self._skill_order[batch_index],
                                    ).tolist()
                                )
                action_batch[SKILL_START_STATE] = torch.stack(
                    [self._skill_start_states[index] for index in range(batch_size)]
                )
            if getattr(self.policy.config, "vlm_termination_start_proprio", False):
                # The transition observation is latched before the new skill's
                # first action. Replanning cannot reset this private Term input.
                for index in range(batch_size):
                    if self._terminator_normalized_start_states[index] is None:
                        self._terminator_normalized_start_states[index] = batch[OBS_STATE][index].detach().clone()
                action_batch["skill_start_state_normalized"] = torch.stack(self._terminator_normalized_start_states)
            if getattr(self.policy.config, "dual_uses_start_proprio", False):
                # Latch normalized state only: no start-image encoding or storage.
                # _start_skill resets this cache even when consecutive tokens match.
                for index in range(batch_size):
                    if self._start_vision_inputs[index] is None:
                        self._start_vision_inputs[index] = {
                            OBS_STATE: batch[OBS_STATE][index].detach().clone(),
                        }
                action_batch["skill_start_state_normalized"] = torch.stack([
                    item[OBS_STATE] for item in self._start_vision_inputs
                ])
            elif (getattr(self.policy.config, "architecture_label", "") in START_VISION_ARCH_LABELS
                    and not getattr(self.policy.config, "uses_uniform_pi05_vanila_expert", False)
                    and (not getattr(self.policy.config, "uses_current_bspline_vision", False)
                         or getattr(self.policy.config, "uses_start_predicted_expert_xyz", False))):
                # Snapshot the actual activation observation, not a GT demo
                # frame. Hold it until the next occurrence (even for equal codes).
                for index in range(batch_size):
                    if self._start_vision_inputs[index] is None:
                        self._start_vision_inputs[index] = {
                            key: batch[key][index].detach().clone()
                            for key in (CURRENT_IMAGE, CURRENT_WRIST, OBS_STATE)
                        }
                for target, source in (
                    ("skill_start_image", CURRENT_IMAGE),
                    ("skill_start_wrist_image", CURRENT_WRIST),
                    ("skill_start_state_normalized", OBS_STATE),
                ):
                    action_batch[target] = torch.stack([
                        item[source] for item in self._start_vision_inputs
                    ])
                action_batch["skill_start_cache_id"] = torch.as_tensor(
                    self._skill_order, device=device, dtype=torch.long,
                )
            if getattr(self.policy.config, "uses_bspline_preskill_memory", False):
                from lerobot.policies.skillVLA import preskill_plan as memory

                templates = {
                    memory.IMAGE: action_batch[CURRENT_IMAGE], memory.WRIST_IMAGE: action_batch[CURRENT_WRIST],
                    memory.STATE_NORMALIZED: batch[OBS_STATE], memory.START_STATE: action_batch[SKILL_START_STATE],
                    memory.END_STATE: (
                        torch.zeros_like(batch[RAW_STATE])
                        if getattr(self.policy.config, "uses_top_uv_goal", False)
                        else action_batch.get(
                            SKILL_END_STATE, torch.zeros_like(batch[RAW_STATE])
                        )
                    ),
                    memory.CODE: codes,
                }
                if getattr(self.policy.config, "uses_top_uv_goal", False):
                    templates[memory.FOCUS_UV] = action_batch[SKILL_FOCUS_UV]
                    templates[memory.FOCUS_VALID] = action_batch[SKILL_FOCUS_VALID]
                for key, template in templates.items():
                    action_batch[key] = torch.stack([
                        torch.zeros_like(template[index]) if item is None else item[key]
                        for index, item in enumerate(self._preskill_inputs)
                    ])
                action_batch[memory.VALID] = torch.tensor(
                    [item is not None for item in self._preskill_inputs], device=device,
                )
                action_batch[memory.CACHE_ID] = torch.tensor(self._skill_order, device=device)
            if self._capture_vsa_top_inputs:
                self._active_vsa_top_input = _image_batch_to_video_rgb(
                    action_batch[CURRENT_IMAGE]
                )
                if not self._uses_vsa_top_view:
                    self._active_vsa_top_input = np.zeros_like(
                        self._active_vsa_top_input
                    )
                self._active_vsa_wrist_input = _image_batch_to_video_rgb(
                    action_batch[CURRENT_WRIST]
                )
            if getattr(self.policy, "name", None) == "skill_vla_stage2":
                action_batch[STAGE2_VLM_CACHE_ID] = torch.as_tensor(
                    self._skill_order, dtype=torch.long, device=device
                )
            self._apply_oracle_mode_latent(action_batch, device)
            from lerobot.policies.skill_expert.bottleneck_video import capture_bottleneck, decode_auxiliaries
            reuse_observation = getattr(self.policy, "reuse_observation_for_visualization", None)
            visualization_scope = (
                reuse_observation(action_batch)
                if callable(reuse_observation) and getattr(self, "_capture_diagnostic_fullskill", False)
                else nullcontext()
            )
            with visualization_scope:
                with capture_bottleneck(getattr(self.policy, "model", None), self._capture_vsa_top_inputs) as aux:
                    chunk = self.policy.predict_action_chunk(action_batch)
                if getattr(self, "gripper_signal_enabled", False):
                    self._pending_gripper_chunks.append({
                        "start_step": int(self._episode_step), "actions": chunk.detach().clone(),
                    })
                if aux is not None:
                    decoded = decode_auxiliaries(aux["outputs"], self.policy.config, self.get_grounding_offset())
                    crop = getattr(self.policy, "_vsa_top_crop", None)
                    if crop is not None:
                        from lerobot.policies.skill_expert.vsa_top_crop import map_uv

                        # Videos display the original camera. XYZ and wrist boxes
                        # already use that convention; restore only Top UV boxes.
                        for values in decoded.values():
                            if "top_patch_box_uv" in values:
                                boxes = values["top_patch_box_uv"]
                                values["top_patch_box_uv"] = map_uv(
                                    crop, torch.as_tensor(boxes).reshape(len(boxes), 2, 2), inverse=True,
                                ).numpy().reshape(boxes.shape)
                    for batch_index, trace_index in enumerate(self._active_trace):
                        if trace_index is None:
                            continue
                        point = {"episode_timestep": int(self._episode_step), "towers": {}}
                        for tower, values in decoded.items():
                            point["towers"][tower] = {
                                name: value[batch_index].tolist() for name, value in values.items()
                                if batch_index < len(value)
                            }
                        if point["towers"]:
                            self._trace[trace_index].setdefault("bottleneck_points", []).append(point)
                self._record_video_goals(action_batch)
                if getattr(self, "capture_fullskill_video", False):
                    self._record_fullskill_video(action_batch)
            if getattr(self, "capture_motion_plans", False):
                self._capture_motion_plan(action_batch, chunk)
            self._record_mode_latents()
            self._action_queue.extend(
                chunk[:, : self.n_action_steps].transpose(0, 1)
            )
        if self._capture_vsa_top_inputs:
            if (
                self._active_vsa_top_input is None
                or self._active_vsa_wrist_input is None
            ):
                raise RuntimeError(
                    "VSA input capture was enabled before an action chunk "
                    "provided its top and wrist camera inputs."
                )
            # The VSA is invoked only at replanning boundaries. While queued
            # actions execute, repeat the last frame because it remains the
            # actual visual condition for the active chunk.
            self._vsa_top_input_frames.append(self._active_vsa_top_input)
            self._vsa_wrist_input_frames.append(self._active_vsa_wrist_input)
        raw_state = batch.get(RAW_STATE)
        if raw_state is not None and raw_state.ndim == 2 and raw_state.shape[1] >= 6:
            self._eef_pose_log.append(
                raw_state[:, :6].detach().to(dtype=torch.float32).cpu().numpy()
            )
        if getattr(self.policy.config, "uses_bspline_preskill_memory", False):
            from lerobot.policies.skillVLA import preskill_plan as memory

            observed = dict(batch)
            self._apply_foveated_vision(observed)
            codes = self._current_codes(batch_size, device)
            uses_top_uv_goal = bool(
                getattr(self.policy.config, "uses_top_uv_goal", False)
            )
            endpoints = (
                torch.zeros_like(batch[RAW_STATE])
                if uses_top_uv_goal
                else torch.as_tensor(
                    np.stack(self._current_end_poses(batch_size)), device=device
                )
            )
            if self.expert_xyz_source == "gt":
                gt_end_xyz = torch.as_tensor(
                    np.stack(self._current_end_poses(batch_size)), device=device
                )
                endpoints[:, :3] = gt_end_xyz[:, :3]
            if (
                self.expert_xyz_source == "predicted"
                and getattr(self.policy.config, "uses_start_predicted_expert_xyz", False)
            ):
                # A previous skill's plan must retain THAT skill's start-head
                # goal, never a GT endpoint, zero placeholder or new prediction.
                endpoints[:, :3] = self.policy.get_inference_goal_xyz().to(device)
            previous_uv = self._current_focus_uvs(batch_size) if getattr(self.policy.config, "uses_top_uv_goal", False) else None
            previous_uv_valid = self._current_focus_valids(batch_size) if previous_uv is not None else None
            for index in range(batch_size):
                self._preskill_last_observations[index] = {
                    memory.IMAGE: observed[CURRENT_IMAGE][index].detach().clone(),
                    memory.WRIST_IMAGE: observed[CURRENT_WRIST][index].detach().clone(),
                    memory.STATE_NORMALIZED: batch[OBS_STATE][index].detach().clone(),
                    memory.START_STATE: self._skill_start_states[index].detach().clone(),
                    memory.END_STATE: endpoints[index].detach().clone(),
                    memory.CODE: codes[index].detach().clone(),
                }
                if previous_uv is not None:
                    self._preskill_last_observations[index][memory.FOCUS_UV] = torch.as_tensor(
                        previous_uv[index], device=device, dtype=torch.float32,
                    ).clone()
                    self._preskill_last_observations[index][memory.FOCUS_VALID] = torch.tensor(
                        previous_uv_valid[index], device=device, dtype=torch.bool,
                    )
        self._episode_step += 1
        return self._action_queue.popleft()

    def get_skill_trace(self) -> list[dict]:
        return self._trace

    def get_predictor_diagnostics(self) -> list[dict]:
        """Return JSON-safe per-episode predictor/replan diagnostics."""
        if not self.predictor_diagnostics:
            return []
        source = self._sequences if self.skill_source == "gt" else self._references
        if source is None:
            return []
        keep = {
            "skill_index",
            "episode_timestep",
            "gt_skill_code",
            "predicted_skill_code",
            "predicted_skill_correct",
            "actual_replan_timestep",
            "gt_boundary_timestep",
            "replan_timing_error_steps",
            "gt_end_xyz",
            "predictor_gt_skill_conditioned_xyz_prediction",
            "predictor_gt_skill_conditioned_xyz_error_m",
            "predictor_gt_skill_conditioned_xyz_l2_m",
            "predictor_gt_skill_conditioned_xyz_mae_m",
            "predictor_pred_skill_conditioned_xyz_prediction",
            "predictor_pred_skill_conditioned_xyz_error_m",
            "predictor_pred_skill_conditioned_xyz_l2_m",
            "predictor_pred_skill_conditioned_xyz_mae_m",
        }
        result = []
        for batch_index, sequence in enumerate(source):
            records = sorted(
                (
                    record
                    for record in self._trace
                    if int(record.get("batch_index", -1)) == batch_index
                    and record.get("predictor_diagnostics")
                ),
                key=lambda record: int(record.get("skill_index", -1)),
            )
            replans = [
                {key: record[key] for key in keep if key in record}
                for record in records
            ]
            labeled = [
                record
                for record in records
                if record.get("predicted_skill_correct") is not None
            ]
            expected_indices = list(range(len(sequence)))
            observed_indices = [
                int(record.get("skill_index", -1)) for record in records
            ]
            all_observed_correct = bool(labeled) and all(
                bool(record["predicted_skill_correct"]) for record in labeled
            )
            all_reference_correct = (
                observed_indices == expected_indices
                and len(labeled) == len(sequence)
                and all_observed_correct
            )
            result.append(
                {
                    "batch_index": batch_index,
                    "num_reference_skills": len(sequence),
                    "num_replans": len(records),
                    "num_labeled_replans": len(labeled),
                    "num_correct_skills": sum(
                        bool(record["predicted_skill_correct"])
                        for record in labeled
                    ),
                    "all_observed_skills_correct": all_observed_correct,
                    "all_skills_correct": all_reference_correct,
                    "all_reference_skills_correct": all_reference_correct,
                    "replans": replans,
                }
            )
        return result

    def get_eef_pose_log(self) -> np.ndarray:
        """``[steps, envs, 6]`` raw grounded EEF poses, one row per environment step."""
        if not self._eef_pose_log:
            return np.zeros((0, 0, 6), dtype=np.float32)
        return np.stack(self._eef_pose_log)

    def get_grounding_offset(self) -> np.ndarray | None:
        """The episode-start xyz this run subtracted, or None when the run is ungrounded.

        A world-fixed camera needs it added back before a goal can be projected; the wrist camera
        does not, because it moves with the body the goal is measured against.
        """
        preprocessor = getattr(self, "_runtime_preprocessor", None)
        for step in getattr(preprocessor, "steps", []) or []:
            reference = getattr(step, "_reference_xyz", None)
            if reference is not None:
                return reference.detach().to(dtype=torch.float32).cpu().numpy()
        return None

    def get_episode_done(self) -> list[bool]:
        """Return final-skill completion flags for the current batch."""
        return list(self._episode_done)

    def get_final_skill_failure_timeout(self) -> list[bool]:
        """Leave failure termination to the shared rollout's environment horizon."""
        return [False] * len(self._episode_done)

    def get_skill_end_fired(self) -> list[bool]:
        """Return terminator/GT-boundary events detected on the current observation."""
        return list(self._skill_end_fired)

    def get_progress_threshold(self) -> float | None:
        """Expose progress rendering only for terminators trained with that head."""
        if (
            self.advance_mode == "gt"
            or self.terminator is None
            or bool(getattr(self.terminator, "termination_only", False))
        ):
            return None
        return self.progress_threshold

    def get_end_threshold(self) -> float:
        return self.end_threshold

    def get_gt_timeline(self) -> dict[int, list[dict]]:
        if self.skill_source != "gt" and self._references_synthetic:
            return {}
        sequences = self._sequences if self.skill_source == "gt" else self._references
        lengths = self._gt_lengths if self.skill_source == "gt" else self._reference_lengths
        if sequences is None or lengths is None:
            return {}
        return {
            batch_index: [
                {"token": int(code), "length": int(length)}
                for code, length in zip(
                    sequences[batch_index], lengths[batch_index], strict=True
                )
            ]
            for batch_index in range(len(sequences))
        }

    def get_optim_params(self):
        return self.policy.get_optim_params()

    def forward(self, batch, *args, **kwargs):
        return self.policy.forward(batch, *args, **kwargs)

    def predict_action_chunk(self, batch, **kwargs):
        return self.policy.predict_action_chunk(batch, **kwargs)

    def pop_gripper_action_chunks(self) -> list[dict]:
        chunks, self._pending_gripper_chunks = self._pending_gripper_chunks, []
        return chunks


def _repeat_to_length(sequences: list, count: int) -> list:
    return list(islice(cycle(sequences), count)) if sequences else []


def _needs_gt_end_state(spec: dict) -> bool:
    """Load goals for either consumer, without making them VSA inputs."""
    needs_goal = bool(
        spec.get("needs_end_pose")
        or spec.get("terminator_needs_goal_xyz")
        or spec.get("expert_xyz_source") == "gt"
    )
    return needs_goal and (
        spec.get("pose_source") == "gt"
        or bool(spec.get("predictor_diagnostics", False))
    )


def _needs_predictor_end_state(spec: dict) -> bool:
    """UV-only policies need no XYZ head unless a consumer/diagnostic uses it."""
    return bool(spec.get("predictor_diagnostics", False)) or (
        spec.get("pose_source") == "predictor"
        and bool(
            spec.get("needs_end_pose")
            or spec.get("terminator_needs_goal_xyz")
            or spec.get("expert_xyz_source") == "gt"
        )
    )


def _language_oracle_maps(
    envs: dict,
    specs: list[dict],
    task_descriptions: dict[int, str],
    n_episodes: int,
) -> list[dict]:
    per_model = [
        map_sequences_to_tasks(
            task_descriptions,
            load_sequences_by_language(
                spec["skill_dataset_dir"],
                **({"include_end_state": True} if _needs_gt_end_state(spec) else {}),
                **({"episode_ids": spec["gt_reference_episode_ids"]}
                   if spec.get("gt_reference_episode_ids") else {}),
            ),
        )
        for spec in specs
    ]
    for spec in specs:
        if spec.get("allow_unaligned_gt"):
            log.warning(
                "[%s] random environment resets; GT skill/UV templates from episodes %s "
                "are references, not matched simulator states.",
                spec["label"], spec.get("gt_reference_episode_ids") or "dataset order",
            )
    # Every panel that reads its skill from the predictor and its boundary from the
    # terminator ignores the GT sequence, so a suite with no GT coverage can still be
    # evaluated on a synthetic placeholder instead of losing the task outright.
    gt_optional = all(
        _normalize_skill_source(spec["skill_source"]) != "gt"
        and _normalize_advance_mode(spec["advance_mode"]) != "gt"
        for spec in specs
    )
    maps = [dict() for _ in specs]
    for task_group, group in envs.items():
        for task_id in list(group):
            sequences = [model.get(int(task_id), []) for model in per_model]
            if not all(sequences):
                if not gt_optional:
                    log.warning("task_id=%s is absent from at least one model dataset; dropping it.", task_id)
                    entry = group.pop(task_id)
                    if hasattr(entry, "close"):
                        entry.close()
                    continue
                log.warning(
                    "task_id=%s has no GT skills; evaluating it on predictor/terminator only.",
                    task_id,
                )
                sequences = [
                    model_sequences or [[dict(_SYNTHETIC_SKILL)]]
                    for model_sequences in sequences
                ]
            for index, model_sequences in enumerate(sequences):
                maps[index][(task_group, int(task_id))] = _repeat_to_length(
                    model_sequences, n_episodes
                )
    return maps


def _episode_exact_oracle_maps(
    envs: dict,
    specs: list[dict],
    suite_name: str,
    n_episodes: int,
    init_state_arrays: dict[tuple[str, int], np.ndarray],
    n_action_steps: int = 0,
    repeat: bool = False,
    broadcast_single_episode: bool = False,
) -> list[dict]:
    episode_data = []
    loaded: dict[tuple[object, ...], dict] = {}
    for spec in specs:
        oracle_skill = (
            _normalize_skill_source(spec.get("skill_source", "gt")) == "oracle"
        )
        action_chunk_size = (
            int(spec.get("chunk_size", 10))
            if spec.get("latent_source") == "oracle" or oracle_skill
            else 0
        )
        oracle_action_target = (
            "full_skill"
            if oracle_skill
            else str(spec.get("oracle_latent_target", "start_chunk"))
        )
        action_chunk_stride = (
            int(n_action_steps or spec.get("n_action_steps", action_chunk_size))
            if oracle_action_target == "per_chunk"
            else 0
        )
        key = (
            str(spec["skill_dataset_dir"]),
            str(spec["eval_init_states_path"]),
            action_chunk_size,
            oracle_action_target,
            action_chunk_stride,
            _needs_gt_end_state(spec),
            bool(spec.get("predictor_diagnostics", False)),
        )
        if key not in loaded:
            kwargs = (
                {
                    "action_chunk_size": action_chunk_size,
                    "action_chunk_stride": action_chunk_stride,
                    "oracle_latent_target": oracle_action_target,
                }
                if action_chunk_size > 0
                else {}
            )
            if _needs_gt_end_state(spec):
                kwargs["include_end_state"] = True
            loaded[key] = load_episode_exact_data(
                spec["skill_dataset_dir"],
                spec["eval_init_states_path"],
                suite_name,
                **kwargs,
            )
        episode_data.append(loaded[key])
    maps = [dict() for _ in specs]
    for task_group, group in envs.items():
        for task_id in list(group):
            indexed = [
                {record["episode_index"]: record for record in data.get(int(task_id), [])}
                for data in episode_data
            ]
            common = (
                sorted(set.intersection(*(set(model) for model in indexed)))
                if all(indexed)
                else []
            )
            if broadcast_single_episode and common:
                template_episode = common[0]
                log.info(
                    "task_id=%s: broadcasting exact episode %d GT skills/end poses "
                    "over %d standard LIBERO init states.",
                    task_id,
                    template_episode,
                    n_episodes,
                )
                for index, model in enumerate(indexed):
                    maps[index][(task_group, int(task_id))] = [
                        model[template_episode]["skills"] for _ in range(n_episodes)
                    ]
                # Deliberately do not populate init_state_arrays: the environment
                # keeps its normal init-state sequence while every rollout reuses
                # the selected task-level GT template.
                continue
            if repeat and 0 < len(common) < n_episodes:
                # Same scene and GT skills again; policy noise still differs per rollout.
                log.info(
                    "task_id=%s: cycling %d exact episode(s) over %d rollouts.",
                    task_id,
                    len(common),
                    n_episodes,
                )
                common = [common[index % len(common)] for index in range(n_episodes)]
            if len(common) < n_episodes:
                log.warning(
                    "task_id=%s has %d shared exact episodes; dropping it.",
                    task_id,
                    len(common),
                )
                entry = group.pop(task_id)
                if hasattr(entry, "close"):
                    entry.close()
                continue
            common = common[:n_episodes]
            if suite_name == 'Coffee_D0':
                init_states = np.asarray([
                    {'state': indexed[0][episode]['init_state'],
                     'model_xml': indexed[0][episode]['model_xml']}
                    for episode in common
                ], dtype=object)
            else:
                init_states = np.stack(
                    [indexed[0][episode]["init_state"] for episode in common]
                ).astype(np.float64)
            # Applied by the lazy env factory when this task's env is created.
            init_state_arrays[(task_group, int(task_id))] = init_states
            for index, model in enumerate(indexed):
                maps[index][(task_group, int(task_id))] = [
                    model[episode]["skills"] for episode in common
                ]
    return maps


def _reset_init_state_ids(envs: dict) -> None:
    for group in envs.values():
        for vector_env in group.values():
            for sub_env in getattr(vector_env, "envs", []):
                base = sub_env.unwrapped
                base.init_state_id = base.episode_index


def _lazy_env_factory(
    cfg,
    suite_name: str,
    task_id: int,
    init_state_arrays: dict[tuple[str, int], np.ndarray],
    init_model_body_poses: dict | None = None,
):
    def build():
        env_cfg = copy.deepcopy(cfg.env)
        env_cfg.task = suite_name
        env_cfg.task_ids = [task_id]
        vec = make_env(
            env_cfg,
            n_envs=cfg.eval.batch_size,
            use_async_envs=cfg.eval.use_async_envs,
            trust_remote_code=cfg.trust_remote_code,
        )[suite_name][task_id]
        init_states = init_state_arrays.get((suite_name, int(task_id)))
        sub_envs = getattr(vec, "envs", None)
        if init_states is not None and sub_envs is None:
            raise RuntimeError("Episode-exact eval requires SyncVectorEnv.")
        for sub_env in sub_envs or []:
            base = sub_env.unwrapped
            if init_states is not None:
                base.init_states = True
                base._init_states = init_states
                if init_model_body_poses is not None:
                    base._init_model_body_poses = init_model_body_poses.get((suite_name, int(task_id)))
            base.init_state_id = base.episode_index
        return vec

    return build


def _make_lazy_envs(
    cfg, init_state_arrays: dict[tuple[str, int], np.ndarray], init_model_body_poses: dict | None = None
) -> dict[str, dict[int, object]]:
    """Build {suite: {task_id: env_factory}} without instantiating simulators.

    Every LIBERO env keeps an EGL render context on the GPU, so instantiating a
    multi-task chunk upfront stacks batch_size contexts per task next to the
    policy weights and can OOM. eval_policy_all calls each factory right before
    its task runs and closes the env right after, so only one task's contexts
    are resident at a time. init_state_arrays is filled by the episode-exact
    oracle stage before any factory runs and is read at env-creation time.
    """
    if cfg.env.type == "mimicgen":
        if init_model_body_poses is not None:
            raise ValueError("MimicGen exact resets require a Coffee episode map, not a LIBERO bank")
        return {cfg.env.task: {0: _lazy_env_factory(cfg, cfg.env.task, 0, init_state_arrays, None)}}
    from lerobot.envs.libero import _get_suite, _select_task_ids

    suite_names = [s.strip() for s in str(cfg.env.task).split(",") if s.strip()]
    envs: dict[str, dict[int, object]] = {}
    for suite_name in suite_names:
        total = len(_get_suite(suite_name).tasks)
        for tid in _select_task_ids(total, cfg.env.task_ids):
            envs.setdefault(suite_name, {})[tid] = _lazy_env_factory(
                cfg, suite_name, tid, init_state_arrays, init_model_body_poses
            )
    return envs


def _shared_bank_maps(envs, specs, n_episodes, init_state_arrays, init_model_body_poses):
    """Restore a pi05 scene bank; synthetic references carry NO demo GT input."""
    from lerobot.envs.libero import _get_suite
    from lerobot.utils.initial_state_bank import load_bank, require_predictor_only

    require_predictor_only(specs)
    identity = specs[0]["initial_state_bank"]
    if any(spec.get("initial_state_bank") != identity for spec in specs):
        raise ValueError("Every panel must use the same initial_state_bank")
    scenes = load_bank(identity)
    maps = [{} for _ in specs]
    for suite_name, tasks in envs.items():
        if suite_name != identity["suite"]:
            raise ValueError("initial_state_bank task suite does not match the evaluation")
        suite = _get_suite(suite_name)
        for task_id in tasks:
            rows = scenes.get(str(suite.get_task(int(task_id)).name), [])[:n_episodes]
            if len(rows) != n_episodes:
                raise ValueError(f"initial_state_bank missing requested task {task_id} episodes")
            key = (suite_name, int(task_id))
            init_state_arrays[key] = np.stack([row["state"] for row in rows])
            init_model_body_poses[key] = [row["model_body_poses"] for row in rows]
            for mapping in maps:
                mapping[key] = [[dict(_SYNTHETIC_SKILL)] for _ in range(n_episodes)]
    log.info("Shared pi05 initial-state bank: %s (sha256=%s)", identity["path"], identity["sha256"])
    return maps


def _policy_config(spec: dict, base, device: torch.device):
    config = PreTrainedConfig.from_pretrained(spec["policy_path"])
    if getattr(config, "type", getattr(config, "model_type", "")) == "skill_vla_stage2":
        expected_stage2_mode = str(
            spec.get("stage2_mode", "likelihood")
        ).strip().lower()
        loaded_stage2_mode = str(
            getattr(config, "stage2_mode", "likelihood")
        ).strip().lower()
        if loaded_stage2_mode != expected_stage2_mode:
            raise RuntimeError(
                "Checkpoint contract changed while starting evaluation: "
                f"stage2_mode resolved={expected_stage2_mode}, "
                f"loaded={loaded_stage2_mode} at {spec['policy_path']}"
            )
        expected_noise_mode = str(
            spec.get("dsbc_noise_output_mode", "shared")
        ).strip().lower()
        loaded_noise_mode = str(
            getattr(config, "dsbc_noise_output_mode", "shared")
        ).strip().lower()
        if loaded_noise_mode != expected_noise_mode:
            raise RuntimeError(
                "Checkpoint contract changed while starting evaluation: "
                f"dsbc_noise_output_mode resolved={expected_noise_mode}, "
                f"loaded={loaded_noise_mode} at {spec['policy_path']}"
            )
        for field, default in (
            ("dsbc_frs_num_steps", 10),
            ("dsbc_anchor_seed", 0),
            ("dsbc_latent_timesteps", 2),
        ):
            expected = int(spec.get(field, default))
            loaded = int(getattr(config, field, default))
            if loaded != expected:
                raise RuntimeError(
                    "Checkpoint contract changed while starting evaluation: "
                    f"{field} resolved={expected}, loaded={loaded} "
                    f"at {spec['policy_path']}"
                )
        for field, default in (
            ("dsbc_reader", "final"),
            ("dsbc_noise_vlm_tokens", "none"),
            ("dsbc_latent_predictor_enabled", False),
            ("dsbc_latent_predictor_mode", "skill_start"),
            ("dsbc_latent_predictor_vlm_tokens", "image_language"),
            ("dsbc_latent_predictor_lora", False),
            ("dsbc_latent_supervision", "main_chunk"),
            ("dsbc_latent_loss_weight", 1.0),
        ):
            expected = spec.get(field, default)
            loaded = getattr(config, field, default)
            if loaded != expected:
                raise RuntimeError(
                    "Checkpoint contract changed while starting evaluation: "
                    f"{field} resolved={expected!r}, loaded={loaded!r} "
                    f"at {spec['policy_path']}"
                )
    architecture = str(spec.get("architecture", COND_GEMMA_ARCHITECTURE))
    architecture_label = str(spec.get("architecture_label", ""))
    loaded_architecture = str(getattr(config, "architecture", ""))
    loaded_architecture_label = str(getattr(config, "architecture_label", ""))
    loaded_revision = str(getattr(config, "architecture_revision", ""))
    loaded_vision_mode = str(getattr(config, "vision_conditioning_mode", ""))
    loaded_visual_bridge_last_n = int(
        getattr(config, "visual_bridge_last_n_layers", 1)
    )
    expected_vision_mode = str(
        spec.get("vision_conditioning_mode", loaded_vision_mode)
    )
    expected_revision = str(
        spec.get("architecture_revision", COND_GEMMA_ARCHITECTURE_REVISION)
    )
    expected_route = normalize_conditioning_route(
        spec.get("conditioning_route", "state_cond")
    )
    loaded_route = normalize_conditioning_route(
        getattr(config, "conditioning_route", "state_cond")
    )
    expected_visual_bridge_last_n = int(
        spec.get("visual_bridge_last_n_layers", loaded_visual_bridge_last_n)
    )
    mismatches = []
    is_arch1 = architecture_label == "arch1" or architecture_label.startswith("arch1_")
    is_arch2 = architecture_label == "arch2" or architecture_label.startswith("arch2_")  # not Arch20
    is_arch3 = architecture_label.startswith("arch3")
    is_arch4 = architecture_label.startswith("arch4")
    is_arch5 = architecture_label.startswith("arch5")
    is_arch6 = architecture_label.startswith("arch6")
    is_arch7 = architecture_label.startswith("arch7")
    is_arch8_1 = architecture_label.startswith("arch8_1")
    is_arch8_2 = architecture_label.startswith("arch8_2")
    is_arch9_1 = architecture_label.startswith("arch9_1")
    is_arch9_2 = architecture_label.startswith("arch9_2")
    is_arch10_1 = architecture_label.startswith("arch10_1")
    is_arch10_2 = architecture_label.startswith("arch10_2")
    is_arch11_1 = architecture_label.startswith("arch11_1")
    is_arch11_2 = architecture_label.startswith("arch11_2")
    is_arch12_1 = architecture_label.startswith("arch12_1")
    is_arch12_2 = architecture_label.startswith("arch12_2")
    is_arch18 = architecture_label.startswith("arch18")
    is_arch17 = architecture_label.startswith("arch17")
    is_arch16 = architecture_label.startswith("arch16")
    # The _align labels keep the Arch16/17/18 inference contract; only the revision differs.
    is_align = architecture_label.startswith(("arch16_align", "arch17_align", "arch18_align"))
    is_goal_norm = architecture_label.startswith("arch18_align_norm")
    is_lit = architecture_label in {
        "wristonly_lit_1", "both_lit_1", "wristonly_lit_2",
        "both_lit_2", "wristonly_lit_3", "both_lit_3",
        "wristonly_lit_4", "both_lit_4", "both_lit_4_dedicated", "wristonly_lit_5", "both_lit_5", "both_lit_6", "both_lit_7",
    }
    is_skill_only_align = architecture_label in {
        "wristonly_1", "wristonly_2", "both_1", "both_2",
    }
    is_residual = architecture_label in RESIDUAL_PATCH_ARCH_LABELS
    is_direct = architecture_label in DIRECT_PATCH_ARCH_LABELS
    is_both_start_end_align = architecture_label in {"both_3", "both_4", "both_5", "fullskill_1", "fullskill_2", *START_VISION_ARCH_LABELS} or is_residual or is_direct
    is_arch20 = architecture_label.startswith("arch20")
    is_arch19 = architecture_label.startswith("arch19")
    is_arch15 = architecture_label.startswith("arch15")
    is_arch14 = architecture_label.startswith(("arch14", "arch15", "arch19"))
    is_arch13 = architecture_label.startswith(("arch13", "arch14", "arch15", "arch19", "arch20"))
    is_layerwise = is_arch3 or is_arch4 or is_arch5 or is_arch6 or is_arch7 or is_arch8_1 or is_arch8_2 or is_arch9_1 or is_arch9_2 or is_arch10_1 or is_arch10_2 or is_arch11_1 or is_arch11_2 or is_arch12_1 or is_arch12_2 or is_arch13 or is_arch16 or is_arch17 or is_arch18 or is_skill_only_align or is_both_start_end_align or is_lit
    is_visual_bottleneck = is_arch1 or is_arch2
    contract_architecture = (
        LAYERWISE_COND_BOTTLENECK_ARCHITECTURE
        if is_layerwise
        else (
            FIXED_VISUAL_BOTTLENECK_ARCHITECTURE
            if is_visual_bottleneck
            else COND_GEMMA_ARCHITECTURE
        )
    )
    contract_revisions = (
        # Match the submission resolver and SkillExpertConfig. Keep the saved
        # revision unchanged: legacy Vanilla still uses its start-image path.
        (VANILA_REVISIONS[architecture_label], VANILA_LEGACY_REVISIONS.get(architecture_label, VANILA_REVISIONS[architecture_label])) if architecture_label in VANILA_REVISIONS else
        (BSPLINE_REVISIONS[architecture_label], BSPLINE_LEGACY_REVISIONS.get(architecture_label, BSPLINE_REVISIONS[architecture_label])) if architecture_label in BSPLINE_REVISIONS else
        (DIRECT_PATCH_REVISION,) if is_direct else
        (RESIDUAL_PATCH_REVISION,) if is_residual else
        (FULLSKILL_1_REVISION,) if architecture_label == "fullskill_1" else
        (FULLSKILL_2_REVISION,) if architecture_label == "fullskill_2" else
        (FULLSKILL_VIS_REVISIONS[architecture_label], FULLSKILL_VIS_LEGACY_REVISIONS.get(architecture_label, FULLSKILL_VIS_REVISIONS[architecture_label]), FULLSKILL_VIS_SPLIT_REVISIONS.get(architecture_label, FULLSKILL_VIS_REVISIONS[architecture_label])) if architecture_label in FULLSKILL_VIS_REVISIONS else
        (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_ALIGN_REVISION,) if architecture_label == "wristonly_1" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_ALIGN_REVISION,) if architecture_label == "both_1" else
        (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,) if architecture_label == "wristonly_2" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,) if architecture_label == "both_2" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,) if architecture_label == "both_3" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_GOAL_FREE_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,) if architecture_label == "both_4" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,) if architecture_label == "both_5" else
        (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_1_REVISION,) if architecture_label == "wristonly_lit_1" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_1_REVISION,) if architecture_label == "both_lit_1" else
        (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_2_REVISION,) if architecture_label == "wristonly_lit_2" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_2_REVISION,) if architecture_label == "both_lit_2" else
        (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_3_REVISION,) if architecture_label == "wristonly_lit_3" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_3_REVISION,) if architecture_label == "both_lit_3" else
        (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_4_REVISION,) if architecture_label == "wristonly_lit_4" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_REVISION,) if architecture_label == "both_lit_4" else
        (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_5_REVISION,) if architecture_label == "wristonly_lit_5" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_5_REVISION,) if architecture_label == "both_lit_5" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_6_REVISION,) if architecture_label == "both_lit_6" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_7_REVISION,) if architecture_label == "both_lit_7" else
        (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_DEDICATED_REVISION,) if architecture_label == "both_lit_4_dedicated" else
        (LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_REVISION,) if is_arch20 else
        (LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_SKILL_DELTA_REVISION,) if is_arch19 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_NORM_REVISION,) if (is_arch18 and is_goal_norm) else
        (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,) if (is_arch18 and is_align) else
        (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_ALIGN_REVISION,) if (is_arch17 and is_align) else
        (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_ALIGN_REVISION,) if (is_arch16 and is_align) else
        (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_REVISION,) if is_arch18 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_REVISION,) if is_arch17 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_REVISION,) if is_arch16 else
        (LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_END_POSE_REVISION,) if is_arch15 else
        (LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_EXPERT_END_POSE_REVISION,) if is_arch14 else
        (LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_REVISION,) if is_arch13 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_TERMINATION_REVISION,) if is_arch12_2 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_REVISION,) if is_arch12_1 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_TERMINATION_REVISION,) if is_arch11_2 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_REVISION,) if is_arch11_1 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_COND_TERMINATION_REVISION,) if is_arch10_2 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_REVISION,) if is_arch10_1 else
        (
            LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_TERMINATION_REVISION,
            LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_COND_TERMINATION_REVISION,
        ) if is_arch9_2 else
        (LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_REVISION,) if is_arch9_1 else
        (
            LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_TERMINATION_REVISION,
            LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_COND_TERMINATION_REVISION,
        ) if is_arch8_2 else
        (LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_REVISION,) if is_arch8_1 else
        (LAYERWISE_COND_BOTTLENECK_LATENT_XYZ_REVISION,) if is_arch7 else
        (LAYERWISE_COND_BOTTLENECK_LATENT_UV_REVISION,) if is_arch6 else
        (LAYERWISE_COND_BOTTLENECK_UV_REVISION,) if is_arch5 else
        (LAYERWISE_COND_BOTTLENECK_CORE_EXIT_REVISION,) if is_arch4 else
        (LAYERWISE_COND_BOTTLENECK_REVISION,) if is_arch3 else
        (LATE_VISUAL_BOTTLENECK_REVISION,) if is_arch2 else
        (FIXED_VISUAL_BOTTLENECK_REVISION,) if is_arch1 else
        (COND_GEMMA_ARCHITECTURE_REVISION,)
    )
    if architecture != contract_architecture:
        mismatches.append(
            f"resolved architecture={architecture!r}, expected={contract_architecture!r}"
        )
    if loaded_architecture != architecture:
        mismatches.append(
            f"architecture resolved={architecture!r}, loaded={loaded_architecture!r}"
        )
    if loaded_architecture_label != architecture_label:
        mismatches.append(
            f"architecture_label resolved={architecture_label!r}, "
            f"loaded={loaded_architecture_label!r}"
        )
    if expected_revision not in contract_revisions:
        mismatches.append(
            f"resolved revision={expected_revision!r}, expected one of={contract_revisions!r}"
        )
    if loaded_revision != expected_revision:
        mismatches.append(
            f"architecture_revision resolved={expected_revision!r}, "
            f"loaded={loaded_revision!r}"
        )
    if loaded_vision_mode != expected_vision_mode:
        mismatches.append(
            f"vision_conditioning_mode resolved={expected_vision_mode!r}, "
            f"loaded={loaded_vision_mode!r}"
        )
    if loaded_visual_bridge_last_n != expected_visual_bridge_last_n:
        mismatches.append(
            "visual_bridge_last_n_layers resolved="
            f"{expected_visual_bridge_last_n}, loaded={loaded_visual_bridge_last_n}"
        )
    if expected_route != "state_cond" or loaded_route != expected_route:
        mismatches.append(
            f"conditioning_route resolved={expected_route!r}, "
            f"loaded={loaded_route!r}"
        )
    if mismatches:
        raise RuntimeError(
            "Checkpoint is outside the retained Stage-1 architecture contract: "
            + "; ".join(mismatches)
            + f" at {spec['policy_path']}"
        )
    config.architecture = architecture
    config.architecture_label = architecture_label
    config.architecture_revision = expected_revision
    config.vision_conditioning_mode = expected_vision_mode
    config.visual_bridge_last_n_layers = expected_visual_bridge_last_n
    config.conditioning_route = "state_cond"
    config.pretrained_path = Path(spec["policy_path"])
    if getattr(config, "skillvla_backbone", "pi05").startswith("groot_"):
        # Checkpoint paths refer to the training host; remote evaluation uses
        # the same base assets underneath its own project root.
        project = next(p for p in Path(__file__).resolve().parents
                       if (p / "lerobot/src/lerobot").is_dir())
        config.groot_base_path = str(project / "models" / Path(config.groot_base_path).name)
    config.device = str(device)
    config.use_amp = base.use_amp
    config.n_action_steps = base.n_action_steps
    config.compile_model = False
    config.gradient_checkpointing = False
    for field in (
        "fsq_path",
        "dino_model_path",
        "tokenizer_path",
    ):
        setattr(config, field, spec[field])
    # The VSA/cond DINO may intentionally differ from the FSQ terminator DINO.
    # Ignore legacy policy overrides and reconstruct the terminator from FSQ.pt.
    config.terminator_dino_model_path = None
    return config


def _predictor_state_quantiles(checkpoint: str | Path) -> tuple | None:
    """The observation.state quantiles an external predictor was trained against, if it saved them.

    Its state prompt is discretized from these; the policy may normalize with different ones.
    """
    config_path = Path(str(checkpoint or "")) / "policy_preprocessor.json"
    if not config_path.is_file():
        return None
    for step in json.loads(config_path.read_text()).get("steps", []) or []:
        config = step.get("config", {}) if isinstance(step, dict) else {}
        if config.get("state_q01") is not None and config.get("state_q99") is not None:
            return (
                np.asarray(config["state_q01"], dtype=np.float32),
                np.asarray(config["state_q99"], dtype=np.float32),
            )
    return None


def _ensure_skill_runtime_steps(
    preprocessor,
    policy_config,
    *,
    needs_predictor: bool,
    needs_terminator: bool,
    predictor_state_quantiles: tuple | None = None,
    predictor_mode: str | None = None,
    predictor_spatial_target: str = "xyz",
) -> None:
    """Add runtime-only steps absent from predictor/terminator-free checkpoints."""
    from lerobot.policies.skillVLA.processor_skillVLA import (  # noqa: PLC0415
        SkillVLAPrepareStateTokenizerProcessorStep,
        SkillVLAPreserveRawStateProcessorStep,
        SkillVLATerminatorPredictorTokenizerProcessorStep,
        SkillPredictorPreserveStartXYZProcessorStep,
    )
    from lerobot.configs.skill_predictor_modes import predictor_relative_xyz, predictor_uses_proprio
    from lerobot.policies.skill_expert.processor_skill_expert import (  # noqa: PLC0415
        EpisodeStartXYZGroundingProcessorStep,
    )
    from lerobot.processor import (  # noqa: PLC0415
        DeviceProcessorStep,
        NormalizerProcessorStep,
        TokenizerProcessorStep,
    )

    # Joint training saves a second tokenizer for the Terminator's detached
    # Predictor pass.  Its prompt comes from the training-only
    # ``terminator_start_state`` batch field, which does not exist in a rollout.
    # The runtime wrapper predicts the Terminator inputs directly at skill
    # boundaries, so this processor must not run during closed-loop eval.
    steps = [
        step
        for step in preprocessor.steps
        if not isinstance(step, SkillVLATerminatorPredictorTokenizerProcessorStep)
    ]
    proprio_grounding = str(
        getattr(policy_config, "proprio_grounding", "none") or "none"
    ).strip().lower().replace("-", "_")
    grounded_policy_types = {"skill_expert", "skill_vla_stage2"}
    if (
        policy_config.type in grounded_policy_types
        and proprio_grounding == "episode_start_xyz"
    ):
        if not any(
            isinstance(step, EpisodeStartXYZGroundingProcessorStep)
            for step in steps
        ):
            normalizer_index = next(
                (
                    index
                    for index, step in enumerate(steps)
                    if isinstance(step, NormalizerProcessorStep)
                ),
                None,
            )
            if normalizer_index is None:
                raise ValueError(
                    "Cannot add episode-start proprio grounding: saved "
                    "preprocessor has no normalizer step."
                )
            preserve_index = next(
                (
                    index
                    for index, step in enumerate(steps)
                    if isinstance(step, (SkillVLAPreserveRawStateProcessorStep, SkillPredictorPreserveStartXYZProcessorStep))
                ),
                normalizer_index,
            )
            steps.insert(
                min(normalizer_index, preserve_index),
                EpisodeStartXYZGroundingProcessorStep(),
            )
    elif proprio_grounding != "none" and policy_config.type in grounded_policy_types:
        raise ValueError(
            f"Unsupported skill-policy proprio_grounding={proprio_grounding!r}."
        )
    elif proprio_grounding != "none":
        raise ValueError(
            "episode-start proprio grounding is implemented only for "
            "skill_expert and skill_vla_stage2 evaluation; refusing to evaluate "
            f"policy.type={policy_config.type!r} with an ungrounded input."
        )
    architecture_label = str(getattr(policy_config, "architecture_label", ""))
    needs_skill_start = architecture_label.startswith(
        ("arch16", "arch17", "arch18", "arch19")
    ) or architecture_label in {
        "wristonly_lit_1", "both_lit_1", "wristonly_lit_2", "both_lit_2",
        "wristonly_lit_4", "both_lit_4", "both_lit_4_dedicated", "wristonly_lit_5", "both_lit_5", "both_lit_6", "both_lit_7",
        "both_3", "both_4", "both_5", "fullskill_1", "fullskill_2", *START_VISION_ARCH_LABELS,
    }
    if (needs_terminator or needs_skill_start) and not any(
        isinstance(step, SkillVLAPreserveRawStateProcessorStep) for step in steps
    ):
        normalizer_index = next(
            (
                index
                for index, step in enumerate(steps)
                if isinstance(step, NormalizerProcessorStep)
            ),
            None,
        )
        if normalizer_index is None:
            raise ValueError(
                "Cannot add external terminator inputs: saved preprocessor has no "
                "normalizer step."
            )
        steps.insert(normalizer_index, SkillVLAPreserveRawStateProcessorStep())

    if needs_predictor:
        mode = predictor_mode or getattr(policy_config, "skill_predictor_mode", "mode1")
        if predictor_relative_xyz(mode, predictor_spatial_target) and not any(
            isinstance(step, SkillPredictorPreserveStartXYZProcessorStep) for step in steps
        ):
            normalizer_index = next(
                (i for i, step in enumerate(steps) if isinstance(step, NormalizerProcessorStep)), None
            )
            if normalizer_index is None:
                raise ValueError("Mode3 runtime needs a pre-normalization skill-start XYZ snapshot.")
            steps.insert(normalizer_index, SkillPredictorPreserveStartXYZProcessorStep())
        prepare_index = next(
            (
                index
                for index, step in enumerate(steps)
                if isinstance(step, SkillVLAPrepareStateTokenizerProcessorStep)
            ),
            None,
        )
        if prepare_index is None:
            device_index = next(
                (
                    index
                    for index, step in enumerate(steps)
                    if isinstance(step, DeviceProcessorStep)
                ),
                len(steps),
            )
            steps.insert(
                device_index,
                SkillVLAPrepareStateTokenizerProcessorStep(
                    max_state_dim=policy_config.max_state_dim
                ),
            )
            prepare_index = device_index

        steps[prepare_index].include_state = predictor_uses_proprio(mode)

        # An external predictor was trained against its own dataset's quantiles, while the policy
        # normalizes observations with the ones baked into its checkpoint. When those differ the
        # discretized state prompt lands on the wrong scale, so tell the step both scales and let
        # it convert. Identical quantiles make this a no-op.
        if predictor_state_quantiles is not None:
            normalizer = next(
                (step for step in steps if isinstance(step, NormalizerProcessorStep)), None
            )
            incoming = (getattr(normalizer, "stats", None) or {}).get(OBS_STATE) or {}
            prepare = steps[prepare_index]
            prepare.state_q01, prepare.state_q99 = predictor_state_quantiles
            if incoming.get("q01") is not None and incoming.get("q99") is not None:
                prepare.incoming_q01 = np.asarray(incoming["q01"], dtype=np.float32).reshape(-1)
                prepare.incoming_q99 = np.asarray(incoming["q99"], dtype=np.float32).reshape(-1)

        tokenizer_index = next(
            (
                index
                for index, step in enumerate(steps)
                if isinstance(step, TokenizerProcessorStep)
            ),
            None,
        )
        tokenizer_path = str(policy_config.tokenizer_path)
        if tokenizer_index is None:
            steps.insert(
                prepare_index + 1,
                TokenizerProcessorStep(
                    tokenizer_name=tokenizer_path,
                    max_length=policy_config.tokenizer_max_length,
                    padding_side="right",
                    padding="max_length",
                ),
            )
        elif str(steps[tokenizer_index].tokenizer_name) != tokenizer_path:
            steps[tokenizer_index] = TokenizerProcessorStep(
                tokenizer_name=tokenizer_path,
                max_length=policy_config.tokenizer_max_length,
                padding_side="right",
                padding="max_length",
            )

    preprocessor.steps = steps


def _saved_preprocessor_step_names(pretrained_path: str | Path) -> set[str]:
    config_path = (
        Path(pretrained_path) / f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json"
    )
    config = json.loads(config_path.read_text())
    return {
        str(step.get("registry_name") or step.get("class_name") or "")
        for step in config.get("steps", [])
    }


def _spec_end_threshold(spec: dict) -> float:
    value = spec.get("end_threshold")
    return float(
        os.environ["SKILL_END_THRESHOLD"] if value is None else value
    )


def _spec_end_mode(spec: dict) -> str:
    value = str(spec.get("end_mode") or os.environ["SKILL_END_MODE"])
    normalized = value.strip().lower()
    if normalized not in {"termination", "progress", "or", "and"}:
        raise ValueError(
            f"end_mode must be termination|progress|or|and, got {value!r}."
        )
    return normalized


def _build_context(spec: dict, cfg, device: torch.device) -> dict:
    skill_source = _normalize_skill_source(spec["skill_source"])
    advance_mode = _normalize_advance_mode(spec["advance_mode"])
    predictor_diagnostics = bool(spec.get("predictor_diagnostics", False))
    terminator_variant = _normalize_terminator_variant(
        spec.get("terminator_variant", "state_image")
    )
    external_skill_model = str(spec.get("external_skill_model") or "").strip()
    # The predictor and terminator overlays may come from different checkpoints;
    # both fall back to external_skill_model when a role is not split out.
    external_predictor_model = str(
        spec.get("external_predictor_model") or external_skill_model
    ).strip()
    external_predictor_skill_model = str(
        spec.get("external_predictor_skill_model") or ""
    ).strip()
    external_terminator_model = str(
        spec.get("external_terminator_model") or external_skill_model
    ).strip()
    policy_config = _policy_config(spec, cfg.policy, device)
    log.info(
        "[%s] proprio grounding=%s (checkpoint contract; no eval YAML override).",
        spec["label"],
        getattr(policy_config, "proprio_grounding", "none"),
    )
    if policy_config.type == "skill_vla_stage2":
        stage2_mode = str(getattr(policy_config, "stage2_mode", "likelihood"))
        dsbc_detail = (
            ", noise_output="
            f"{getattr(policy_config, 'dsbc_noise_output_mode', 'shared')}"
            if stage2_mode == "dsbc"
            else ""
        )
        log.info(
            "[%s] Stage-2 mode=%s%s architecture=%s revision=%s "
            "conditioning_route=%s; VLM start=%s.",
            spec["label"],
            stage2_mode,
            dsbc_detail,
            spec.get("architecture"),
            spec.get("architecture_revision"),
            spec.get("conditioning_route"),
            STAGE2_VLM_START_CONTRACT,
        )
    else:
        log.info(
            "[%s] Stage-1 %s architecture=%s revision=%s conditioning_route=%s, "
            "loss=%s.",
            spec["label"],
            spec.get("architecture_label"),
            spec.get("architecture"),
            spec.get("architecture_revision"),
            spec.get("conditioning_route"),
            spec.get("action_loss_mode"),
        )
    if bool(getattr(policy_config, "foveated_vision_enabled", False)):
        log.info(
            "[%s] deterministic %s-focus evaluation: mode=%s, crop=%d->%d, "
            "inner=%s:%d; training randomization disabled.",
            spec["label"],
            spec.get("focus_source", "gt"),
            getattr(policy_config, "foveation_mode", "partial_fov"),
            int(getattr(policy_config, "foveation_crop_size", 128)),
            int(getattr(policy_config, "foveation_output_size", 224)),
            getattr(policy_config, "foveation_inner_box_mode", "blur"),
            int(getattr(policy_config, "foveation_inner_box_size", 32)),
        )
    policy = make_policy(
        cfg=policy_config, env_cfg=cfg.env, rename_map=cfg.rename_map
    )
    pose_source = _normalize_focus_source(spec.get("pose_source", "gt"))
    needs_external_predictor = (
        skill_source == "external"
        or predictor_diagnostics
        or (pose_source == "predictor" and skill_source != "own")
    )
    if needs_external_predictor:
        if not external_predictor_model:
            raise ValueError(
                f"[{spec['label']}] selected sources or predictor diagnostics require "
                "external_predictor_model or external_skill_model."
            )
        if policy_config.type not in {"skill_expert", "skill_vla_stage2"}:
            raise ValueError(
                f"[{spec['label']}] external predictor override is supported only "
                "for skill_expert and skill_vla_stage2 checkpoints."
            )
        policy.load_external_skill_predictor(external_predictor_model)
        log.info(
            "[%s] overlaid external predictor from %s.",
            spec["label"],
            external_predictor_model,
        )
        if external_predictor_skill_model:
            policy.load_external_skill_head(external_predictor_skill_model)
            log.info(
                "[%s] overlaid skill reader/head from %s; retained VLM and "
                "spatial branch from %s.",
                spec["label"],
                external_predictor_skill_model,
                external_predictor_model,
            )
    if advance_mode == "external":
        if not external_terminator_model:
            raise ValueError(
                f"[{spec['label']}] advance_mode=external requires "
                "external_terminator_model or external_skill_model."
            )
        if policy_config.type not in {"skill_expert", "skill_vla_stage2"}:
            raise ValueError(
                f"[{spec['label']}] external terminator override is supported only "
                "for skill_expert and skill_vla_stage2 checkpoints."
            )
        if terminator_variant == "image_only":
            policy.load_external_image_only_terminator(external_terminator_model)
        else:
            policy.load_external_terminator(external_terminator_model)
        log.info(
            "[%s] overlaid external %s terminator from %s.",
            spec["label"],
            terminator_variant,
            external_terminator_model,
        )
    elif advance_mode == "original":
        if policy_config.type not in {"skill_expert", "skill_vla_stage2"}:
            raise ValueError(
                f"[{spec['label']}] original FSQ terminator is supported only "
                "for skill_expert and skill_vla_stage2 checkpoints."
            )
        if terminator_variant != "state_image":
            raise ValueError(
                f"[{spec['label']}] advance_mode=original supports only "
                "terminator_variant=state_image."
            )
        _attach_original_terminator(policy, spec["fsq_path"])
        log.info(
            "[%s] attached pristine FSQ terminator from %s.",
            spec["label"],
            spec["fsq_path"],
        )
    policy.eval()
    terminator = (
        (VLMCheckpointTerminator(policy)
         if advance_mode == "own" and getattr(policy.config, "vlm_termination_enabled", False)
         else CheckpointTerminator(policy, terminator_variant))
        if advance_mode != "gt"
        else None
    )
    latent_source = str(spec.get("latent_source", "predicted")).strip().lower()
    oracle_action_q01 = oracle_action_q99 = None
    oracle_state_q01 = oracle_state_q99 = None
    oracle_latent_target = str(
        spec.get("oracle_latent_target", "start_chunk")
    ).strip().lower()
    if latent_source == "oracle" or skill_source == "oracle":
        stats_path = Path(spec["skill_dataset_dir"]) / "meta" / "stats.json"
        if not stats_path.is_file():
            raise FileNotFoundError(
                f"Oracle latent/skill action statistics not found: {stats_path}"
            )
        action_stats = json.loads(stats_path.read_text()).get("action") or {}
        oracle_action_q01 = action_stats.get("q01")
        oracle_action_q99 = action_stats.get("q99")
        if oracle_action_q01 is None or oracle_action_q99 is None:
            raise ValueError(
                f"Oracle latent requires action q01/q99 in {stats_path}."
            )
        real_action_dim = int(policy_config.output_features["action"].shape[0])
        if (
            len(oracle_action_q01) != real_action_dim
            or len(oracle_action_q99) != real_action_dim
        ):
            raise ValueError(
                "Oracle latent action-stat dimension mismatch: "
                f"stats=({len(oracle_action_q01)},{len(oracle_action_q99)}), "
                f"policy={real_action_dim}."
            )
        if skill_source == "oracle" or (
            latent_source == "oracle" and oracle_latent_target == "full_skill"
        ):
            state_stats = json.loads(stats_path.read_text()).get(OBS_STATE) or {}
            oracle_state_q01 = state_stats.get("q01")
            oracle_state_q99 = state_stats.get("q99")
            if oracle_state_q01 is None or oracle_state_q99 is None:
                raise ValueError(
                    f"Full-skill oracle requires {OBS_STATE} q01/q99 in "
                    f"{stats_path}."
                )
            real_state_dim = int(policy_config.input_features[OBS_STATE].shape[0])
            if (
                len(oracle_state_q01) != real_state_dim
                or len(oracle_state_q99) != real_state_dim
            ):
                raise ValueError(
                    "Full-skill oracle state-stat dimension mismatch: "
                    f"stats=({len(oracle_state_q01)},{len(oracle_state_q99)}), "
                    f"policy={real_state_dim}."
                )
        if latent_source == "oracle":
            log.info(
                "[%s] hindsight oracle latent: target=%s, grid=%dx%d, "
                "FM timesteps=%d.",
                spec["label"],
                oracle_latent_target,
                int(spec.get("oracle_latent_grid_size", 3)),
                int(spec.get("oracle_latent_grid_size", 3)),
                int(spec.get("oracle_latent_timesteps", 2)),
            )
        if skill_source == "oracle":
            log.info(
                "[%s] hindsight oracle skill: candidates=%d, full-skill "
                "main-route chunk=%d, "
                "main-route FM timesteps=%d.",
                spec["label"],
                int(getattr(policy_config, "skill_vocab_size", 0)),
                int(spec.get("chunk_size", 0)),
                int(spec.get("oracle_skill_timesteps", 2)),
            )
    # A Stage-1 GT run does not need its predictor/VLM and can release it.  Stage 2
    # is different: the likelihood blocks always consume the pristine frozen VLM
    # memory owned by skill_predictor, even when the injected skill itself is GT.
    # So is a GT-skill panel that still asks the predictor for the GOAL: its spatial head is
    # skill-conditioned, so the module has to survive even though the skill comes from the demo.
    if (
        skill_source == "gt"
        and pose_source != "predictor"
        and not predictor_diagnostics
        and policy_config.type == "skill_expert"
        and policy.model.skill_predictor is not None
    ):
        policy.model.skill_predictor = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log.info("[%s] released unused predictor.", spec["label"])
    if (skill_source != "gt" or predictor_diagnostics) and policy.model.skill_predictor is None:
        raise ValueError(f"[{spec['label']}] checkpoint predictor is unavailable.")
    if _needs_predictor_end_state(spec):
        # Checked AFTER the release above, so it describes the policy the rollout will actually
        # use rather than failing deep inside the first step with no way to tell what went wrong.
        attached = policy.model.skill_predictor
        mode = getattr(
            getattr(attached, "config", None), "skill_predictor_end_state_mode", "<no config>"
        )
        if attached is None or mode == "off":
            raise ValueError(
                f"[{spec['label']}] predicted pose or diagnostics need a predictor with an end-state "
                f"head, but the policy has "
                f"{'none attached' if attached is None else f'one reporting {mode!r}'} "
                f"(skill_source={skill_source!r}, "
                f"external_predictor_model={external_predictor_model or '<empty>'!r})."
            )

    end_mode = _spec_end_mode(spec)
    end_threshold = _spec_end_threshold(spec)
    log.info(
        "[%s] terminator end mode=%s, threshold=%.3f.",
        spec["label"],
        end_mode,
        end_threshold,
    )
    wrapper = Stage1OraclePolicy(
        policy,
        terminator,
        skill_source=skill_source,
        focus_source=spec.get("focus_source", "gt"),
        pose_source=spec.get("pose_source", "gt"),
        expert_xyz_source=spec.get("expert_xyz_source", "auto"),
        predictor_diagnostics=predictor_diagnostics,
        advance_mode=advance_mode,
        end_mode=end_mode,
        end_threshold=end_threshold,
        progress_threshold=float(os.environ["SKILL_END_PROGRESS_THRESHOLD"]),
        max_skill_length=int(os.environ["INFERENCE_SKILL_MAX_LENGTH"]),
        n_action_steps=policy_config.n_action_steps,
        immediate_replan_on_skill_end=(
            os.environ.get("IMMEDIATE_REPLAN_ON_SKILL_END", "false").lower()
            == "true"
        ),
        gt_termination_min_fraction=float(
            os.environ.get("GT_TERMINATION_MIN_FRACTION", "0.5")
        ),
        min_skill_steps=int(os.environ.get("MIN_SKILL_STEPS", "0")),
        reject_same_skill_transition=(
            os.environ.get("REJECT_SAME_SKILL_TRANSITION", "false").lower()
            == "true"
        ),
        latent_source=latent_source,
        oracle_latent_target=oracle_latent_target,
        oracle_latent_grid_size=int(spec.get("oracle_latent_grid_size", 3)),
        oracle_latent_timesteps=int(spec.get("oracle_latent_timesteps", 2)),
        oracle_skill_timesteps=int(spec.get("oracle_skill_timesteps", 2)),
        oracle_action_q01=oracle_action_q01,
        oracle_action_q99=oracle_action_q99,
        oracle_state_q01=oracle_state_q01,
        oracle_state_q99=oracle_state_q99,
        oracle_dataset_dir=spec.get("skill_dataset_dir"),
        goal_noise_std_m=float(spec.get("goal_noise_std_m", 0.0)),
        goal_noise_target=str(spec.get("goal_noise_target", "none")),
        goal_noise_seed=int(spec.get("goal_noise_seed", 0)),
    )
    if (getattr(cfg.env, "type", "") == "mimicgen"
            and not getattr(policy_config, "bspline_gripper_action", False)):
        from goal_overlay import dataset_gripper_reference

        wrapper.fullskill_gripper_reference = dataset_gripper_reference(spec["raw_dataset_dir"])
    if spec.get("task0_intervention"):
        from lerobot.utils.task0_intervention import Task0Intervention, load_reference

        settings = spec["task0_intervention"]
        reference = load_reference(settings["reference"], code_space=policy_config.skill_code_space_id,
                                   vocabulary=int(np.prod(policy_config.skill_fsq_levels)), fsq_path=spec["fsq_path"])
        wrapper.task0_intervention = Task0Intervention(reference, mode=settings["mode"],
                                                      stable_steps=settings["stable_steps"])
    if wrapper._goal_noise.enabled:
        log.info(
            "[%s] raw-metre goal noise: target=%s std=%.3f mm seed=%d.",
            spec["label"],
            wrapper._goal_noise.target,
            1000.0 * wrapper._goal_noise.std_m,
            wrapper._goal_noise.seed,
        )
    wrapper.eval()
    wrapper.cond_goal_mode = spec.get("cond_goal_mode", "normal")
    wrapper.cond_goal_offset_m = spec.get("cond_goal_offset_m", [0.0, 0.0, 0.0])
    if spec.get("cond_goal_mode", "normal") != "normal":
        install_cond_goal_ablation(
            policy.model, mode=spec["cond_goal_mode"],
            offset_m=spec.get("cond_goal_offset_m"),
        )
        log.info(
            "[%s] Cond-only goal intervention=%s offset_m=%s; Expert/Terminator goals unchanged.",
            spec["label"], spec["cond_goal_mode"], spec.get("cond_goal_offset_m"),
        )
    overrides = {
        "device_processor": {"device": str(device)},
        "rename_observations_processor": {"rename_map": cfg.rename_map},
    }
    saved_steps = _saved_preprocessor_step_names(policy_config.pretrained_path)
    # Imported checkpoints can retain the source server's absolute tokenizer
    # path inside policy_preprocessor.json. The resolver already relocated the
    # corresponding config.json path. Apply it to every saved tokenizer step:
    # Joint checkpoints have a second tokenizer for the Terminator's Predictor
    # prompt, and the pipeline constructs it before inference as well.
    for tokenizer_step in (
        "tokenizer_processor",
        "skill_vla_terminator_predictor_tokenizer_processor_step",
    ):
        if tokenizer_step in saved_steps:
            overrides[tokenizer_step] = {
                "tokenizer_name": str(policy_config.tokenizer_path)
            }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_config,
        pretrained_path=policy_config.pretrained_path,
        preprocessor_overrides=overrides,
    )
    _ensure_skill_runtime_steps(
        preprocessor,
        policy_config,
        needs_predictor=(
            skill_source != "gt" or pose_source == "predictor" or predictor_diagnostics
        ),
        needs_terminator=advance_mode != "gt",
        predictor_state_quantiles=(
            _predictor_state_quantiles(policy_config.pretrained_path)
            if skill_source == "own"
            else _predictor_state_quantiles(external_predictor_model)
            if external_predictor_model
            else None
        ),
        predictor_mode=getattr(
            getattr(getattr(getattr(policy, "model", None), "skill_predictor", None), "config", policy_config),
            "skill_predictor_mode", "mode1",
        ),
        predictor_spatial_target=(
            "uv" if getattr(
                getattr(getattr(getattr(policy, "model", None), "skill_predictor", None), "config", policy_config),
                "skill_predictor_focus_uv_enabled", False,
            ) else getattr(
                getattr(getattr(getattr(policy, "model", None), "skill_predictor", None), "config", policy_config),
                "skill_predictor_end_state_mode", "off",
            )
        ),
    )
    # rollout() resets the policy but not its separately-owned preprocessor.
    # Let the wrapper clear the cached episode-start xyz at every rollout reset.
    wrapper._runtime_preprocessor = preprocessor
    return {
        "policy": wrapper,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
        "config": policy_config,
    }


def _panel_dir(index: int, label: str) -> str:
    safe = "".join(character if character.isalnum() or character in "._-" else "-" for character in label)
    return f"{index:02d}_{safe.strip('-_') or 'model'}"


def _panel_task_names(oracle_map: dict) -> set[str]:
    return {
        f"{task_group}_{int(task_id)}"
        for task_group, task_id in oracle_map
    }


def _panel_artifacts_complete(
    panel_root: Path,
    task_names: set[str],
    cfg,
) -> bool:
    expected_videos = min(
        int(cfg.eval.n_episodes), int(cfg.eval.max_videos_per_task)
    )
    has_checkable_output = (expected_videos > 0 or bool(cfg.eval.skill_html)
                            or bool(getattr(cfg.eval, "record_skill_transitions", False))
                            or bool(getattr(cfg.eval, "motion_plan_images", False)))
    if not has_checkable_output:
        return False
    for task_name in task_names:
        if getattr(cfg.eval, "motion_plan_images", False):
            for episode_index in range(int(cfg.eval.n_episodes)):
                gallery = panel_root / "videos" / task_name / "motion_plans" / f"episode_{episode_index:03d}"
                if not (gallery / "index.html").is_file() or not (gallery / "manifest.json").is_file():
                    return False
                entries = json.loads((gallery / "manifest.json").read_text())
                if not entries or any(not (gallery / entry["image"]).is_file() for entry in entries):
                    return False
        task_videos = panel_root / "videos" / task_name
        if bool(getattr(cfg.eval, "raw_videos", False)):
            for episode_index in range(expected_videos):
                raw_video = task_videos / "raw" / f"eval_episode_{episode_index}.mp4"
                if not raw_video.is_file() or raw_video.stat().st_size == 0:
                    return False
        if (bool(getattr(cfg.eval, "record_skill_transitions", False))
                or os.environ.get("GRIPPER_SIGNAL", "false").lower() == "true"):
            for episode_index in range(int(cfg.eval.n_episodes)):
                metadata_path = task_videos / "episode_metadata" / f"eval_episode_{episode_index}.json"
                try:
                    metadata = json.loads(metadata_path.read_text())
                    if metadata["schema_version"] != 1 or metadata["episode_index"] != episode_index:
                        return False
                    if metadata["episode_steps"] <= 0 or not metadata["skills"]:
                        return False
                    if os.environ.get("GRIPPER_SIGNAL", "false").lower() == "true":
                        signal = metadata.get("gripper_signal", {})
                        if len(signal.get("values", [])) != metadata["episode_steps"]:
                            return False
                        if not signal.get("chunks"):
                            return False
                    if bool(getattr(cfg.eval, "raw_videos", False)) and episode_index < expected_videos:
                        raw = metadata["raw_video"]
                        if raw["frame_count"] != metadata["episode_steps"] or raw["overlays"]:
                            return False
                except (OSError, ValueError, KeyError, TypeError):
                    return False
        if expected_videos > 0:
            videos = list((panel_root / "videos" / task_name).glob("eval_episode_*.mp4"))
            if len(videos) < expected_videos or any(
                video.stat().st_size == 0 for video in videos
            ):
                return False
            if bool(getattr(cfg.eval, "presentation_videos", False)):
                presentation_videos = list(
                    (panel_root / "videos" / task_name / "presentation").glob(
                        "eval_episode_*.mp4"
                    )
                )
                if len(presentation_videos) < expected_videos or any(
                    video.stat().st_size == 0 for video in presentation_videos
                ):
                    return False
            if bool(getattr(cfg.eval, "skill_videos", False)):
                for episode_index in range(expected_videos):
                    clips = list(
                        (
                            panel_root
                            / "videos"
                            / task_name
                            / "skill_videos"
                            / f"eval_episode_{episode_index}"
                        ).glob("*.mp4")
                    )
                    if not clips or any(clip.stat().st_size == 0 for clip in clips):
                        return False
        if cfg.eval.skill_html:
            task_group, task_id = task_name.rsplit("_", 1)
            html = (
                panel_root
                / "skill_html"
                / f"{task_group}_task{int(task_id):02d}"
                / "skill_trace.html"
            )
            if not html.is_file() or html.stat().st_size == 0:
                return False
    return True


def _eval_info_name() -> str:
    task_tag = os.environ.get("TASK_TAG", "").strip()
    return f"eval_info_{task_tag}.json" if task_tag else "eval_info.json"


def _write_eval_json(path: Path, value: dict) -> None:
    """Publish complete chunks/caches while other workers stitch or merge."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _panel_cache_path(panel_root: Path) -> Path:
    output_root = panel_root.parent.parent
    return output_root / "metrics" / "panel_cache" / panel_root.name / _eval_info_name()


def _legacy_panel_cache_path(panel_root: Path) -> Path:
    """Location used before eval JSON files were collected under metrics/."""
    return panel_root / _eval_info_name()


def _predictor_diagnostic_summary(episodes: list[dict]) -> dict[str, float | int]:
    """Aggregate per-replan diagnostics without hiding episode-level records."""
    replans = [
        replan
        for episode in episodes
        for replan in episode.get("replans", [])
    ]

    def values(field: str, *, absolute: bool = False) -> list[float]:
        result = []
        for replan in replans:
            value = replan.get(field)
            if value is None:
                continue
            number = float(value)
            if math.isfinite(number):
                result.append(abs(number) if absolute else number)
        return result

    labeled = [
        replan
        for replan in replans
        if replan.get("predicted_skill_correct") is not None
    ]
    complete = [
        episode
        for episode in episodes
        if int(episode.get("num_reference_skills", 0)) > 0
    ]
    gt_xyz_l2 = values("predictor_gt_skill_conditioned_xyz_l2_m")
    pred_xyz_l2 = values("predictor_pred_skill_conditioned_xyz_l2_m")
    gt_xyz_mae = values("predictor_gt_skill_conditioned_xyz_mae_m")
    pred_xyz_mae = values("predictor_pred_skill_conditioned_xyz_mae_m")
    timing = values("replan_timing_error_steps")
    timing_abs = values("replan_timing_error_steps", absolute=True)

    def mean(items: list[float]) -> float:
        return float(np.mean(items)) if items else float("nan")

    return {
        "predictor_diagnostic_episodes": len(episodes),
        "predictor_diagnostic_replans": len(replans),
        "predictor_labeled_replans": len(labeled),
        "predictor_skill_accuracy_pct": (
            100.0
            * sum(bool(item["predicted_skill_correct"]) for item in labeled)
            / len(labeled)
            if labeled
            else float("nan")
        ),
        "predictor_episode_all_observed_skills_correct_pct": (
            100.0
            * sum(bool(item.get("all_observed_skills_correct")) for item in complete)
            / len(complete)
            if complete
            else float("nan")
        ),
        "predictor_episode_all_reference_skills_correct_pct": (
            100.0
            * sum(bool(item.get("all_reference_skills_correct")) for item in complete)
            / len(complete)
            if complete
            else float("nan")
        ),
        "predictor_episode_all_skills_correct_pct": (
            100.0
            * sum(
                bool(
                    item.get(
                        "all_skills_correct",
                        item.get("all_reference_skills_correct"),
                    )
                )
                for item in complete
            )
            / len(complete)
            if complete
            else float("nan")
        ),
        "predictor_gt_skill_conditioned_xyz_l2_mean_m": mean(gt_xyz_l2),
        "predictor_pred_skill_conditioned_xyz_l2_mean_m": mean(pred_xyz_l2),
        "predictor_gt_skill_conditioned_xyz_mae_mean_m": mean(gt_xyz_mae),
        "predictor_pred_skill_conditioned_xyz_mae_mean_m": mean(pred_xyz_mae),
        "predictor_replan_timing_bias_mean_steps": mean(timing),
        "predictor_replan_timing_mae_steps": mean(timing_abs),
    }


def _attach_predictor_diagnostic_summaries(info: dict) -> None:
    episodes = []
    for task in info.get("per_task", []):
        metrics = task.get("metrics", {})
        task_episodes = metrics.get("predictor_diagnostics", []) or []
        metrics["predictor_diagnostic_summary"] = _predictor_diagnostic_summary(
            task_episodes
        )
        for episode in task_episodes:
            saved = dict(episode)
            saved["task_group"] = task.get("task_group")
            saved["task_id"] = task.get("task_id")
            episodes.append(saved)
    if episodes:
        info.setdefault("overall", {}).update(
            _predictor_diagnostic_summary(episodes)
        )
        info["predictor_diagnostics"] = episodes


def _episode_exact_repeat() -> bool:
    return os.environ.get("EPISODE_EXACT_REPEAT", "false").lower() == "true"


def _episode_exact_broadcast_single_episode() -> bool:
    return (
        os.environ.get(
            "EPISODE_EXACT_BROADCAST_SINGLE_EPISODE", "false"
        ).lower()
        == "true"
    )


def _panel_signature(spec: dict, task_names: set[str], cfg) -> dict:
    signature = {
        "policy_path": spec["policy_path"],
        "external_skill_model": spec.get("external_skill_model") or "",
        "external_predictor_model": spec.get("external_predictor_model") or "",
        "external_predictor_skill_model": spec.get(
            "external_predictor_skill_model"
        )
        or "",
        "external_terminator_model": spec.get("external_terminator_model") or "",
        "skill_source": spec["skill_source"],
        "focus_source": spec.get("focus_source", "gt"),
        "pose_source": spec.get("pose_source", "gt"),
        "expert_xyz_source": spec.get("expert_xyz_source", "auto"),
        "predictor_diagnostics": bool(
            spec.get("predictor_diagnostics", False)
        ),
        "advance_mode": spec["advance_mode"],
        "terminator_variant": spec.get("terminator_variant", "state_image"),
        "architecture": spec.get("architecture"),
        "architecture_label": spec.get("architecture_label"),
        "architecture_revision": spec.get("architecture_revision"),
        "conditioning_route": spec.get("conditioning_route"),
        "proprio_grounding": spec.get("proprio_grounding", "none"),
        "goal_noise_target": spec.get("goal_noise_target", "none"),
        "goal_noise_std_m": float(spec.get("goal_noise_std_m", 0.0)),
        "goal_noise_seed": int(spec.get("goal_noise_seed", 0)),
        "stage2_mode": spec.get("stage2_mode"),
        "dsbc_noise_output_mode": spec.get("dsbc_noise_output_mode"),
        "dsbc_noise_vlm_tokens": spec.get("dsbc_noise_vlm_tokens"),
        "dsbc_frs_num_steps": spec.get("dsbc_frs_num_steps"),
        "dsbc_anchor_seed": spec.get("dsbc_anchor_seed"),
        "latent_source": spec.get("latent_source", "predicted"),
        "oracle_latent_target": spec.get(
            "oracle_latent_target", "start_chunk"
        ),
        "oracle_latent_grid_size": spec.get("oracle_latent_grid_size", 3),
        "oracle_latent_timesteps": spec.get("oracle_latent_timesteps", 2),
        "oracle_skill_timesteps": spec.get("oracle_skill_timesteps", 2),
        "stage2_vlm_start_contract": (
            STAGE2_VLM_START_CONTRACT
            if spec.get("mode") == "stage2"
            else None
        ),
        "tasks": sorted(task_names),
        "n_episodes": int(cfg.eval.n_episodes),
        "n_action_steps": int(cfg.policy.n_action_steps),
        # Success-stop runs must not resume caches recorded while waiting for
        # a learned boundary after the environment had already succeeded.
        "terminate_on_success": bool(
            getattr(getattr(cfg, "env", None), "terminate_on_success", True)
        ),
        "seed": int(cfg.seed),
        # Invalidate pre-pairing resume artifacts and make the stochastic
        # comparison contract explicit in every panel's saved signature.
        "policy_rng_contract": "paired_episode_seed_v1",
        "replanning_mode": (
            "immediate_skill_end_v1"
            if os.environ.get("IMMEDIATE_REPLAN_ON_SKILL_END", "false").lower()
            == "true"
            else "fixed_chunk_v1"
        ),
        "immediate_replan_on_skill_end": os.environ.get(
            "IMMEDIATE_REPLAN_ON_SKILL_END", "false"
        ).lower()
        == "true",
        "skill_end_mode": _spec_end_mode(spec),
        "skill_end_threshold": _spec_end_threshold(spec),
        "skill_end_progress_threshold": os.environ[
            "SKILL_END_PROGRESS_THRESHOLD"
        ],
        "gt_termination_min_fraction": os.environ.get(
            "GT_TERMINATION_MIN_FRACTION", "0.5"
        ),
        "min_skill_steps": int(os.environ.get("MIN_SKILL_STEPS", "0")),
        "reject_same_skill_transition": os.environ.get(
            "REJECT_SAME_SKILL_TRANSITION", "false"
        ).lower()
        == "true",
        "inference_skill_max_length": os.environ["INFERENCE_SKILL_MAX_LENGTH"],
        # Old evaluations could fail on the final skill at the per-skill cap.
        # Never resume those results as if they used the full episode budget.
        "final_skill_completion_contract": "success_or_episode_horizon_v1",
    }
    if spec.get("allow_unaligned_gt"):
        signature["allow_unaligned_gt"] = True
        signature["gt_reference_episode_ids"] = spec.get("gt_reference_episode_ids", [])
    if _episode_exact_repeat():
        # Only when on, so caches written before this option still resume.
        signature["episode_exact_repeat"] = True
    if bool(getattr(cfg.eval, "motion_plan_images", False)):
        signature["motion_plan_capture"] = {
            "contract": "bspline_raw_proprio_world_projection_v1"
            if str(spec.get("architecture_label", "")).startswith("fullskill_bspline_") else "motion_plan_v1",
            "samples_per_skill": int(cfg.eval.motion_plan_samples_per_skill),
            "independent_base": bool(getattr(cfg.eval, "motion_plan_independent_base", False)),
        }
    if bool(getattr(cfg.eval, "video_fullskill_overlay", False)):
        signature["video_fullskill_overlay"] = "bspline_latest_replan_gripper_action_or_gtwidth_v6"
    if int(getattr(cfg.eval, "max_videos_per_task", 0)) > 0:
        signature["video_aux_layout"] = "rollout_input_top_wrist_predictions_v2"
    if _episode_exact_broadcast_single_episode():
        signature["episode_exact_broadcast_single_episode"] = True
    if bool(getattr(cfg.eval, "raw_videos", False)):
        signature["raw_videos"] = "native_fps_unannotated_v1"
    if bool(getattr(cfg.eval, "record_skill_transitions", False)):
        signature["record_skill_transitions"] = "executed_skill_steps_v1"
    if os.environ.get("GRIPPER_SIGNAL", "false").lower() == "true":
        signature["gripper_signal"] = "continuous_action_and_full_chunks_v1"
    if bool(getattr(cfg.eval, "presentation_videos", False)):
        # Only enabled FT runs adopt this cache contract; ordinary Stage-1
        # resumes remain compatible with their existing metrics artifacts.
        signature["presentation_videos"] = True
        signature["presentation_video_size"] = int(
            getattr(cfg.eval, "presentation_video_size", 768)
        )
        signature["presentation_tint_alpha"] = float(
            getattr(cfg.eval, "presentation_tint_alpha", 0.20)
        )
    if bool(getattr(cfg.eval, "skill_videos", False)):
        signature["skill_videos"] = True
        signature["skill_video_layout"] = "per_episode_presentation_v2"
    if bool(getattr(cfg.eval, "goal_predicate_diagnostics", False)):
        # Prevent resume from silently reusing an older cache that contains
        # success rates but no predicate-level partial-success diagnostics.
        signature["goal_predicate_diagnostics"] = "bddl_partial_success_grasp_v3"
    if spec.get("cond_goal_mode", "normal") != "normal":
        signature["cond_goal_intervention"] = {
            "contract": "both3_cond_projection_only_v1",
            "mode": spec["cond_goal_mode"],
            "offset_m": spec.get("cond_goal_offset_m", [0.0, 0.0, 0.0]),
        }
    if spec.get("task0_intervention"):
        from lerobot.utils.task0_intervention import reference_identity
        settings = spec["task0_intervention"]
        signature["task0_intervention"] = {**settings, **reference_identity(settings["reference"])}
    if spec.get("initial_state_bank"):
        signature["initial_state_bank"] = spec["initial_state_bank"]
    return signature


def _relocate_panel_signature_paths(signature):
    """Keep completed panels reusable after the local PT/FT output-group renames.

    Alias only missing old checkpoint paths whose renamed targets exist. All
    evaluation settings (and different existing checkpoints) still compare exactly.
    """
    if not isinstance(signature, dict):
        return signature
    relocated = dict(signature)
    for key in (
        "policy_path",
        "external_skill_model",
        "external_predictor_model",
        "external_predictor_skill_model",
        "external_terminator_model",
    ):
        value = signature.get(key)
        if not isinstance(value, str) or not value:
            continue
        path = Path(value)
        parts = path.parts
        aliases = {"skillVLA_stage1": "skillVLA_PT", "skillVLA_NewTask_FT": "skillVLA_FT"}
        for index in range(1, len(parts)):
            if parts[index] not in aliases or not (
                parts[index - 1] == "outputs" or parts[index - 1].startswith("outputs_")
            ):
                continue
            target = Path(*parts[:index], aliases[parts[index]], *parts[index + 1:])
            try:
                if not path.exists() and target.exists():
                    relocated[key] = str(target)
            except OSError:
                pass  # An inaccessible checkpoint never justifies cache reuse.
            break
    return relocated


def _relocate_panel_info_paths(value, panel_root: Path):
    """Re-anchor cached video/HTML links after moving an eval directory.

    Do not rewrite archived JSON or metrics. Only missing absolute paths into
    this very panel may resolve to an existing asset in its new location.
    """
    if isinstance(value, dict):
        return {key: _relocate_panel_info_paths(item, panel_root) for key, item in value.items()}
    if isinstance(value, list):
        return [_relocate_panel_info_paths(item, panel_root) for item in value]
    if not isinstance(value, str) or not Path(value).is_absolute():
        return value
    path = Path(value)
    parts = path.parts
    for index in range(len(parts) - 1):
        if parts[index:index + 2] != ("panels", panel_root.name):
            continue
        target = panel_root.joinpath(*parts[index + 2:])
        try:
            if not path.exists() and target.exists():
                return str(target)
        except OSError:
            pass
        break
    return value


def _load_resumed_panel_info(
    panel_root: Path,
    spec: dict,
    task_names: set[str],
    cfg,
) -> tuple[dict | None, str | None]:
    if not _panel_artifacts_complete(panel_root, task_names, cfg):
        return None, None
    signature = _relocate_panel_signature_paths(_panel_signature(spec, task_names, cfg))
    cache_paths = (
        (_panel_cache_path(panel_root), "metrics cache"),
        (_legacy_panel_cache_path(panel_root), "legacy metrics cache"),
    )
    found_signature_cache = False
    for cache_path, source in cache_paths:
        if cache_path.is_file():
            found_signature_cache = True
            cached = json.loads(cache_path.read_text())
            if _relocate_panel_signature_paths(cached.get("signature")) == signature and isinstance(
                cached.get("info"), dict
            ):
                return _relocate_panel_info_paths(cached["info"], panel_root), source
    if found_signature_cache:
        # A cache from a known evaluator exists but its contract changed (for
        # example likelihood -> DSBC or live-frame -> skill-start VLM input).
        # Never fall through to the pre-signature artifact compatibility path.
        return None, None
    # Unversioned videos/HTML cannot establish which final-skill stopping rule
    # produced them. Re-evaluate instead of silently keeping the old skill cap.
    return None, None


def _save_panel_info(
    panel_root: Path,
    spec: dict,
    task_names: set[str],
    cfg,
    info: dict,
) -> None:
    cache_path = _panel_cache_path(panel_root)
    _write_eval_json(
        cache_path,
        {"signature": _panel_signature(spec, task_names, cfg), "info": info},
    )


def _stitch_panels(
    panels: list[tuple[Path, str]],
    output_dir: Path,
    columns: int,
    *,
    task_names: set[str] | None = None,
) -> None:
    if len(panels) < 2:
        return
    try:
        from compare_videos import stitch_panel_videos
    except Exception as error:  # noqa: BLE001
        log.warning("Side-by-side video generation skipped: %s", error)
        return
    stitch_panel_videos(
        panels, output_dir, columns, task_names=task_names,
        require_completed_panels=bool(os.environ.get("PANEL_INDICES", "").strip()),
    )


def _maybe_log_wandb(cfg, infos: dict[str, dict], specs: list[dict]) -> None:
    if not cfg.wandb_project:
        return
    try:
        import wandb

        wandb.init(
            project=cfg.wandb_project,
            name=cfg.job_name,
            config={
                "models": [
                    {
                        "label": spec["label"],
                        "policy_path": spec["policy_path"],
                        "skill_source": spec["skill_source"],
                        "pose_source": spec.get("pose_source", "gt"),
                        "expert_xyz_source": spec.get(
                            "expert_xyz_source", "auto"
                        ),
                        "cond_goal_mode": spec.get("cond_goal_mode", "normal"),
                        "cond_goal_offset_m": spec.get("cond_goal_offset_m", [0.0, 0.0, 0.0]),
                        "predictor_diagnostics": bool(
                            spec.get("predictor_diagnostics", False)
                        ),
                        "advance_mode": spec["advance_mode"],
                        "terminator_variant": spec.get(
                            "terminator_variant", "state_image"
                        ),
                        "end_mode": _spec_end_mode(spec),
                        "end_threshold": _spec_end_threshold(spec),
                        "external_skill_model": (
                            spec.get("external_skill_model") or "unused"
                        ),
                        "external_predictor_model": (
                            spec.get("external_predictor_model") or "unused"
                        ),
                        "external_terminator_model": (
                            spec.get("external_terminator_model") or "unused"
                        ),
                        "architecture": spec.get("architecture"),
                        "architecture_label": spec.get("architecture_label"),
                        "architecture_revision": spec.get("architecture_revision"),
                        "conditioning_route": spec.get("conditioning_route"),
                        "proprio_grounding": spec.get(
                            "proprio_grounding", "none"
                        ),
                        "stage2_mode": spec.get("stage2_mode"),
                        "dsbc_noise_output_mode": spec.get(
                            "dsbc_noise_output_mode"
                        ),
                        "dsbc_noise_vlm_tokens": spec.get(
                            "dsbc_noise_vlm_tokens"
                        ),
                        "dsbc_frs_num_steps": spec.get("dsbc_frs_num_steps"),
                        "dsbc_anchor_seed": spec.get("dsbc_anchor_seed"),
                        "stage2_vlm_start_contract": (
                            STAGE2_VLM_START_CONTRACT
                            if spec.get("mode") == "stage2"
                            else None
                        ),
                        "action_loss_mode": spec.get("action_loss_mode"),
                    }
                    for spec in specs
                ],
                "n_episodes": cfg.eval.n_episodes,
                "n_action_steps": int(cfg.policy.n_action_steps),
                "replanning_mode": (
                    "immediate_skill_end_v1"
                    if os.environ.get(
                        "IMMEDIATE_REPLAN_ON_SKILL_END", "false"
                    ).lower()
                    == "true"
                    else "fixed_chunk_v1"
                ),
            },
        )
        payload = {}
        for label, info in infos.items():
            for key, value in info.get("overall", {}).items():
                if isinstance(value, (int, float)):
                    payload[f"{label}/overall/{key}"] = float(value)
            for task in info.get("per_task", []):
                task_id = task.get("task_id")
                metrics = task.get("metrics", task)
                success = metrics.get("pc_success", metrics.get("success_rate"))
                if task_id is not None and success is not None:
                    payload[f"{label}/task_{int(task_id):02d}/success"] = float(success)
                partial = metrics.get("partial_success", {})
                if task_id is not None and partial.get("supported"):
                    manipulation = partial.get("single_object_manipulation", {})
                    if manipulation.get("supported"):
                        for key, value in manipulation.items():
                            if key.endswith("_pct") and value is not None:
                                payload[f"{label}/task_{int(task_id):02d}/manipulation/{key}"] = float(value)
                    for name, object_metrics in partial.get("object_manipulations", {}).items():
                        if object_metrics.get("supported"):
                            for key, value in object_metrics.items():
                                if key.endswith("_pct") and value is not None:
                                    payload[f"{label}/task_{int(task_id):02d}/grasp/{name}/{key}"] = float(value)
                    multi = partial.get("multi_object_manipulation", {})
                    if multi.get("supported"):
                        for key, value in multi.items():
                            if key.endswith("_pct") and value is not None:
                                payload[f"{label}/task_{int(task_id):02d}/manipulation/{key}"] = float(value)
                    for key in (
                        "mean_max_partial_success_pct",
                        "any_target_ever_pct",
                        "any_target_stable_pct",
                        "all_targets_simultaneous_ever_pct",
                        "all_targets_simultaneous_stable_pct",
                        "second_object_lift_after_first_target_pct",
                        "runtime_gt_transition_mae_steps",
                        "first_target_nearest_transition_bias_mean_steps",
                        "first_target_nearest_transition_mae_steps",
                    ):
                        value = partial.get(key)
                        if value is not None:
                            payload[
                                f"{label}/task_{int(task_id):02d}/partial/{key}"
                            ] = float(value)
        wandb.log(payload)
        wandb.finish()
    except Exception as error:  # noqa: BLE001
        log.warning("wandb logging failed: %s", error)


@parser.wrap()
def eval_main(cfg: EvalPipelineConfig):
    _run_inline_cuda_guard()
    apply_eval_gpu_memory_limit()
    _mark_startup_ready()
    from attention_map_eval import AttentionMapCapture, attention_settings

    attention_config = attention_settings(os.environ.get("STAGE1_EVAL_CONFIG"))
    supported = {"skill_expert", "skill_vla_stage2"}
    if cfg.policy is None or cfg.policy.type not in supported:
        raise ValueError(
            "Skill-conditioned eval requires a skill_expert or "
            "skill_vla_stage2 checkpoint."
        )
    specs = json.loads(os.environ.get("MODELS_JSON", "") or "[]")
    if not specs:
        raise ValueError("MODELS_JSON is empty; resolve the eval config first.")

    device = get_safe_torch_device(cfg.policy.device, log=True)
    set_seed(cfg.seed)
    # Env factories instead of live envs: eval_policy_all creates and closes
    # one task's env at a time, so multi-task chunks don't stack simulator
    # render contexts on the GPU next to the policy weights.
    init_state_arrays: dict[tuple[str, int], np.ndarray] = {}
    init_model_body_poses = {} if any(spec.get("initial_state_bank") for spec in specs) else None
    envs = _make_lazy_envs(cfg, init_state_arrays, init_model_body_poses)
    try:
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(
            env_cfg=cfg.env, policy_cfg=cfg.policy
        )
        if cfg.env.type == "mimicgen":
            from lerobot.envs.mimicgen import INSTRUCTION
            if any(spec.get("initial_state_bank") for spec in specs):
                raise ValueError("MimicGen Coffee does not support LIBERO initial state banks")
            task_descriptions = {0: INSTRUCTION}
        else:
            task_descriptions = _libero_task_descriptions(cfg.env.task)
        episode_exact = all(spec.get("eval_init_states_path") for spec in specs)
        oracle_maps = (
            _shared_bank_maps(envs, specs, cfg.eval.n_episodes, init_state_arrays, init_model_body_poses)
            if init_model_body_poses is not None else
            _episode_exact_oracle_maps(
                envs,
                specs,
                cfg.env.task,
                cfg.eval.n_episodes,
                init_state_arrays,
                n_action_steps=int(cfg.policy.n_action_steps),
                repeat=_episode_exact_repeat(),
                broadcast_single_episode=(
                    _episode_exact_broadcast_single_episode()
                ),
            )
            if episode_exact
            else _language_oracle_maps(
                envs, specs, task_descriptions, cfg.eval.n_episodes
            )
        )
        if not oracle_maps or not oracle_maps[0]:
            raise RuntimeError("No requested LIBERO tasks matched every model dataset.")

        output_dir = Path(cfg.output_dir)
        infos = {}
        # Fanout jobs evaluate a subset of panels; every job still stitches over
        # the full panel directory list, so whichever job finishes a task last
        # completes that task's side-by-side clips.
        video_panels = [
            (
                output_dir / "panels" / _panel_dir(index, spec["label"]) / "videos",
                spec["label"],
            )
            for index, spec in enumerate(specs)
        ]
        panel_filter = {
            int(value)
            for value in os.environ.get("PANEL_INDICES", "").split(",")
            if value.strip()
        }
        resume = os.environ.get("EVAL_RESUME", "false").lower() == "true"
        current_task_names = _panel_task_names(oracle_maps[0])
        for index, (spec, oracle_map) in enumerate(zip(specs, oracle_maps, strict=True)):
            if panel_filter and index not in panel_filter:
                continue
            panel_root = output_dir / "panels" / _panel_dir(index, spec["label"])
            task_names = _panel_task_names(oracle_map)
            if resume:
                resumed_info, resume_source = _load_resumed_panel_info(
                    panel_root, spec, task_names, cfg
                )
                if resumed_info is not None:
                    infos[spec["label"]] = resumed_info
                    log.warning(
                        "[%s] resume: skipping completed panel from %s.",
                        spec["label"],
                        resume_source,
                    )
                    continue
            log.info(
                "[%s] loading %s (stage2_mode=%s, skill_source=%s, "
                "advance_mode=%s, terminator_variant=%s, predictor=%s, "
                "skill_head=%s, terminator=%s).",
                spec["label"],
                spec["policy_path"],
                spec.get("stage2_mode", "prior_or_stage1"),
                spec["skill_source"],
                spec["advance_mode"],
                spec.get("terminator_variant", "state_image"),
                spec.get("external_predictor_model")
                or spec.get("external_skill_model")
                or "unused",
                spec.get("external_predictor_skill_model") or "same checkpoint",
                spec.get("external_terminator_model")
                or spec.get("external_skill_model")
                or "unused",
            )
            # Every checkpoint transition uses the same per-GPU worker lock.
            # Release it before rollout so prepared workers evaluate concurrently.
            with serialized_model_load():
                context = _build_context(spec, cfg, device)
            if device.type == "cuda" and getattr(context["config"], "skillvla_backbone", "pi05").startswith("groot_"):
                # Release checkpoint-loading scratch, without changing resident
                # weights, inference precision, or the paired rollout RNG.
                torch.cuda.empty_cache()
                print(f"GR00T evaluation memory: allocated={torch.cuda.memory_allocated(device) / 2**30:.2f} GiB; "
                      f"reserved={torch.cuda.memory_reserved(device) / 2**30:.2f} GiB", flush=True)
            context["policy"].fullskill_overlay = bool(getattr(cfg.eval, "video_fullskill_overlay", False))
            context["policy"].gripper_signal_enabled = os.environ.get("GRIPPER_SIGNAL", "false").lower() == "true"
            if getattr(cfg.eval, "motion_plan_images", False):
                context["policy"].set_capture_motion_plans(
                    True, cfg.eval.motion_plan_samples_per_skill,
                    independent_base=bool(getattr(cfg.eval, "motion_plan_independent_base", False)),
                )
            attention_capture = None
            try:
                _reset_init_state_ids(envs)
                panel_envs = envs
                if attention_config is not None:
                    attention_capture = AttentionMapCapture(
                        context["policy"], panel_root / "attention_maps", attention_config
                    )
                    attention_capture.attach()

                    def attention_env_factory(factory, suite_name, task_id):
                        def build():
                            attention_capture.start_task(suite_name, task_id)
                            return factory()

                        return build

                    panel_envs = {
                        suite_name: {
                            task_id: attention_env_factory(factory, suite_name, task_id)
                            for task_id, factory in tasks.items()
                        }
                        for suite_name, tasks in envs.items()
                    }
                use_gt = spec["skill_source"] == "gt"
                with torch.no_grad(), (
                    torch.autocast(device_type=device.type)
                    if context["config"].use_amp
                    else nullcontext()
                ):
                    info = eval_policy_all(
                        envs=panel_envs,
                        policy=context["policy"],
                        env_preprocessor=env_preprocessor,
                        env_postprocessor=env_postprocessor,
                        preprocessor=context["preprocessor"],
                        postprocessor=context["postprocessor"],
                        n_episodes=cfg.eval.n_episodes,
                        max_episodes_rendered=cfg.eval.max_videos_per_task,
                        video_frame_stride=cfg.eval.video_frame_stride,
                        video_fps=cfg.eval.video_fps,
                        skill_videos=cfg.eval.skill_videos,
                        presentation_videos=cfg.eval.presentation_videos,
                        raw_videos=cfg.eval.raw_videos,
                        record_skill_transitions=cfg.eval.record_skill_transitions,
                        presentation_video_size=cfg.eval.presentation_video_size,
                        presentation_tint_alpha=cfg.eval.presentation_tint_alpha,
                        videos_dir=panel_root / "videos",
                        return_episode_data=False,
                        start_seed=cfg.seed,
                        paired_policy_rng=True,
                        max_parallel_tasks=cfg.env.max_parallel_tasks,
                        forced_skill_token_sequences_by_task=(oracle_map if use_gt else None),
                        reference_skill_token_sequences_by_task=(None if use_gt else oracle_map),
                        skill_html_dir=(panel_root / "skill_html" if cfg.eval.skill_html else None),
                        skill_html_train_samples=cfg.eval.skill_html_train_samples,
                        skill_html_skill_latents_path=spec["skill_latents_path"],
                        skill_html_raw_dataset_dir=spec["raw_dataset_dir"],
                        skill_html_image_key=cfg.eval.skill_html_image_key,
                        task_descriptions=task_descriptions,
                        collect_goal_predicate_diagnostics=bool(
                            getattr(
                                cfg.eval,
                                "goal_predicate_diagnostics",
                                False,
                            )
                        ),
                    )
                _attach_predictor_diagnostic_summaries(info)
                infos[spec["label"]] = info
                _save_panel_info(panel_root, spec, task_names, cfg, info)
                log.info("[%s] overall=%s", spec["label"], info.get("overall"))
            finally:
                if attention_capture is not None:
                    attention_capture.detach()
                    attention_capture.finish()
                del context
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        _stitch_panels(
            video_panels,
            output_dir / "side_by_side",
            int(os.environ.get("GRID_COLUMNS", "0") or 0),
            task_names=current_task_names,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir = output_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        info_path = metrics_dir / _eval_info_name()
        _write_eval_json(info_path, infos)
        for label, info in infos.items():
            print(f"{label}: {info.get('overall', {})}")
        print("Saved:", info_path)
        _maybe_log_wandb(cfg, infos, specs)
    finally:
        close_envs(envs)


if __name__ == "__main__":
    eval_main()
