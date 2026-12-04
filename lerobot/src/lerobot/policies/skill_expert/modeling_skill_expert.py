"""Stage-1 vision-state-action priors."""

from __future__ import annotations

import copy
import json
import logging
import math
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor, nn

from lerobot.utils.training_performance import (
    cached_training_target, constant_tensor, reuse_training_targets, scalar_metric,
)
from lerobot.configs.policies import PreTrainedConfig
from lerobot.optim.optimizers import split_param_groups_for_muon
from lerobot.policies.pi05.lora import route_plain_to_base
from lerobot.policies.pi05.modeling_pi05 import pad_vector
from lerobot.policies.pi_gemma import (
    GemmaAttention,
    GemmaMLP,
    PiGemmaRMSNorm,
    _gated_residual,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.skillVLA.dataset_skillVLA import (
    SKILL_CANONICAL_ACTION_IS_PAD,
    SKILL_CANONICAL_ACTIONS,
    SKILL_BSPLINE_STATES,
    SKILL_CHUNK_END_STATE,
    SKILL_CHUNK_END_STATE_VALID,
    SKILL_CHUNK_END_FOCUS_UV,
    SKILL_CHUNK_END_FOCUS_VALID,
    SKILL_FOCUS_UV,
    SKILL_FOCUS_VALID,
    SKILL_FOCUS_CLIPPED,
    SKILL_WRIST_FOCUS_UV,
    SKILL_WRIST_FOCUS_VALID,
    SKILL_WRIST_FOCUS_CLIPPED,
    SKILL_END_XYZ,
    SKILL_END_XYZ_VALID,
    SKILL_EXPERT_XYZ_OVERRIDE,
    SKILL_END_STATE,
    SKILL_END_STATE_VALID,
    SKILL_CODE_TRUE,
    SKILL_PREVIOUS_ACTION,
    SKILL_PREVIOUS_ACTION_BOS,
    SKILL_START_STATE,
    SKILL_START_STATE_NORMALIZED,
    SKILL_START_FOCUS_UV,
    SKILL_START_FOCUS_VALID,
    SKILL_EFFECTIVE_DE,
    TERMINATOR_PREDICTOR_START_IMAGE,
    TERMINATOR_PREDICTOR_START_WRIST_IMAGE,
    TERMINATOR_START_STATE,
)
from lerobot.policies.skillVLA.processor_skillVLA import (
    TERMINATOR_PREDICTOR_LANGUAGE_ATTENTION_MASK,
    TERMINATOR_PREDICTOR_LANGUAGE_TOKENS,
    TERMINATOR_START_STATE_NORMALIZED,
)
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    SKILL_FLOW_MODE_LATENT_OVERRIDE,
    SKILL_FLOW_NOISE_OVERRIDE,
)

from .configuration_skill_expert import (
    COND_GEMMA_ARCHITECTURE,
    COND_GEMMA_ARCHITECTURE_REVISION,
    FIXED_VISUAL_BOTTLENECK_ARCHITECTURE,
    FIXED_VISUAL_BOTTLENECK_REVISION,
    FULLSKILL_1_REVISION,
    FULLSKILL_2_REVISION,
    FULLSKILL_VIS_ARCH_LABELS,
    FULLSKILL_VIS_REVISIONS,
    START_VISION_ARCH_LABELS,
    INTERLEAVED_CROSS_ATTENTION,
    LAYERWISE_COND_BOTTLENECK_ARCHITECTURE,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_1_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_2_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_3_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_5_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_6_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_7_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_DEDICATED_REVISION,
    LAYERWISE_COND_BOTTLENECK_CORE_EXIT_REVISION,
    LAYERWISE_COND_BOTTLENECK_LATENT_UV_REVISION,
    LAYERWISE_COND_BOTTLENECK_LATENT_XYZ_REVISION,
    LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_REVISION,
    LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_TERMINATION_REVISION,
    EXPERT_END_POSE_XYZ_COND_UV_ARCH_PREFIXES,
    LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_EXPERT_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_NORM_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_BOTH_GOAL_FREE_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_1_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_2_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_3_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_4_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_5_REVISION,
    LIT_CHUNK_END_POSE_ARCH_LABELS,
    LIT_COND_END_GOAL_ARCH_LABELS,
    LIT_END_ONLY_GOAL_ARCH_LABELS,
    LIT_START_END_GOAL_ARCH_LABELS,
    WRIST_GOAL_NORMALIZED_ARCH_PREFIXES,
    WRIST_PATCH_ALIGN_ARCH_PREFIXES,
    SKILL_START_CONDITIONED_ARCH_PREFIXES,
    SKILL_START_END_GOAL_ARCH_PREFIXES,
    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_REVISION,
    SKILL_DELTA_GOAL_ARCH_PREFIXES,
    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_SKILL_DELTA_REVISION,
    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_REVISION,
    SKILL_COND_XYZ_COND_UV_ARCH_PREFIXES,
    WRIST_ONLY_ARCH_PREFIXES,
    LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_REVISION,
    XYZ_COND_UV_ARCH_PREFIXES,
    LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_COND_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_REVISION,
    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_TERMINATION_REVISION,
    LAYERWISE_COND_BOTTLENECK_REVISION,
    LAYERWISE_COND_BOTTLENECK_UV_REVISION,
    LATE_VISUAL_BOTTLENECK_REVISION,
    SkillExpertConfig,
    RESIDUAL_PATCH_ARCH_LABELS,
    RESIDUAL_PATCH_REVISION,
    DIRECT_PATCH_ARCH_LABELS,
    DIRECT_PATCH_REVISION,
    is_arch2_label,
    normalize_conditioning_route,
)
from .cond_gemma import CondGemmaSkillExpert
from .fullskill_vision import FullskillVisSkillExpert
from .residual_skill_expert import ResidualPatchSkillExpert
from .direct_skill_expert import DirectPatchSkillExpert
from .fixed_visual_bottleneck import (
    FixedVisualBottleneckSkillExpert,
    LateVisualBottleneckSkillExpert,
)
from .layerwise_cond_bottleneck import (
    BottleneckUVAlignedCoreExitLayerwiseCondBottleneckSkillExpert,
    BottleneckXYZAlignedCoreExitLayerwiseCondBottleneckSkillExpert,
    Both1SkillExpert,
    Both2SkillExpert,
    Both3SkillExpert,
    Fullskill2SkillExpert,
    Both4SkillExpert,
    Both5SkillExpert,
    BothLIT1SkillExpert,
    BothLIT2SkillExpert,
    BothLIT3SkillExpert,
    BothLIT4SkillExpert,
    BothLIT5SkillExpert,
    BothLIT6SkillExpert,
    BothLIT7SkillExpert,
    BothLIT4DedicatedSkillExpert,
    CoreExitLayerwiseCondBottleneckSkillExpert,
    LayerwiseCondBottleneckSkillExpert,
    UVAlignedCoreExitLayerwiseCondBottleneckSkillExpert,
    UVConditionedBottleneckXYZSkillExpert,
    UVConditionedBottleneckXYZTerminationSkillExpert,
    XYZConditionedBottleneckUVExpertEndPoseSkillExpert,
    WristSkillDeltaGoalAlignSkillExpert,
    WristSkillDeltaGoalBridgeProprioAlignSkillExpert,
    WristSkillDeltaGoalBridgeProprioSkillExpert,
    WristSkillDeltaGoalSkillExpert,
    WristSkillStartEndGoalBridgeProprioAlignSkillExpert,
    WristSkillStartEndGoalBridgeProprioSkillExpert,
    WristOnlyLIT1SkillExpert,
    WristOnlyLIT2SkillExpert,
    WristOnlyLIT3SkillExpert,
    WristOnlyLIT4SkillExpert,
    WristOnlyLIT5SkillExpert,
    XYZSkillConditionedBottleneckUVExpertEndPoseSkillExpert,
    XYZSkillConditionedBottleneckUVExpertSkillDeltaSkillExpert,
    XYZSkillConditionedBottleneckUVSkillExpert,
    XYZConditionedBottleneckUVSkillExpert,
    WristSkillEndPoseLayerwiseCondBottleneckSkillExpert,
    WristSkillEndPoseTerminationSkillExpert,
    WristEndPoseLayerwiseCondBottleneckSkillExpert,
    WristEndPoseTerminationSkillExpert,
    WristCondSkillEndPoseLayerwiseCondBottleneckSkillExpert,
    WristCondSkillEndPoseTerminationSkillExpert,
    WristCondSkillEndPoseExpertSkillLayerwiseCondBottleneckSkillExpert,
    WristCondSkillEndPoseExpertSkillTerminationSkillExpert,
    WristOnly1SkillExpert,
    WristOnly2SkillExpert,
)
from .modeling_utils import (
    build_fsq_image_only_terminator,
    build_fsq_terminator,
    build_trainable_fsq_terminator,
    load_raw_state_dict,
)
from .modeling_skill_predictor import FrozenVLMSkillPredictor
from .wrist_patch_alignment import wrist_patch_alignment_loss
from .wrist_patch_target import WristCamera, camera_for_batch, patch_labels
from lerobot.policies.skillVLA.calibrated_targets import rectified_patch_labels

log = logging.getLogger(__name__)


def _default_architecture_revision(label: str, architecture: str) -> str:
    """Infer legacy checkpoint revisions when config.json omitted the field."""
    if label in DIRECT_PATCH_ARCH_LABELS:
        return DIRECT_PATCH_REVISION
    if label in RESIDUAL_PATCH_ARCH_LABELS:
        return RESIDUAL_PATCH_REVISION
    if label in FULLSKILL_VIS_REVISIONS:
        return FULLSKILL_VIS_REVISIONS[label]
    revisions = (
        ("fullskill_1", FULLSKILL_1_REVISION),
        ("fullskill_2", FULLSKILL_2_REVISION),
        # Before "arch2"/"arch1": prefixes are matched in order.
        ("wristonly_lit_1", LAYERWISE_COND_BOTTLENECK_WRIST_LIT_1_REVISION),
        ("both_lit_1", LAYERWISE_COND_BOTTLENECK_BOTH_LIT_1_REVISION),
        ("wristonly_lit_2", LAYERWISE_COND_BOTTLENECK_WRIST_LIT_2_REVISION),
        ("both_lit_2", LAYERWISE_COND_BOTTLENECK_BOTH_LIT_2_REVISION),
        ("wristonly_lit_3", LAYERWISE_COND_BOTTLENECK_WRIST_LIT_3_REVISION),
        ("both_lit_3", LAYERWISE_COND_BOTTLENECK_BOTH_LIT_3_REVISION),
        ("wristonly_lit_4", LAYERWISE_COND_BOTTLENECK_WRIST_LIT_4_REVISION),
        ("both_lit_4_dedicated", LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_DEDICATED_REVISION),
        ("both_lit_4", LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_REVISION),
        ("wristonly_lit_5", LAYERWISE_COND_BOTTLENECK_WRIST_LIT_5_REVISION),
        ("both_lit_5", LAYERWISE_COND_BOTTLENECK_BOTH_LIT_5_REVISION),
        ("both_lit_6", LAYERWISE_COND_BOTTLENECK_BOTH_LIT_6_REVISION),
        ("both_lit_7", LAYERWISE_COND_BOTTLENECK_BOTH_LIT_7_REVISION),
        ("wristonly_2", LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION),
        ("both_2", LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION),
        ("both_3", LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION),
        ("both_4", LAYERWISE_COND_BOTTLENECK_BOTH_GOAL_FREE_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION),
        ("both_5", LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION),
        ("wristonly_1", LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_ALIGN_REVISION),
        ("both_1", LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_ALIGN_REVISION),
        ("arch20", LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_REVISION),
        ("arch19", LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_SKILL_DELTA_REVISION),
        ("arch18_align_norm", LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_NORM_REVISION),
        ("arch18_align", LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION),
        ("arch17_align", LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_ALIGN_REVISION),
        ("arch16_align", LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_ALIGN_REVISION),
        ("arch18", LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_REVISION),
        ("arch17", LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_REVISION),
        ("arch16", LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_REVISION),
        ("arch15", LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_END_POSE_REVISION),
        ("arch14", LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_EXPERT_END_POSE_REVISION),
        ("arch13", LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_REVISION),
        ("arch12_2", LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_TERMINATION_REVISION),
        ("arch12_1", LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_REVISION),
        ("arch11_2", LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_TERMINATION_REVISION),
        ("arch11_1", LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_REVISION),
        ("arch10_2", LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_COND_TERMINATION_REVISION),
        ("arch10_1", LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_REVISION),
        ("arch9_2", LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_TERMINATION_REVISION),
        ("arch9_1", LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_REVISION),
        ("arch8_2", LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_TERMINATION_REVISION),
        ("arch8_1", LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_REVISION),
        ("arch7", LAYERWISE_COND_BOTTLENECK_LATENT_XYZ_REVISION),
        ("arch6", LAYERWISE_COND_BOTTLENECK_LATENT_UV_REVISION),
        ("arch5", LAYERWISE_COND_BOTTLENECK_UV_REVISION),
        ("arch4", LAYERWISE_COND_BOTTLENECK_CORE_EXIT_REVISION),
        ("arch3", LAYERWISE_COND_BOTTLENECK_REVISION),
        ("arch2", LATE_VISUAL_BOTTLENECK_REVISION),
    )
    for prefix, revision in revisions:
        if label.startswith(prefix):
            return revision
    return (
        FIXED_VISUAL_BOTTLENECK_REVISION
        if architecture == FIXED_VISUAL_BOTTLENECK_ARCHITECTURE
        else COND_GEMMA_ARCHITECTURE_REVISION
    )


def _map_pi05_cond_key(
    key: str, *, include_predictor_vlm: bool = False
) -> str | None:
    """Original skillVLA_real pi0.5 -> condition-Gemma mapping."""
    key = key.removeprefix('model.')  # Current official LeRobot pi05_droid export.
    expert_prefix = "paligemma_with_expert.gemma_expert."
    if key.startswith(expert_prefix):
        suffix = key[len(expert_prefix) :]
        if suffix.startswith("lm_head"):
            return None
        return f"model.gemma_expert.{suffix}"
    vlm_prefix = "paligemma_with_expert.paligemma.model."
    if include_predictor_vlm and key.startswith(vlm_prefix):
        return "model.skill_predictor.vlm." + key.removeprefix(vlm_prefix)
    if key.startswith("paligemma_with_expert."):
        return None
    for projection in (
        "action_in_proj.",
        "action_out_proj.",
        "time_mlp_in.",
        "time_mlp_out.",
    ):
        if key.startswith(projection):
            return f"model.{key}"
    if key.startswith("action_time_mlp_in."):
        return "model.time_mlp_in." + key.removeprefix("action_time_mlp_in.")
    if key.startswith("action_time_mlp_out."):
        return "model.time_mlp_out." + key.removeprefix("action_time_mlp_out.")
    return None


def _map_pi05_key(
    key: str,
    *,
    architecture: str = COND_GEMMA_ARCHITECTURE,
    vision_conditioning_mode: str = INTERLEAVED_CROSS_ATTENTION,
    include_predictor_vlm: bool = False,
) -> str | None:
    """Map the shared pi0.5 Action Expert into a supported Stage-1 policy."""
    del vision_conditioning_mode  # retained in the signature for Stage-2 callers
    if architecture not in {
        COND_GEMMA_ARCHITECTURE,
        FIXED_VISUAL_BOTTLENECK_ARCHITECTURE,
        LAYERWISE_COND_BOTTLENECK_ARCHITECTURE,
    }:
        raise ValueError(
            f"Unsupported Stage-1 architecture {architecture!r}."
        )
    return _map_pi05_cond_key(key, include_predictor_vlm=include_predictor_vlm)


def _map_pi05_condition_vlm_key(key: str) -> str | None:
    key = key.removeprefix('model.')
    prefix = "paligemma_with_expert.paligemma.model."
    return "model.cond_encoder.vlm." + key.removeprefix(prefix) if key.startswith(prefix) else None


def _build_state_dict(
    raw: dict,
    *,
    architecture: str,
    vision_conditioning_mode: str = INTERLEAVED_CROSS_ATTENTION,
    include_predictor_vlm: bool = False,
    include_condition_vlm: bool = False,
) -> tuple[dict, bool]:
    is_pi05 = any(key.removeprefix('model.').startswith("paligemma_with_expert.") for key in raw)
    if is_pi05:
        raw = {key.removeprefix('model.'): value for key, value in raw.items()}
        mapped = {}
        for key, value in raw.items():
            mapped_key = _map_pi05_key(
                key,
                architecture=architecture,
                vision_conditioning_mode=vision_conditioning_mode,
                include_predictor_vlm=include_predictor_vlm,
            )
            if mapped_key is not None:
                mapped[mapped_key] = value
            condition_key = _map_pi05_condition_vlm_key(key) if include_condition_vlm else None
            if condition_key is not None:
                mapped[condition_key] = value
        predictor_embed = "model.skill_predictor.vlm.language_model.embed_tokens.weight"
        pi05_lm_head = "paligemma_with_expert.paligemma.lm_head.weight"
        if (
            include_predictor_vlm
            and predictor_embed not in mapped
            and pi05_lm_head in raw
        ):
            mapped[predictor_embed] = raw[pi05_lm_head].clone()
        condition_embed = "model.cond_encoder.vlm.language_model.embed_tokens.weight"
        if include_condition_vlm and condition_embed not in mapped and pi05_lm_head in raw:
            mapped[condition_embed] = raw[pi05_lm_head]
        return mapped, True
    # Native SkillExpert checkpoints historically stored the action model
    # without its policy-level ``model.`` prefix, so legacy tensors still need
    # that prefix restored here.  Optional policy-level modules, however, are
    # already saved at their true root and must not be moved under ``model``.
    policy_root_prefixes = ("newtask_dsbc_head.",)
    return {
        (
            key
            if key.startswith(("model.", *policy_root_prefixes))
            else f"model.{key}"
        ): value
        for key, value in raw.items()
    }, False


def _load_pretrained_state_dict(
    path: str | Path,
    kwargs: dict,
    *,
    architecture: str,
    vision_conditioning_mode: str = INTERLEAVED_CROSS_ATTENTION,
    include_predictor_vlm: bool = False,
    include_condition_vlm: bool = False,
) -> tuple[dict, bool] | None:
    """Selectively load the pi0.5 action prior and optional frozen predictor VLM."""
    local_path = Path(path)
    safetensors_path = local_path if local_path.is_file() else local_path / "model.safetensors"
    if safetensors_path.is_file():
        from safetensors import safe_open  # noqa: PLC0415

        with safe_open(str(safetensors_path), framework="pt", device="cpu") as checkpoint:
            keys = list(checkpoint.keys())
            is_pi05 = any(key.removeprefix('model.').startswith("paligemma_with_expert.") for key in keys)
            if is_pi05:
                source_keys = {key.removeprefix('model.'): key for key in keys}
                mapped = {}
                for key in keys:
                    mapped_key = _map_pi05_key(
                        key,
                        architecture=architecture,
                        vision_conditioning_mode=vision_conditioning_mode,
                        include_predictor_vlm=include_predictor_vlm,
                    )
                    condition_key = _map_pi05_condition_vlm_key(key) if include_condition_vlm else None
                    if mapped_key is not None or condition_key is not None:
                        value = checkpoint.get_tensor(key)
                        if mapped_key is not None:
                            mapped[mapped_key] = value
                        if condition_key is not None:
                            mapped[condition_key] = value
                predictor_embed = (
                    "model.skill_predictor.vlm.language_model.embed_tokens.weight"
                )
                pi05_lm_head = "paligemma_with_expert.paligemma.lm_head.weight"
                if (
                    include_predictor_vlm
                    and predictor_embed not in mapped
                    and pi05_lm_head in source_keys
                ):
                    mapped[predictor_embed] = checkpoint.get_tensor(source_keys[pi05_lm_head])
                condition_embed = "model.cond_encoder.vlm.language_model.embed_tokens.weight"
                if include_condition_vlm and condition_embed not in mapped and pi05_lm_head in source_keys:
                    mapped[condition_embed] = checkpoint.get_tensor(source_keys[pi05_lm_head])
                return mapped, True

    raw = load_raw_state_dict(path, kwargs)
    return None if raw is None else _build_state_dict(
        raw,
        architecture=architecture,
        vision_conditioning_mode=vision_conditioning_mode,
        include_predictor_vlm=include_predictor_vlm,
        include_condition_vlm=include_condition_vlm,
    )


def _allowed_pi05_missing_key(key: str, config: SkillExpertConfig) -> bool:
    """Return whether a target tensor is intentionally new relative to pi0.5."""
    if config.uses_pi05_vlm_vision and key.startswith("model.cond_encoder.vlm."):
        return False
    if config.vlm_termination_enabled and key.startswith("model.vlm_termination_head."):
        return True
    if config.uses_detached_termination_bottleneck and key.startswith("model.vlm_termination_bottleneck."):
        return True
    if config.uses_dual_bottleneck and key.startswith("model.lower_"):
        return True
    if config.dual_uses_start_proprio and key.startswith("model.start_proprio_condition."):
        return True
    if config.uses_motion_window and key.startswith((
        "model.residual_action_head.", "model.bridge_proprio_condition.",
        "model.start_pose_condition.", "model.end_pose_condition.",
        "model.cond_skill_condition.", "model.cond_end_pose_condition.",
        "model.agent_patch_align_head.", "model.visual_align_bridge_attention.",
        "model.visual_align_bridge_gates",
    )):
        return True
    if key.startswith(
        (
            "model.dino.",
            "model.image_proj.",
            "model.state_proj.",
            "model.skill_proj.",
            "model.mode_latent_mlp.",
            "model.mode_latent_gain",
        )
    ):
        return True
    if (
        config.architecture
        in {COND_GEMMA_ARCHITECTURE, LAYERWISE_COND_BOTTLENECK_ARCHITECTURE}
        and key.startswith("model.cond_encoder.")
    ):
        return True
    if config.architecture == LAYERWISE_COND_BOTTLENECK_ARCHITECTURE and key.startswith(
        (
            "model.layerwise_latent_queries",
            "model.layerwise_condition_memory_norm.",
            "model.layerwise_condition_readers.",
            "model.visual_bridge_query_norm.",
            "model.visual_bridge_attention.",
            "model.visual_bridge_gates",
        )
    ):
        return True
    if config.architecture_label.startswith(("arch5", "arch6", *XYZ_COND_UV_ARCH_PREFIXES)) and key.startswith(
        (
            "model.focus_uv_token_norm.",
            "model.focus_uv_token_score.",
            "model.focus_uv_head.",
        )
    ):
        return True
    if config.architecture_label.startswith(("arch7", "arch8_1", "arch8_2")) and key.startswith(
        (
            "model.end_xyz_token_norm.",
            "model.end_xyz_token_score.",
            "model.end_xyz_head.",
        )
    ):
        return True
    if config.architecture_label.startswith(("arch8_1", "arch8_2")) and key.startswith(
        "model.focus_uv_condition."
    ):
        return True
    if config.architecture_label.startswith(XYZ_COND_UV_ARCH_PREFIXES) and key.startswith(
        "model.end_xyz_condition."
    ):
        return True
    if config.architecture_label.startswith(EXPERT_END_POSE_XYZ_COND_UV_ARCH_PREFIXES) and key.startswith(
        "model.end_pose_condition."
    ):
        return True
    if config.architecture_label.startswith(SKILL_COND_XYZ_COND_UV_ARCH_PREFIXES) and key.startswith("model.cond_skill_condition."):
        return True
    if config.architecture_label.startswith(("arch8_2", "arch9_2", "arch10_2", "arch11_2", "arch12_2")) and key.startswith(
        ("model.termination_token_norm.", "model.termination_token_score.", "model.termination_head.")
    ):
        return True
    if config.architecture_label.startswith(("arch9_1", "arch9_2")) and key.startswith(
        ("model.cond_skill_condition.", "model.end_pose_condition.")
    ):
        return True
    if config.architecture_label.startswith(("arch10_1", "arch10_2")) and key.startswith(
        "model.end_pose_condition."
    ):
        return True
    if config.architecture_label.startswith(("arch11_1", "arch11_2", *SKILL_START_CONDITIONED_ARCH_PREFIXES)) and key.startswith(
        ("model.cond_skill_condition.", "model.cond_end_pose_condition.", "model.end_pose_condition.")
    ):
        return True
    if config.architecture_label.startswith(("arch17", "arch18")) and key.startswith("model.bridge_proprio_condition."):
        return True
    if config.architecture_label.startswith("arch18") and key.startswith("model.start_pose_condition."):
        return True
    # The alignment head is training-only, so a pi05 warm start never carries it.
    if config.trains_agent_end_state_prediction and key.startswith("model.agent_end_state_head."):
        return True
    if config.uses_gemma_xyz_readout and key.startswith(("model.xyz_readout_token", "model.xyz_uv_token.")):
        return True
    if config.uses_separate_vision_tower_xyz and key.startswith("model.vision_tower_xyz_head."):
        return True
    if config.uses_expert_uv_and_xyz and key.startswith("model.expert_uv_condition."):
        return True
    if config.architecture_label.startswith(WRIST_PATCH_ALIGN_ARCH_PREFIXES) and key.startswith(
        "model.wrist_patch_align_head."
    ):
        return True
    if config.architecture_label == "fullskill_2" and key.startswith("model.wrist_patch_align_head."):
        return True
    if config.architecture_label in {"both_1", "both_2", "both_3", "both_4", "both_5", "both_lit_7", "fullskill_1", "fullskill_2", *START_VISION_ARCH_LABELS} and key.startswith(
        "model.agent_patch_align_head."
    ):
        return True
    if config.architecture_label in {"wristonly_2", "both_2", "both_3", "both_4", "both_lit_7", "both_lit_4_dedicated", "fullskill_1", "fullskill_2", *START_VISION_ARCH_LABELS} and key.startswith(
        ("model.visual_align_bridge_attention.", "model.visual_align_bridge_gates")
    ):
        return True
    if config.architecture_label in {"both_3", "both_4", "both_5", "fullskill_1", "fullskill_2"} and key.startswith(
        ("model.bridge_proprio_condition.", "model.start_pose_condition.")
    ):
        return True
    if config.architecture_label.startswith(("arch12_1", "arch12_2", "wristonly_1", "wristonly_2", "both_1", "both_2")) and key.startswith(
        ("model.cond_skill_condition.", "model.cond_end_pose_condition.")
    ):
        return True
    if config.architecture_label in LIT_CHUNK_END_POSE_ARCH_LABELS and key.startswith(
        (
            "model.cond_skill_condition.",
            "model.end_pose_condition.",
            "model.start_pose_condition.",
            "model.bridge_proprio_condition.",
            "model.chunk_end_state_token_norm.",
            "model.chunk_end_state_token_score.",
            "model.chunk_end_state_head.",
        )
    ):
        return True
    if config.architecture_label in LIT_COND_END_GOAL_ARCH_LABELS and key.startswith(
        "model.cond_end_pose_condition."
    ):
        return True
    if config.architecture_label in START_VISION_ARCH_LABELS and key.startswith(
        ("model.start_bridge_query_norm.", "model.start_bridge_attention.", "model.start_bridge_gate",
         "model.start_align_bridge_attention.", "model.start_align_bridge_gate")
    ):
        return True
    if config.architecture_label in {"both_lit_7", *START_VISION_ARCH_LABELS} and key.startswith(
        ("model.cond_skill_condition.", "model.end_pose_condition.", "model.start_pose_condition.")
    ):
        return True
    if config.architecture_label.startswith("fullskill_vis_2_") and key.startswith("model.bridge_proprio_condition."):
        return True
    if config.uses_bspline_plan and key.startswith("model.bspline_"):
        return True
    if (config.architecture_label.startswith(("fullskill_bspline_2_", "fullskill_bspline_3_", "fullskill_bspline_6_")) or getattr(config, "uses_top_uv_goal", False)) and key.startswith("model.bridge_proprio_condition."):
        return True
    if config.architecture == FIXED_VISUAL_BOTTLENECK_ARCHITECTURE and key.startswith(
        (
            "model.visual_camera_embedding",
            "model.visual_bottleneck_queries",
            "model.visual_bottleneck_attention.",
            "model.visual_bottleneck_norm.",
            "model.visual_state_film.",
            "model.visual_bridge_query_norm.",
            "model.visual_bridge_attention.",
            "model.visual_bridge_gates",
        )
    ):
        return True
    if config.uses_skill_predictor and (
        key.startswith(
            (
                "model.skill_predictor.reader.",
                "model.skill_predictor.head.",
                "model.skill_predictor.focus_uv_reader.",
                "model.skill_predictor.focus_uv_skill_projection.",
                "model.skill_predictor.focus_uv_head.",
                "model.skill_predictor.end_state_reader.",
                "model.skill_predictor.end_state_skill_projection.",
                "model.skill_predictor.end_state_head.",
                "model.skill_predictor.previous_skill_projection.",
                "model.skill_predictor.previous_skill_bos",
                "model.skill_predictor.start_proprio_skill_projection.",
                "model.skill_predictor.start_proprio_end_state_projection.",
            )
        )
        or ".adapters.skill." in key
    ):
        return True
    return config.train_terminator and key.startswith("model.fsq_term_train.")


_PREDICTOR_CHECKPOINT_CONTRACT_FIELDS = (
    "bimanual_spatial_auxiliary",
    "skill_vocab_size",
    "skill_fsq_levels",
    "skill_predictor_vlm_variant",
    "skill_predictor_image_size",
    "skill_predictor_uv_coordinate_frame",
    "skill_predictor_reader_tokens",
    "skill_predictor_reader_depth",
    "skill_predictor_reader_heads",
    "skill_predictor_all_layers",
    "skill_predictor_freeze_vlm",
    "skill_predictor_train_vision_encoder",
    "skill_predictor_detach_vlm",
    "skill_predictor_lora",
    "skill_predictor_lora_targets",
    "skill_predictor_lora_rank",
    "skill_predictor_lora_alpha",
    "skill_predictor_lora_dropout",
    "skill_predictor_deadzone_frac",
    "skill_predictor_attend_image",
    "skill_predictor_attend_language",
    "skill_predictor_focus_uv_enabled",
    "skill_predictor_end_state_mode",
    "skill_predictor_mode",
    "skill_predictor_mode_schema",
    "skill_predictor_end_state_dim",
    "skill_predictor_start_proprio",
    "skill_predictor_start_proprio_dim",
    "tokenizer_max_length",
)
# How the predictor's VLM adapts -- co-trained, frozen, or frozen behind LoRA -- changes no tensor
# shape outside the adapters themselves, so a NewTask FT run is allowed to re-choose it when warm
# starting (see _ft_predictor_vlm_override). Stage-1 inference still demands an exact match: it has
# to rebuild the very module the checkpoint stores.
_PREDICTOR_VLM_ADAPTATION_FIELDS = (
    "skill_predictor_freeze_vlm",
    "skill_predictor_train_vision_encoder",
    "skill_predictor_detach_vlm",
    "skill_predictor_lora",
    "skill_predictor_lora_targets",
    "skill_predictor_lora_rank",
    "skill_predictor_lora_alpha",
    "skill_predictor_lora_dropout",
)
_PREDICTOR_CHECKPOINT_DEFAULTS = {
    "skill_predictor_uv_coordinate_frame": "native_corner",
    "bimanual_spatial_auxiliary": False,
    # Backward compatibility for predictor checkpoints created before the
    # full-VLM and focus-UV probes existed.
    "skill_predictor_freeze_vlm": True,
    "skill_predictor_train_vision_encoder": False,
    "skill_predictor_focus_uv_enabled": False,
    "skill_predictor_end_state_mode": "off",
    "skill_predictor_mode": "mode1",
    "skill_predictor_end_state_dim": 8,
    "skill_predictor_start_proprio": False,
    "skill_predictor_start_proprio_dim": 8,
}


def _predictor_contract_value(source: dict, field: str):
    if field in {"skill_predictor_mode", "skill_predictor_mode_schema"}:
        from lerobot.configs.skill_predictor_modes import migrate_predictor_config
        return migrate_predictor_config(source, required=True)[field]
    if field in source:
        return source[field]
    return _PREDICTOR_CHECKPOINT_DEFAULTS.get(field)
# Skill geometry is tied to the dataset/FSQ codebook the target was trained on,
# so it must match on both overlay paths.
_PREDICTOR_SKILL_GEOMETRY_FIELDS = ("skill_vocab_size", "skill_fsq_levels")
# The remaining fields only describe the predictor module's own shape. When the
# target owns no predictor they are unused defaults, so a predictor-free target
# adopts them from the source checkpoint instead of imposing its own.
_PREDICTOR_MODULE_FIELDS = tuple(
    field
    for field in _PREDICTOR_CHECKPOINT_CONTRACT_FIELDS
    if field not in _PREDICTOR_SKILL_GEOMETRY_FIELDS
)


def _is_learned_predictor_key(key: str) -> bool:
    """The pi0.5 predictor base is already loaded; overlay learned Stage-1 parts."""
    return key.startswith(
        (
            "reader.",
            "head.",
            "focus_uv_reader.",
            "focus_uv_skill_projection.",
            "focus_uv_head.",
            "end_state_reader.",
            "end_state_skill_projection.",
            "end_state_head.",
            "previous_skill_projection.",
            "previous_skill_bos",
            "start_proprio_skill_projection.",
            "start_proprio_end_state_projection.",
        )
    ) or ".adapters.skill." in key


def _load_learned_predictor_parameters(
    predictor: FrozenVLMSkillPredictor,
    checkpoint_path: str | Path,
) -> int:
    """Copy only reader/head/skill-LoRA tensors without materializing a 4B checkpoint."""
    from safetensors import safe_open  # noqa: PLC0415

    path = Path(checkpoint_path)
    weights_path = path if path.is_file() else path / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Stage-1 predictor weights not found: {weights_path}")

    prefix = "model.skill_predictor."
    target_state = predictor.state_dict()
    expected = {key for key in target_state if _is_learned_predictor_key(key)}
    with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
        source = {
            key.removeprefix(prefix)
            for key in checkpoint.keys()
            if key.startswith(prefix)
            and _is_learned_predictor_key(key.removeprefix(prefix))
        }
        missing = expected - source
        unexpected = source - expected
        if missing or unexpected:
            raise RuntimeError(
                "Stage-1 predictor tensor mismatch: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        loadable = expected & source
        with torch.no_grad():
            for key in sorted(loadable):
                value = checkpoint.get_tensor(prefix + key)
                target = target_state[key]
                if value.shape != target.shape:
                    raise RuntimeError(
                        f"Stage-1 predictor shape mismatch for {key}: "
                        f"checkpoint={tuple(value.shape)}, model={tuple(target.shape)}"
                    )
                target.copy_(value.to(device=target.device, dtype=target.dtype))
    return len(loadable)


def _load_skill_head_parameters(
    predictor: FrozenVLMSkillPredictor,
    checkpoint_path: str | Path,
) -> int:
    """Overlay only the discrete-skill reader/head from one predictor checkpoint."""
    from safetensors import safe_open  # noqa: PLC0415

    path = Path(checkpoint_path)
    weights_path = path if path.is_file() else path / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Stage-1 predictor weights not found: {weights_path}")

    prefix = "model.skill_predictor."
    skill_prefixes = ("reader.", "head.", "previous_skill_projection.", "previous_skill_bos")
    target_state = predictor.state_dict()
    expected = {
        key for key in target_state if key.startswith(skill_prefixes)
    }
    with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
        source = {
            key.removeprefix(prefix)
            for key in checkpoint.keys()
            if key.startswith(prefix)
            and key.removeprefix(prefix).startswith(skill_prefixes)
        }
        missing = expected - source
        unexpected = source - expected
        if missing or unexpected:
            raise RuntimeError(
                "Stage-1 predictor skill-head tensor mismatch: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        with torch.no_grad():
            for key in sorted(expected):
                value = checkpoint.get_tensor(prefix + key)
                target = target_state[key]
                if value.shape != target.shape:
                    raise RuntimeError(
                        f"Stage-1 predictor skill-head shape mismatch for {key}: "
                        f"checkpoint={tuple(value.shape)}, model={tuple(target.shape)}"
                    )
                target.copy_(value.to(device=target.device, dtype=target.dtype))
    return len(expected)


def _load_complete_predictor_parameters(
    predictor: FrozenVLMSkillPredictor,
    checkpoint_path: str | Path,
    *,
    allowed_missing_substrings: tuple[str, ...] = (),
    ignored_source_substrings: tuple[str, ...] = (),
) -> int:
    """Load one complete predictor without materializing unrelated Stage-1 tensors."""
    from safetensors import safe_open  # noqa: PLC0415

    path = Path(checkpoint_path)
    weights_path = path if path.is_file() else path / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Stage-1 predictor weights not found: {weights_path}")

    prefix = "model.skill_predictor."
    target_state = predictor.state_dict()
    expected = set(target_state)
    with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
        source_names = {
            key.removeprefix(prefix)
            for key in checkpoint.keys()
            if key.startswith(prefix)
            and not any(marker in key for marker in ignored_source_substrings)
        }
        # A predictor that gained LoRA keeps its pretrained projections under ``<name>.base.*``,
        # while a checkpoint trained without LoRA has the plain ``<name>.*``. Routing them across
        # is what lets an FT run add adapters to inherited weights; without it every wrapped
        # projection would read as missing and silently stay at random init.
        routed, routed_count = route_plain_to_base(
            {name: name for name in source_names}, expected
        )
        source = set(routed)
        missing = {
            key
            for key in expected - source
            if not any(marker in key for marker in allowed_missing_substrings)
        }
        unexpected = source - expected
        if missing or unexpected:
            raise RuntimeError(
                "Complete Stage-1 predictor tensor mismatch: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        loadable = expected & source
        with torch.no_grad():
            for key in sorted(loadable):
                value = checkpoint.get_tensor(prefix + routed[key])
                target = target_state[key]
                if value.shape != target.shape:
                    raise RuntimeError(
                        f"Stage-1 predictor shape mismatch for {key}: "
                        f"checkpoint={tuple(value.shape)}, model={tuple(target.shape)}"
                    )
                target.copy_(value.to(device=target.device, dtype=target.dtype))
    if routed_count:
        log.info(
            "Routed %d plain predictor tensors into their LoRA-wrapped slots.", routed_count
        )
    return len(loadable)


def _load_complete_terminator_parameters(
    terminator: nn.Module,
    checkpoint_path: str | Path,
    *,
    prefix: str = "model.fsq_term_train.",
    label: str = "terminator",
) -> int:
    """Load one complete co-trained terminator without unrelated Stage-1 tensors."""
    from safetensors import safe_open  # noqa: PLC0415

    path = Path(checkpoint_path)
    weights_path = path if path.is_file() else path / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Stage-1 terminator weights not found: {weights_path}")

    target_state = terminator.state_dict()
    expected = set(target_state)
    with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
        source = {
            key.removeprefix(prefix)
            for key in checkpoint.keys()
            if key.startswith(prefix)
        }
        missing = expected - source
        unexpected = source - expected
        if missing or unexpected:
            raise RuntimeError(
                f"Complete Stage-1 {label} tensor mismatch: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        with torch.no_grad():
            for key in sorted(expected):
                value = checkpoint.get_tensor(prefix + key)
                target = target_state[key]
                if value.shape != target.shape:
                    raise RuntimeError(
                        f"Stage-1 {label} shape mismatch for {key}: "
                        f"checkpoint={tuple(value.shape)}, model={tuple(target.shape)}"
                    )
                target.copy_(value.to(device=target.device, dtype=target.dtype))
    return len(expected)


# Modules on the skill-only trajectory route of Arch4--Arch13. NewTask FT
# freezes all of them so the pretrained skill motion stays bit-identical.
# ``end_pose_condition`` is the Expert-side AdaRMS input of Arch9--Arch11 and
# is shared with the skill-only route; the Cond-side ``cond_*``/``*_uv``/
# ``*_xyz`` condition projections are not on that route and stay trainable.
_NEWTASK_FT_FROZEN_SKILL_ROUTE_MODULES = (
    "action_in_proj",
    "action_out_proj",
    "time_mlp_in",
    "time_mlp_out",
    "skill_proj",
    "mode_latent_mlp",
    "end_pose_condition",
    "expert_uv_condition",  # Diffaux6: UV is also a direct prefix Expert input.
    "start_pose_condition",  # Arch18: Expert-side skill-start xyz, shared by both routes
    "start_proprio_condition",  # Dual wovis: fixed skill-start state, shared by both routes.
)


def newtask_ft_skips_skill_flow(config) -> bool:
    """Whether FT omits skill supervision (flow or Bspline) and its targets.

    Frozen Expert layers can pass skill-loss gradients into trainable visual
    bridges/Cond. Explicitly enabling that loss need not unfreeze the Expert.
    The historical unfrozen variants keep their existing opt-out semantics.
    """
    if not bool(getattr(config, "newtask_ft_enabled", False)):
        return False
    # Joint FT still needs the canonical target for Predictor routing even
    # though the ordinary VSA skill-flow objective remains disabled.
    if bool(getattr(config, "newtask_joint_enabled", False)):
        return False
    if bool(getattr(config, "newtask_ft_freeze_expert", False)):
        return not bool(getattr(config, "newtask_ft_skill_flow_loss", False))
    route_trainable = (
        bool(getattr(config, "newtask_ft_unfreeze_action_head", False))
        or bool(getattr(config, "newtask_ft_train_skill_prefix_only", False))
        or bool(getattr(config, "newtask_ft_unfreeze_skill_layers", False))
        or bool(getattr(config, "newtask_ft_full_unfreeze", False))
    )
    return not (route_trainable and bool(getattr(config, "newtask_ft_skill_flow_loss", True)))


def apply_newtask_ft_freeze(model: nn.Module, config: SkillExpertConfig) -> dict[str, int]:
    """Freeze the skill-only route; leave Cond, bottleneck, and bridge layers trainable.

    The Action Expert keeps only its terminal ``visual_bridge_last_n_layers``
    layers trainable, unless ``newtask_ft_freeze_expert`` also freezes them.
    Canonical models without a skill-side visual bridge keep their motion
    prior fixed. Vis/Bspline families can adapt skill-side visual inputs even
    with every Expert layer/head frozen; loss selection is independent.
    Independent-planner skill-core FT additionally opens the last prefix layer
    when it reads start vision, and Action-only I/O/norm; fullskill heads stay frozen.
    Dual-bottleneck skill-core FT keeps the entire prefix frozen, including its
    current-vision-connected layers, and trains only the Expert suffix and Action I/O/norm.
    Skill-prefix-only FT instead opens prefix layers and fullskill I/O/heads,
    while keeping the action suffix/head and shared final norm frozen.
    """
    expert = model.gemma_expert
    depth = int(expert.model.config.num_hidden_layers)
    freeze_expert = bool(getattr(config, "newtask_ft_freeze_expert", False))
    freeze_skill_core = bool(getattr(config, "newtask_ft_freeze_skill_core", False))
    bridge_only = bool(getattr(config, "newtask_ft_train_bridge_layers_and_head", False))
    prefix_only = bool(getattr(config, "newtask_ft_train_skill_prefix_only", False))
    if prefix_only and (
        not getattr(config, "uses_independent_skill_planner", False)
        or getattr(config, "skillvla_backbone", "pi05") != "pi05"
        or any(bool(getattr(config, key, False)) for key in (
            "newtask_ft_freeze_expert", "newtask_ft_freeze_skill_core",
            "newtask_ft_train_bridge_layers_and_head", "newtask_ft_unfreeze_action_head",
            "newtask_ft_unfreeze_skill_layers", "newtask_ft_full_unfreeze", "newtask_joint_enabled",
        ))
    ):
        raise ValueError("newtask_ft_train_skill_prefix_only conflicts with other Expert/head modes or a non-pi05 independent planner.")
    if bridge_only and any(bool(getattr(config, key, False)) for key in (
        "newtask_ft_freeze_expert", "newtask_ft_freeze_skill_core",
        "newtask_ft_unfreeze_skill_layers", "newtask_ft_full_unfreeze", "newtask_joint_enabled",
    )):
        raise ValueError("newtask_ft_train_bridge_layers_and_head conflicts with other Expert freezing modes.")
    bridge_layers = ()
    if bridge_only:
        uses_bridge = getattr(model, "_layer_uses_visual_bridge", None)
        if not callable(uses_bridge):
            raise ValueError("Visual-layer/head FT requires a model exposing its visual bridge connections.")
        bridge_layers = tuple(index for index in range(depth) if uses_bridge(index))
        if not bridge_layers:
            raise ValueError("Visual-layer/head FT requires at least one connected visual bridge layer.")
    if freeze_skill_core and (
        freeze_expert or not getattr(config, "uses_independent_skill_planner", False)
        or getattr(config, "newtask_ft_unfreeze_skill_layers", False)
        or getattr(config, "newtask_ft_full_unfreeze", False)
        or getattr(config, "newtask_joint_enabled", False)
    ):
        raise ValueError("newtask_ft_freeze_skill_core requires independent-planner FT without conflicting unfreezing modes.")
    if freeze_expert and any(bool(getattr(config, key, False)) for key in (
        "newtask_ft_unfreeze_action_head", "newtask_ft_unfreeze_skill_layers", "newtask_ft_full_unfreeze",
    )):
        raise ValueError("newtask_ft_freeze_expert cannot be combined with Expert/head unfreezing.")
    if bool(getattr(config, "newtask_ft_full_unfreeze", False)):
        # Full fine-tuning baseline: the action model keeps its Stage-1 trainability untouched
        # (DINO still follows freeze_vision_encoder; frozen auxiliaries stay frozen).
        return {"frozen_expert_layers": 0, "trainable_expert_layers": depth, "action_head_trainable": 1}
    start = depth - int(config.visual_bridge_last_n_layers)
    # Vanila injects vision at all 18 layers. Freezing the entire Expert is
    # valid even without a separate motion-only prefix (start == 0).
    if not bridge_only and (not 0 <= start < depth or (start == 0 and not freeze_expert)):
        raise ValueError(
            "NewTask FT needs at least one frozen motion-core layer and one "
            f"trainable bridge layer, got depth={depth}, bridge_start={start}."
        )
    expert.requires_grad_(False)
    if prefix_only:
        for layer in expert.model.layers[:start]:
            layer.requires_grad_(True)
    elif bridge_only:
        for index in bridge_layers:
            expert.model.layers[index].requires_grad_(True)
    elif not freeze_expert:
        for layer in expert.model.layers[start:]:
            layer.requires_grad_(True)
    frozen_prefix = start
    if (freeze_skill_core and getattr(config, "uses_skill_prefix_vision", False)
            and not getattr(config, "uses_dual_bottleneck", False)):
        visual_layer = int(model.start_bridge_layer)
        if visual_layer != start - 1:
            raise ValueError("Skill-core FT requires start vision at the last prefix layer.")
        expert.model.layers[visual_layer].requires_grad_(True)
        frozen_prefix = visual_layer
    unfreeze_skill_layers = bool(
        getattr(config, "newtask_ft_unfreeze_skill_layers", False)
    )
    if unfreeze_skill_layers:
        # Adapt every motion-core layer while keeping route input projections
        # frozen. This is narrower than the old full-unfreeze baseline.
        for layer in expert.model.layers[:start]:
            layer.requires_grad_(True)
    for name in _NEWTASK_FT_FROZEN_SKILL_ROUTE_MODULES:
        module = getattr(model, name, None)
        if module is not None:
            module.requires_grad_(False)
    if freeze_skill_core:
        # Independent fullskill flow uses bspline_noise_input, not Action I/O.
        # Preserve its weights while allowing the deployed Action input to adapt.
        model.action_in_proj.requires_grad_(True)
    if prefix_only or bridge_only or getattr(config, "uses_motion_window", False):
        # Preserve direct Expert proprio inputs as well as the shared input route.
        module = getattr(model, "bridge_proprio_condition", None)
        if module is not None:
            module.requires_grad_(False)
    if getattr(config, "uses_bspline_plan", False):
        for name in ("bspline_queries", "bspline_source_norm", "bspline_generator", "bspline_proprio_head",
                     "bspline_learnable_input", "bspline_plan_projection", "bspline_noise_input"):
            module = getattr(model, name, None)
            if module is not None:
                module.requires_grad_(unfreeze_skill_layers or prefix_only)
    mode_latent_gain = getattr(model, "mode_latent_gain", None)
    if mode_latent_gain is not None:
        mode_latent_gain.requires_grad_(False)
    unfreeze_head = bridge_only or freeze_skill_core or bool(getattr(config, "newtask_ft_unfreeze_action_head", False))
    if unfreeze_head:
        # The historical decoding end of BOTH routes: final Expert norm (incl. its AdaRMS dense, i.e. how
        # time / end pose modulate the last hidden) and the action head. Everything upstream of
        # the bridge layers stays frozen. Visual-layer/head FT opens only the output projection.
        if not bridge_only:
            expert.model.norm.requires_grad_(True)
        model.action_out_proj.requires_grad_(True)
    return {
        "frozen_expert_layers": depth - start if prefix_only else depth - len(bridge_layers) if bridge_only else depth if freeze_expert else 0 if unfreeze_skill_layers else frozen_prefix,
        "trainable_expert_layers": start if prefix_only else len(bridge_layers) if bridge_only else 0 if freeze_expert else depth if unfreeze_skill_layers else depth - frozen_prefix,
        "action_head_trainable": int(unfreeze_head),
    }


class _NewTaskDSBCCrossAttention(nn.Module):
    """Gemma-width cross-attention used only by the detached NewTask DSBC reader."""

    def __init__(self, expert_config):
        super().__init__()
        self.num_heads = int(expert_config.num_attention_heads)
        self.num_kv_heads = int(expert_config.num_key_value_heads)
        self.head_dim = int(expert_config.head_dim)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        width = int(expert_config.hidden_size)
        use_bias = bool(expert_config.attention_bias)
        self.q_proj = nn.Linear(width, self.num_heads * self.head_dim, bias=use_bias)
        self.k_proj = nn.Linear(width, self.num_kv_heads * self.head_dim, bias=use_bias)
        self.v_proj = nn.Linear(width, self.num_kv_heads * self.head_dim, bias=use_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, width, bias=use_bias)

    def forward(self, query: Tensor, memory: Tensor) -> Tensor:
        batch, query_tokens = query.shape[:2]
        memory_tokens = memory.shape[1]
        q = self.q_proj(query).view(
            batch, query_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(memory).view(
            batch, memory_tokens, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(memory).view(
            batch, memory_tokens, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        if self.num_kv_groups != 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)
        weights = F.softmax(
            torch.matmul(q, k.transpose(-2, -1)) * self.scaling,
            dim=-1,
            dtype=torch.float32,
        ).to(q.dtype)
        attended = torch.matmul(weights, v).transpose(1, 2).contiguous()
        return self.o_proj(attended.view(batch, query_tokens, -1))


def _identity_adarms(norm: PiGemmaRMSNorm) -> PiGemmaRMSNorm:
    """Zero-init a DSBC residual branch without changing its query at step zero."""
    if norm.dense is None:
        raise ValueError("NewTask DSBC reader norms must be adaptive.")
    nn.init.zeros_(norm.dense.weight)
    nn.init.zeros_(norm.dense.bias)
    return norm


class _NewTaskDSBCBlock(nn.Module):
    """Noise-query self-attention, all-Expert-layer cross-attention, and FFN."""

    def __init__(self, expert_config, layer_index: int):
        super().__init__()
        width = int(expert_config.hidden_size)
        eps = float(expert_config.rms_norm_eps)
        self.self_norm = _identity_adarms(
            PiGemmaRMSNorm(width, eps=eps, cond_dim=width)
        )
        self.self_attn = GemmaAttention(config=expert_config, layer_idx=layer_index)
        self.cross_norm = _identity_adarms(
            PiGemmaRMSNorm(width, eps=eps, cond_dim=width)
        )
        self.cross_attn = _NewTaskDSBCCrossAttention(expert_config)
        self.ffn_norm = _identity_adarms(
            PiGemmaRMSNorm(width, eps=eps, cond_dim=width)
        )
        self.mlp = GemmaMLP(expert_config)

    def forward(
        self,
        hidden: Tensor,
        memory: Tensor,
        reader_condition: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
    ) -> Tensor:
        residual = hidden
        normalized, gate = self.self_norm(hidden, cond=reader_condition)
        attended, _ = self.self_attn(
            normalized,
            attention_mask=None,
            position_embeddings=position_embeddings,
            use_cache=False,
        )
        hidden = _gated_residual(residual, attended, gate)

        residual = hidden
        normalized, gate = self.cross_norm(hidden, cond=reader_condition)
        hidden = _gated_residual(
            residual, self.cross_attn(normalized, memory), gate
        )

        residual = hidden
        normalized, gate = self.ffn_norm(hidden, cond=reader_condition)
        return _gated_residual(residual, self.mlp(normalized), gate)


class _NewTaskDSBCHead(nn.Module):
    """Four-block, all-Expert-layer, per-step FRS-noise reader.

    The recipe deliberately has no public hyperparameters: anchor seed 0,
    four reader blocks, per-step output, and ``5 * tanh`` are the retained
    project DSBC settings. Images/proprio are visible only through detached
    VSA Expert states; no parallel raw-input route is added.
    """

    NUM_BLOCKS = 4
    OUTPUT_BOUND = 5.0
    ANCHOR_SEED = 0

    def __init__(self, config: SkillExpertConfig, expert_config):
        super().__init__()
        width = int(expert_config.hidden_size)
        expert_layers = int(expert_config.num_hidden_layers)
        self.layer_embeddings = nn.Parameter(
            torch.empty(1, expert_layers, 1, width)
        )
        nn.init.normal_(self.layer_embeddings, std=0.02)
        self.blocks = nn.ModuleList(
            _NewTaskDSBCBlock(expert_config, expert_layers + index)
            for index in range(self.NUM_BLOCKS)
        )
        real_action_dim = int(config.output_features[ACTION].shape[0])
        self.output = nn.Linear(width, real_action_dim)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.ANCHOR_SEED)
        self.register_buffer(
            "anchor_noise",
            torch.randn(
                1,
                int(config.chunk_size),
                int(config.max_action_dim),
                generator=generator,
                dtype=torch.float32,
            ),
        )
        self.gradient_checkpointing = bool(config.gradient_checkpointing)

    def forward(
        self,
        final_hidden: Tensor,
        layer_stack: Tensor,
        rotary_embedding: nn.Module,
    ) -> Tensor:
        if layer_stack.ndim != 4:
            raise ValueError(
                "NewTask DSBC Expert stack must have shape [B,L,T,D], got "
                f"{tuple(layer_stack.shape)}."
            )
        memory = layer_stack.detach().to(self.layer_embeddings.dtype)
        memory = memory + self.layer_embeddings
        batch, layers, tokens, width = memory.shape
        memory = memory.reshape(batch, layers * tokens, width)
        hidden = final_hidden.detach().to(memory.dtype)
        # No separate skill/XYZ/image/proprio path: even the reader's AdaRMS
        # condition is derived only from the detached final Expert hidden.
        condition = hidden.mean(dim=1)
        positions = torch.arange(
            hidden.shape[1], device=hidden.device, dtype=torch.long
        )[None].expand(batch, -1)
        position_embeddings = rotary_embedding(hidden, positions)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                hidden = torch.utils.checkpoint.checkpoint(
                    block,
                    hidden,
                    memory,
                    condition,
                    position_embeddings,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                hidden = block(hidden, memory, condition, position_embeddings)
        raw = self.output(hidden.to(self.output.weight.dtype)).float()
        return self.OUTPUT_BOUND * torch.tanh(raw)


class SkillExpertPolicy(PreTrainedPolicy):
    """LeRobot policy wrapper for the retained Stage-1 families."""

    config_class = SkillExpertConfig
    name = "skill_expert"

    def __init__(self, config: SkillExpertConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.newtask_dsbc_head: _NewTaskDSBCHead | None = None
        log.info(
            "Stage-1 experiment architecture: %s",
            config.architecture_label,
        )
        if config.architecture == COND_GEMMA_ARCHITECTURE:
            self.model = CondGemmaSkillExpert(config)
            log.info("Stage-1 architecture: DINO + Cond-Gemma + pi0.5 Gemma expert")
            log.info("State conditioning: Cond-Gemma AdaRMS")
        elif config.architecture == FIXED_VISUAL_BOTTLENECK_ARCHITECTURE:
            if is_arch2_label(config.architecture_label):
                self.model = LateVisualBottleneckSkillExpert(config)
                depth = int(self.model.gemma_expert.model.config.num_hidden_layers)
                log.info(
                    "Stage-1 architecture: Arch2 DINO + fixed %d-token visual "
                    "bottleneck + %d-layer pure motion core + %d terminal "
                    "visual bridge layer(s)",
                    int(config.visual_bottleneck_tokens),
                    depth - int(config.visual_bridge_last_n_layers),
                    int(config.visual_bridge_last_n_layers),
                )
            else:
                self.model = FixedVisualBottleneckSkillExpert(config)
                log.info(
                    "Stage-1 architecture: DINO + fixed %d-token visual bottleneck + "
                    "pi0.5 Gemma expert (no Cond-Gemma)",
                    int(config.visual_bottleneck_tokens),
                )
            log.info("State conditioning: visual-bottleneck FiLM projection")
            if not is_arch2_label(config.architecture_label):
                log.info(
                    "Visual conditioning: one shared cross-attention adapter at all "
                    "18 Action-Expert layers"
                )
        elif config.architecture == LAYERWISE_COND_BOTTLENECK_ARCHITECTURE:
            if config.uses_dual_bottleneck:
                from .dual_bottleneck import DualBottleneckSkillExpert
                model_class = DualBottleneckSkillExpert
            elif config.uses_vanila_expert:
                from .vanila import VanilaSkillExpert
                model_class = VanilaSkillExpert
                if config.uses_pi05_vlm_vision:
                    from .pi05_vlm_vision import Pi05VLMVanilaSkillExpert
                    model_class = Pi05VLMVanilaSkillExpert
            elif config.uses_bspline_plan:
                from .fullskill_bspline import FullskillBsplineSkillExpert
                model_class = FullskillBsplineSkillExpert
                if config.uses_independent_skill_planner:
                    from .independent_skill_planner import IndependentSkillPlannerExpert
                    model_class = IndependentSkillPlannerExpert
                    if config.uses_pi05_vlm_vision:
                        from .pi05_vlm_vision import Pi05VLMIndependentSkillPlannerExpert
                        model_class = Pi05VLMIndependentSkillPlannerExpert
            elif config.uses_direct_action:
                model_class = DirectPatchSkillExpert
            elif config.uses_residual_action:
                model_class = ResidualPatchSkillExpert
            elif config.architecture_label in {"both_3", "fullskill_1"}:
                model_class = Both3SkillExpert
            elif config.architecture_label == "fullskill_2":
                model_class = Fullskill2SkillExpert
            elif config.architecture_label in FULLSKILL_VIS_ARCH_LABELS:
                model_class = FullskillVisSkillExpert
            elif config.architecture_label == "both_4":
                model_class = Both4SkillExpert
            elif config.architecture_label == "both_5":
                model_class = Both5SkillExpert
            elif config.architecture_label == "both_lit_7":
                model_class = BothLIT7SkillExpert
            elif config.architecture_label == "both_lit_4_dedicated":
                model_class = BothLIT4DedicatedSkillExpert
            elif config.architecture_label == "both_lit_6":
                model_class = BothLIT6SkillExpert
            elif config.architecture_label == "both_lit_5":
                model_class = BothLIT5SkillExpert
            elif config.architecture_label == "wristonly_lit_5":
                model_class = WristOnlyLIT5SkillExpert
            elif config.architecture_label == "both_lit_4":
                model_class = BothLIT4SkillExpert
            elif config.architecture_label == "wristonly_lit_4":
                model_class = WristOnlyLIT4SkillExpert
            elif config.architecture_label == "both_lit_3":
                model_class = BothLIT3SkillExpert
            elif config.architecture_label == "wristonly_lit_3":
                model_class = WristOnlyLIT3SkillExpert
            elif config.architecture_label == "both_lit_2":
                model_class = BothLIT2SkillExpert
            elif config.architecture_label == "wristonly_lit_2":
                model_class = WristOnlyLIT2SkillExpert
            elif config.architecture_label == "both_lit_1":
                model_class = BothLIT1SkillExpert
            elif config.architecture_label == "wristonly_lit_1":
                model_class = WristOnlyLIT1SkillExpert
            elif config.architecture_label == "both_2":
                model_class = Both2SkillExpert
            elif config.architecture_label == "wristonly_2":
                model_class = WristOnly2SkillExpert
            elif config.architecture_label == "both_1":
                model_class = Both1SkillExpert
            elif config.architecture_label == "wristonly_1":
                model_class = WristOnly1SkillExpert
            elif config.architecture_label.startswith("arch20"):
                model_class = XYZSkillConditionedBottleneckUVSkillExpert
            elif config.architecture_label.startswith("arch19"):
                model_class = XYZSkillConditionedBottleneckUVExpertSkillDeltaSkillExpert
            elif config.architecture_label.startswith("arch18_align"):
                model_class = WristSkillStartEndGoalBridgeProprioAlignSkillExpert
            elif config.architecture_label.startswith("arch17_align"):
                model_class = WristSkillDeltaGoalBridgeProprioAlignSkillExpert
            elif config.architecture_label.startswith("arch16_align"):
                model_class = WristSkillDeltaGoalAlignSkillExpert
            elif config.architecture_label.startswith("arch18"):
                model_class = WristSkillStartEndGoalBridgeProprioSkillExpert
            elif config.architecture_label.startswith("arch17"):
                model_class = WristSkillDeltaGoalBridgeProprioSkillExpert
            elif config.architecture_label.startswith("arch16"):
                model_class = WristSkillDeltaGoalSkillExpert
            elif config.architecture_label.startswith("arch15"):
                model_class = XYZSkillConditionedBottleneckUVExpertEndPoseSkillExpert
            elif config.architecture_label.startswith("arch14"):
                model_class = XYZConditionedBottleneckUVExpertEndPoseSkillExpert
            elif config.architecture_label.startswith("arch13"):
                model_class = XYZConditionedBottleneckUVSkillExpert
            elif config.architecture_label.startswith("arch12_2"):
                model_class = WristCondSkillEndPoseExpertSkillTerminationSkillExpert
            elif config.architecture_label.startswith("arch12_1"):
                model_class = WristCondSkillEndPoseExpertSkillLayerwiseCondBottleneckSkillExpert
            elif config.architecture_label.startswith("arch11_2"):
                model_class = WristCondSkillEndPoseTerminationSkillExpert
            elif config.architecture_label.startswith("arch11_1"):
                model_class = WristCondSkillEndPoseLayerwiseCondBottleneckSkillExpert
            elif config.architecture_label.startswith("arch10_2"):
                model_class = WristEndPoseTerminationSkillExpert
            elif config.architecture_label.startswith("arch10_1"):
                model_class = WristEndPoseLayerwiseCondBottleneckSkillExpert
            elif config.architecture_label.startswith("arch9_2"):
                model_class = WristSkillEndPoseTerminationSkillExpert
            elif config.architecture_label.startswith("arch9_1"):
                model_class = WristSkillEndPoseLayerwiseCondBottleneckSkillExpert
            elif config.architecture_label.startswith("arch8_2"):
                model_class = UVConditionedBottleneckXYZTerminationSkillExpert
            elif config.architecture_label.startswith("arch8_1"):
                model_class = UVConditionedBottleneckXYZSkillExpert
            elif config.architecture_label.startswith("arch7"):
                model_class = BottleneckXYZAlignedCoreExitLayerwiseCondBottleneckSkillExpert
            elif config.architecture_label.startswith("arch6"):
                model_class = BottleneckUVAlignedCoreExitLayerwiseCondBottleneckSkillExpert
            elif config.architecture_label.startswith("arch5"):
                model_class = UVAlignedCoreExitLayerwiseCondBottleneckSkillExpert
            elif config.architecture_label.startswith("arch4"):
                model_class = CoreExitLayerwiseCondBottleneckSkillExpert
            else:
                model_class = LayerwiseCondBottleneckSkillExpert
            self.model = model_class(config)
            depth = int(self.model.gemma_expert.model.config.num_hidden_layers)
            last_n = int(config.visual_bridge_last_n_layers)
            log.info(
                "Stage-1 architecture: %s %s + recurrent "
                "%d-token bottleneck + %d terminal Expert layer(s)",
                config.architecture_label.partition("_")[0].capitalize(),
                "pretrained pi0.5 SigLIP + Gemma2B" if config.uses_pi05_vlm_vision else "DINO + Cond-Gemma",
                int(config.visual_bottleneck_tokens),
                last_n,
            )
            log.info(
                "State conditioning: %s%s",
                "VLM tokenizer prefix: Skill + UV + discrete proprio; no VLM AdaRMS" if config.uses_pi05_vlm_vision else "Cond-Gemma AdaRMS",
                "" if config.uses_pi05_vlm_vision else " + proprio + skill + skill-end UV (Expert: timestep + vision only; aux3, no fullskill)" if config.uses_vision_only_expert
                else " + proprio + skill + skill-end UV (Expert: all-layer skill/start XYZ/current proprio/optional UV; aux3, no fullskill)" if config.uses_vanila_expert
                else " + proprio + skill + skill-end xyz (4H state-conditioned motion window; dedicated top/wrist patch queries)" if config.uses_motion_window
                else " + proprio only (Expert: skill + start/end xyz) + LIT chunk-end state head" if config.architecture_label.endswith("lit_6")
                else " + skill + skill-end xyz (Expert: skill + start/end xyz; bridge: + proprio) + dedicated top/wrist LIT chunk-end state queries" if config.architecture_label == "both_lit_4_dedicated"
                else " + skill + skill-end xyz (Expert: skill + start/end xyz) + LIT chunk-end state head" if config.architecture_label.endswith("lit_5")
                else " + skill + skill-end xyz (Expert: skill + start/end xyz; bridge: + proprio) + LIT chunk-end state head" if config.architecture_label.endswith("lit_4")
                else " + skill (Expert: skill + end xyz) + LIT chunk-end state head" if config.architecture_label.endswith("lit_3")
                else " + skill (Expert: skill + start/end xyz) + LIT chunk-end state head" if config.architecture_label.endswith("lit_2")
                else " + skill (Expert: skill + start/end xyz; bridge: + proprio) + LIT chunk-end state head" if config.architecture_label.endswith("lit_1")
                else " + skill + skill-end xyz (Expert: skill-start/end xyz + bridge proprio; dedicated top/wrist chunk-end patch queries)" if config.architecture_label == "fullskill_1"
                else " + skill + skill-end xyz (Expert: skill-start/end xyz + bridge proprio; 1+1+98 queries, no visual auxiliary loss)" if config.architecture_label == "fullskill_2"
                else (
                    " + skill + skill-end xyz (held start bottleneck -> separate "
                    + f"L{self.model.start_bridge_layer + 1}"
                    + f" bridge; live current route={self.model.current_vision_route}; "
                    + ("direct current proprio in late layers)" if self.model.direct_current_proprio else "no direct Expert proprio)")
                ) if config.architecture_label in FULLSKILL_VIS_ARCH_LABELS
                else " + skill + skill-end xyz (Expert: skill-start/end xyz + bridge proprio; dedicated top/wrist alignment queries)" if config.architecture_label == "both_3"
                else " + skill (Expert: skill-start/end xyz + bridge proprio; dedicated top/wrist alignment queries)" if config.architecture_label == "both_4"
                else " + skill + skill-end xyz (Expert: skill-start/end xyz + bridge proprio; shared top/wrist patch alignment)" if config.architecture_label == "both_5"
                else " + skill + skill-end xyz (Expert: skill-start xyz + skill-end xyz; dedicated top/wrist alignment queries)" if config.architecture_label == "both_lit_7"
                else " + skill + skill-end xyz (Expert: skill only; dedicated top/wrist alignment queries)" if config.architecture_label == "both_2"
                else " + skill + skill-end xyz (Expert: skill only; dedicated wrist alignment query)" if config.architecture_label == "wristonly_2"
                else " + skill + skill-end xyz (Expert: skill only; independent top/wrist patch alignment)" if config.architecture_label == "both_1"
                else " + skill + skill-end xyz (Expert: skill only; wrist patch alignment)" if config.architecture_label == "wristonly_1"
                else " + skill + skill-end xyz (Expert: no goal)" if config.architecture_label.startswith("arch20")
                else " + skill + skill-end xyz (Expert: skill displacement)" if config.architecture_label.startswith("arch19")
                else " + skill + skill-end EEF pose (pose also in Expert AdaRMS)" if config.architecture_label.startswith(SKILL_COND_XYZ_COND_UV_ARCH_PREFIXES)
                else " + skill-end EEF pose (also in Expert AdaRMS)" if config.architecture_label.startswith("arch14")
                else " + skill-end EEF XYZ" if config.architecture_label.startswith("arch13")
                else " + skill-end UV" if config.architecture_label.startswith(("arch8_1", "arch8_2"))
                else " + skill + skill-end xyz on the proprio scale (Expert: skill-start xyz + skill-end xyz; bridge layers: + proprio; + wrist patch alignment)" if config.architecture_label.startswith("arch18_align_norm")
                else " + skill + skill-end xyz (Expert: skill-start xyz + skill-end xyz; bridge layers: + proprio; + wrist patch alignment)" if config.architecture_label.startswith("arch18_align")
                else " + skill + skill-end xyz (Expert: skill displacement; bridge layers: + proprio; + wrist patch alignment)" if config.architecture_label.startswith("arch17_align")
                else " + skill + skill-end xyz (Expert: skill displacement; + wrist patch alignment)" if config.architecture_label.startswith("arch16_align")
                else " + skill + skill-end xyz (Expert: skill-start xyz + skill-end xyz; bridge layers: + proprio)" if config.architecture_label.startswith("arch18")
                else " + skill + skill-end xyz (Expert: skill displacement; bridge layers: + proprio)" if config.architecture_label.startswith("arch17")
                else " + skill + skill-end xyz (Expert: skill displacement)" if config.architecture_label.startswith("arch16")
                else " + skill + skill-end pose" if config.architecture_label.startswith(("arch11_1", "arch11_2", "arch12_1", "arch12_2"))
                else " + skill" if config.architecture_label.startswith(("arch9_1", "arch9_2")) else " only",
            )
            if config.uses_vanila_expert:
                log.info("Visual conditioning: current final Z18 -> Expert layers %d..%d; no Planner.",
                         depth - last_n + 1, depth)
                if config.uses_uniform_pi05_vanila_expert:
                    log.info("Expert direct conditions at L1..L%d: %s; no direct current proprio/start XYZ.",
                             depth, "timestep only" if config.uses_vision_only_expert
                             else "Skill broadcast + UV AdaRMS + timestep")
            elif config.architecture_label not in FULLSKILL_VIS_ARCH_LABELS and not config.uses_bspline_plan:
                log.info(
                    "Visual conditioning: Z_i reads Cond layer i; Expert layers "
                    "%d..%d read their corresponding Z_i",
                    depth - last_n + 1, depth,
                )
            log.info(
                "Attention backends: Cond=%s, Expert=%s (bidirectional; padding masks preserved)",
                config.cond_attention_backend, config.attention_backend or "eager",
            )
            if config.uses_dual_bottleneck:
                log.info(
                    "Dual current bottlenecks: one shared SigLIP/VLM; lower Z18 -> L1..9, "
                    "upper Z18 -> L10..18; early Skill/UV/current proprio, late time only; "
                    "no start XYZ. One-pass fullskill FM weight=%g; mean lower/upper aux3.",
                    config.bspline_loss_weight,
                )
            elif config.uses_bspline_plan:
                if config.uses_independent_skill_planner:
                    log.info(
                        "Independent aux3 start planner: %s; input tokens=%d, output plan tokens=%d; "
                        "shared prefix L1..L%d; %s weight=%g; %s.",
                        config.skill_planner_mode,
                        config.chunk_size if config.skill_planner_mode == "learnable_query" else config.bspline_tokens,
                        config.bspline_tokens, self.model.split_layer,
                        "proprio flow matching" if config.skill_planner_mode == "denoising" else "proprio MSE",
                        config.bspline_loss_weight,
                        "plan cached per skill at inference" if config.reads_bspline_plan else
                        "one-pass FM auxiliary only; no plan reader or inference generation",
                    )
                else:
                    log.info(
                        "Bspline plan: H action tokens through 18 Expert layers; %d queries after L%d, "
                        "plan interface before L%d; 8D proprio MSE weight=%g; variant=%s",
                        config.bspline_tokens, self.model.split_layer, self.model.split_layer + 1,
                        config.bspline_loss_weight, self.model.variant,
                    )
                log.info(
                    "Bspline prefix vision=%s at Expert L%d; current vision route=%s at Expert layers %s.",
                    ("disabled" if not config.uses_skill_prefix_vision else
                     "shared current Z18" if config.uses_current_bspline_vision else "held start Z18"),
                    self.model.start_bridge_layer + 1, self.model.current_vision_route,
                    [index + 1 for index in self.model.current_bridge_layers],
                )
                log.info(
                    "Bspline Cond inputs (%s): proprio + skill%s.",
                    "shared live current" if config.uses_current_bspline_vision else "held start and live current",
                    " + skill-end Top UV" if config.uses_top_uv_goal else
                    "" if self.model.variant in (5, 6) else " + skill-end XYZ",
                )
                if config.uses_gt_expert_xyz:
                    log.info("GT XYZ Expert input; train-only shared XYZ/UV goal noise: +/- %g m per axis; XYZ readout=%s, UV route=%s.",
                             config.goal_input_noise_max_m, "Gemma" if config.uses_gemma_xyz_readout else "bottleneck",
                             "token" if config.uses_uv_readout_token else "AdaRMS")
                elif config.omits_skill_expert_uv_goal:
                    log.info("Bspline prefix goal: skill-start XYZ only; endpoint UV remains a vision-side input.")
                elif config.uses_top_uv_goal and not config.uses_predicted_expert_xyz:
                    log.info("Bspline prefix goal: skill-end Top UV + skill-start XYZ; no start UV/end XYZ.")
                if config.uses_triple_auxiliary_prediction:
                    log.info(
                        "Diffaux3: Top/Wrist/XYZ/action queries=1/1/1/97, joint self-attention; "
                        "XYZ query reads both cameras; Expert goal=%s (%s); "
                        "Top/Wrist weights=%g each, XYZ weight=%g.",
                        ("start XYZ only" if config.omits_skill_expert_uv_goal else
                         "end UV + start XYZ" if config.uses_skill_expert_uv_goal else "GT XYZ in metres"),
                        "shared train-only goal noise",
                        config.wrist_patch_align_loss_weight, config.agent_end_state_loss_weight,
                    )
                elif config.uses_predicted_expert_xyz:
                    log.info(
                        "Diffaux2: Top query -> normalized skill-end XYZ3; Expert gets episode-grounded metres (%s); wrist weight=%g, XYZ weight=%g.",
                        "detach" if config.detaches_predicted_expert_xyz else "attach",
                        config.wrist_patch_align_loss_weight, config.agent_end_state_loss_weight,
                    )
                elif config.uses_gemma_xyz_readout:
                    log.info("Diffaux4: Top/Wrist/action=1/1/98 with joint attention; separate Gemma token -> XYZ auxiliary head.")
                elif config.trains_agent_end_state_prediction:
                    log.info("Diffaux: Top query -> normalized skill-end XYZ3 + axis-angle3 + finger2 MSE; wrist patch unchanged; shared aux weight=%g.", config.wrist_patch_align_loss_weight)
                if config.uses_bspline_preskill_memory:
                    log.info("Plan reader source: detached previous-skill observation; prefix-only tau=1, fixed noise; BOS masked.")
                elif not config.reads_bspline_plan:
                    log.info("Plan reader disabled: H-token main path only; auxiliary plan objective retained.")
                if config.uses_separate_vision_tower_xyz:
                    log.info(
                        "Independent learnable Gemma token -> start-image XYZ, loss weight=%g; "
                        "bottleneck XYZ remains auxiliary-only; inference Expert reads start Gemma XYZ; Expert UV=%s.",
                        config.vision_tower_xyz_loss_weight, config.uses_expert_uv_and_xyz,
                    )
            if config.architecture_label in FULLSKILL_VIS_ARCH_LABELS:
                log.info(
                    "Fullskill vision: %d+%d split; held start Z%d -> Expert L%d; "
                    "current route=%s at Expert layers %s; direct current proprio in late layers=%s",
                    depth - last_n, last_n, depth, self.model.start_bridge_layer + 1,
                    self.model.current_vision_route,
                    [index + 1 for index in self.model.current_bridge_layers],
                    self.model.direct_current_proprio,
                )
                log.info(
                    "Fullskill visual revision: symmetric 98+2 readers=%s; patch supervision=%s",
                    self.model.symmetric_start_vision,
                    "shared heads, 0.5*(start+current)" if self.model.symmetric_start_vision else "current only (legacy V1)",
                )
            if (
                config.architecture_label.startswith(("arch4", "arch5", "arch6", "arch7", "arch8_1", "arch8_2", "arch9_1", "arch9_2", "arch10_1", "arch10_2", "arch11_1", "arch11_2", "arch12_1", "arch12_2", "arch13", "arch14", "arch15", "arch16", "arch17", "arch18", "arch19", "arch20", "wristonly_1", "wristonly_2", "both_1", "both_2", "both_3", "both_4", "both_5", "both_lit_7", "both_lit_4_dedicated"))
                or config.architecture_label in LIT_CHUNK_END_POSE_ARCH_LABELS
                or config.architecture_label in {"fullskill_1", "fullskill_2"}
                or config.uses_motion_window
            ) and config.skill_flow_enabled:
                log.info(
                    "Skill-only flow exits after Expert layer %d, before visual bridges",
                    depth - last_n,
                )
            if config.uses_motion_window:
                log.info(
                    "Window gradient routing: action -> motion base %s; shared decoder weights %s on the action path",
                    "detached" if config.detaches_motion_base_from_action else "attached",
                    "read-only" if config.detaches_motion_base_from_action else "trainable",
                )
                log.info(
                    "Motion window: %d base + %d visual Expert layers, 4H=%d, current H=%d, variant=%s; %s",
                    depth - last_n, last_n, 4 * config.chunk_size, config.chunk_size, config.architecture_label,
                    "shared action head; central velocity is direct terminal-stack output"
                    if config.uses_direct_action else "separate zero-init head; central velocity is base + residual",
                )
            if config.architecture_label.startswith(("arch8_2", "arch9_2", "arch10_2", "arch11_2", "arch12_2")):
                log.info(
                    "Termination readout source: %s",
                    "final Cond-Gemma hidden"
                    if getattr(self.model, "_termination_source", "cond") == "cond"
                    else "legacy final bottleneck tokens",
                )
        else:
            raise ValueError(f"Unsupported Stage-1 architecture: {config.architecture!r}")
        if bool(getattr(config, "newtask_ft_dsbc_enabled", False)):
            self.newtask_dsbc_head = _NewTaskDSBCHead(
                config, self.model.gemma_expert.model.config
            )
        log.info("Skill conditioning: Action-Expert layerwise broadcast")
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        if hasattr(self.model, "configure_stream_checkpointing"):
            self.model.configure_stream_checkpointing()
        self.model.to(device=config.device, dtype=self._torch_dtype())
        if self.newtask_dsbc_head is not None:
            self.newtask_dsbc_head.to(
                device=config.device, dtype=self._torch_dtype()
            )
            log.info(
                "NewTask DSBC: detached online 10-step FRS target, all %d Expert "
                "layers -> 4 reader blocks -> per-step 5*tanh noise.",
                int(self.model.gemma_expert.model.config.num_hidden_layers),
            )
        log.info(
            "Stage-1 precision: transformer=%s compact projections=%s "
            "(image/state/skill/action I/O/time)",
            self.model.working_dtype,
            self.model.action_in_proj.weight.dtype,
        )
        if (
            config.skill_flow_latent_best_of_n_enabled
            and self.model.mode_latent_mlp is not None
        ):
            log.info(
                "Mode-latent precision: projection=%s gain=%s expert_output=%s",
                next(self.model.mode_latent_mlp.parameters()).dtype,
                self.model.mode_latent_gain.dtype,
                self.model.working_dtype,
            )
        if self.model.fsq_term_train is not None:
            # Match FSQ training/inference numerics; this auxiliary remains fp32.
            self.model.fsq_term_train.to(dtype=torch.float32)
        if getattr(config, "newtask_ft_enabled", False):
            frozen = apply_newtask_ft_freeze(self.model, config)
            head_trainable = bool(frozen["action_head_trainable"])
            if bool(getattr(config, "newtask_ft_train_skill_prefix_only", False)):
                log.info(
                    "NewTask FT (skill prefix only): L1--L%d train; remaining Expert layers, "
                    "final norm, action I/O and shared time/skill/proprio projections frozen; fullskill I/O/heads train. "
                    "Cond/bottleneck/bridges and auxiliaries retain normal FT trainability; skill loss %s.",
                    frozen["trainable_expert_layers"],
                    "skipped" if newtask_ft_skips_skill_flow(config) else "computed",
                )
            elif bool(getattr(config, "newtask_ft_train_bridge_layers_and_head", False)):
                log.info(
                    "NewTask FT (visual layers + action head): Expert layers %s and action_out_proj train; "
                    "all other Expert layers, final norm, action input and time/skill/goal adapters are frozen. "
                    "Cond/bottleneck/bridges and auxiliaries retain normal FT trainability; skill loss %s.",
                    [i + 1 for i in range(len(self.model.gemma_expert.model.layers))
                     if self.model._layer_uses_visual_bridge(i)],
                    "skipped" if newtask_ft_skips_skill_flow(config) else "computed",
                )
            elif bool(getattr(config, "newtask_ft_freeze_expert", False)):
                log.info(
                    "NewTask FT (frozen Expert): all %d Expert layers including terminal layers, "
                    "final Expert norm, action I/O, time MLP, and skill broadcast are frozen. "
                    "Cond, bottleneck, visual bridge, and other normally trainable FT modules "
                    "continue to train through the frozen Expert. Skill %s loss is %s.",
                    frozen["frozen_expert_layers"],
                    "Bspline" if config.uses_bspline_plan else "flow",
                    "skipped" if newtask_ft_skips_skill_flow(config) else "computed (trains upstream visual inputs/bridges only)",
                )
            elif bool(getattr(config, "newtask_ft_freeze_skill_core", False)):
                log.info(
                    "NewTask FT (skill core): L1--L%d frozen; L%d--L%d, Action I/O/norm, Cond, "
                    "bottleneck, bridges and auxiliaries train. Fullskill heads/shared conditioning "
                    "stay frozen; skill loss %s.",
                    frozen["frozen_expert_layers"], frozen["frozen_expert_layers"] + 1,
                    frozen["frozen_expert_layers"] + frozen["trainable_expert_layers"],
                    "skipped" if newtask_ft_skips_skill_flow(config) else "computed",
                )
            elif bool(getattr(config, "newtask_ft_full_unfreeze", False)):
                log.info(
                    "NewTask FT (full unfreeze): nothing in the action model is frozen; skill-flow "
                    "loss is %s. Normalization is still inherited.",
                    "skipped on request" if newtask_ft_skips_skill_flow(config) else "computed",
                )
            elif bool(getattr(config, "newtask_ft_unfreeze_skill_layers", False)):
                log.info(
                    "NewTask FT (skill-flow): all %d Expert layers, final Expert norm, action "
                    "head, Cond, bottleneck, bridge, and auxiliary heads train; action input, "
                    "time MLP, and skill broadcast stay frozen. Skill-flow loss is computed.",
                    frozen["trainable_expert_layers"],
                )
            else:
                log.info(
                    "NewTask FT: Expert layers 1..%d, action input, time MLP, skill broadcast%s are "
                    "frozen; Expert layers %d..%d, Cond, bottleneck, bridge, auxiliary heads%s train. "
                    "Skill-flow loss is %s.",
                    frozen["frozen_expert_layers"],
                    "" if head_trainable else ", final Expert norm, action head",
                    frozen["frozen_expert_layers"] + 1,
                    frozen["frozen_expert_layers"] + frozen["trainable_expert_layers"],
                    ", final Expert norm, action head" if head_trainable else "",
                    "skipped" if newtask_ft_skips_skill_flow(config)
                    else "computed (it trains the final norm and action head)",
                )
        if config.termination_only_training:
            self._freeze_for_termination_only()
            log.info(
                "Term-only retrofit: all VSA weights are frozen; only the detached Term "
                "bottleneck/head trains. Action, full-skill and visual-aux losses are bypassed."
            )
        counts = self.parameter_counts()
        log.info(
            "Stage-1 parameters: total=%.1fM trainable=%.1fM dino=%.1fM "
            "cond=%.1fM expert=%.1fM dsbc=%.1fM",
            counts["total"] / 1e6,
            counts["trainable"] / 1e6,
            counts["dino"] / 1e6,
            counts["conditioner"] / 1e6,
            counts["expert"] / 1e6,
            counts["dsbc"] / 1e6,
        )
        self.reset()

    def _freeze_for_termination_only(self):
        """An optimizer can never update the restored VSA in a retrofit run."""
        self.requires_grad_(False)
        self.model.vlm_termination_bottleneck.requires_grad_(True)
        self.model.eval()
        self.model.vlm_termination_bottleneck.train(self.training)

    def _save_pretrained(self, save_directory: Path) -> None:
        if self.config.termination_base_checkpoint:
            from .termination_adapter import save_adapter
            save_adapter(self, save_directory)
        else:
            super()._save_pretrained(save_directory)

    def train(self, mode: bool = True):
        result = super().train(mode)
        if getattr(self.config, "termination_only_training", False):
            # Frozen also means deterministic dropout/buffer behavior, not just
            # excluding VSA weights from the optimizer.
            self.model.eval()
            self.model.vlm_termination_bottleneck.train(mode)
        return result

    def _newtask_ft_skips_skill_flow(self) -> bool:
        """NewTask FT drops the skill-flow loss while its whole route is frozen, or on request."""
        return newtask_ft_skips_skill_flow(self.config)

    def _newtask_dsbc_prediction(
        self,
        condition_tokens: Tensor,
        state: Tensor,
        skill_code: Tensor,
        *,
        focus_uv: Tensor | None = None,
        end_pose: Tensor | None = None,
        projected_state: Tensor | None = None,
        expert_skill: Tensor | None = None,
        layer_latents: list[Tensor] | None = None,
    ) -> Tensor:
        """Predict per-step real-action noise from detached Expert features."""
        head = self.newtask_dsbc_head
        if head is None:
            raise RuntimeError("NewTask DSBC prediction requested while DSBC is disabled.")
        batch_size = int(state.shape[0])
        selector_time = torch.ones(
            batch_size, dtype=torch.float32, device=state.device
        )
        anchor = head.anchor_noise.expand(batch_size, -1, -1)
        # This graph boundary is the core co-training contract: the reader may
        # follow the VSA as it adapts, but its loss cannot update the VSA.
        with torch.no_grad():
            if projected_state is None or expert_skill is None or layer_latents is None:
                projected_state = self.model._project_condition_state(
                    state, focus_uv, skill_code, end_pose
                )
                condition_skill, expert_skill = self.model._skill_broadcasts(
                    skill_code
                )
                if condition_skill is not None or expert_skill is None:
                    raise RuntimeError(
                        "NewTask DSBC requires the layerwise expert-only skill route."
                    )
                layer_latents = self.model._encode_layerwise_latents(
                    condition_tokens, projected_state
                )
            expert_condition = self.model._expert_condition(
                selector_time,
                projected_state=projected_state,
                skill_code=skill_code,
                end_pose=end_pose,
            )
            final_hidden, layer_stack = self.model._run_expert_with_layerwise_latents(
                anchor,
                expert_condition,
                expert_skill,
                layer_latents,
                return_all_layers=True,
            )
        return head(
            final_hidden,
            layer_stack,
            self.model.gemma_expert.model.rotary_emb,
        )

    @torch.no_grad()
    def _newtask_dsbc_frs_target(
        self,
        condition_tokens: Tensor,
        state: Tensor,
        skill_code: Tensor,
        actions: Tensor,
        *,
        focus_uv: Tensor | None = None,
        end_pose: Tensor | None = None,
        projected_state: Tensor | None = None,
        expert_skill: Tensor | None = None,
        layer_latents: list[Tensor] | None = None,
    ) -> Tensor:
        """Integrate demonstrated actions from flow time 0 to noise time 1."""
        num_steps = 10
        real_action_dim = int(self.config.output_features[ACTION].shape[0])
        batch_size, chunk_size = actions.shape[:2]
        padding_dim = int(self.config.max_action_dim) - real_action_dim
        padding_noise = self.model.sample_noise(
            (batch_size, chunk_size, padding_dim), actions.device
        )
        if projected_state is None or expert_skill is None or layer_latents is None:
            projected_state = self.model._project_condition_state(
                state, focus_uv, skill_code, end_pose
            )
            condition_skill, expert_skill = self.model._skill_broadcasts(skill_code)
            if condition_skill is not None or expert_skill is None:
                raise RuntimeError(
                    "NewTask DSBC requires the layerwise expert-only skill route."
                )
            # Cond/vision/state features do not depend on flow time. Cache them
            # once; the ten reverse steps rerun only the Action Expert.
            layer_latents = self.model._encode_layerwise_latents(
                condition_tokens, projected_state
            )
        real_state = actions[..., :real_action_dim].float()
        dt = 1.0 / num_steps
        previous_debug = self.model._vsa_debug_active
        self.model._vsa_debug_active = False
        try:
            for step in range(num_steps):
                time_value = step * dt
                time = torch.full(
                    (batch_size,),
                    time_value,
                    dtype=torch.float32,
                    device=actions.device,
                )
                if padding_dim:
                    flow_state = torch.cat(
                        (real_state, padding_noise * time_value), dim=-1
                    )
                else:
                    flow_state = real_state
                expert_condition = self.model._expert_condition(
                    time,
                    projected_state=projected_state,
                    skill_code=skill_code,
                    end_pose=end_pose,
                )
                hidden = self.model._run_expert_with_layerwise_latents(
                    flow_state,
                    expert_condition,
                    expert_skill,
                    layer_latents,
                )
                velocity = self.model._action_velocity(hidden)
                real_state = real_state + dt * velocity[..., :real_action_dim]
        finally:
            self.model._vsa_debug_active = previous_debug
        return real_state.detach()

    def _newtask_dsbc_training_pair(
        self,
        images: list[Tensor],
        state: Tensor,
        skill_code: Tensor,
        actions: Tensor,
        *,
        focus_uv: Tensor | None = None,
        end_pose: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return trainable prediction and fully detached online FRS target."""
        previous_checkpointing = self.model._gradient_checkpointing
        self.model._gradient_checkpointing = False
        try:
            with torch.no_grad():
                condition_tokens = self.model._condition_tokens(
                    images, batch_size=actions.shape[0], skill_code=skill_code
                )
                projected_state = self.model._project_condition_state(
                    state, focus_uv, skill_code, end_pose
                )
                condition_skill, expert_skill = self.model._skill_broadcasts(
                    skill_code
                )
                if condition_skill is not None or expert_skill is None:
                    raise RuntimeError(
                        "NewTask DSBC requires the layerwise expert-only skill route."
                    )
                layer_latents = self.model._encode_layerwise_latents(
                    condition_tokens, projected_state
                )
            target = self._newtask_dsbc_frs_target(
                condition_tokens,
                state,
                skill_code,
                actions,
                focus_uv=focus_uv,
                end_pose=end_pose,
                projected_state=projected_state,
                expert_skill=expert_skill,
                layer_latents=layer_latents,
            )
            prediction = self._newtask_dsbc_prediction(
                condition_tokens,
                state,
                skill_code,
                focus_uv=focus_uv,
                end_pose=end_pose,
                projected_state=projected_state,
                expert_skill=expert_skill,
                layer_latents=layer_latents,
            )
        finally:
            self.model._gradient_checkpointing = previous_checkpointing
        return prediction, target

    def _skill_delta_goal(self, batch: dict, *, require_valid: bool = False) -> Tensor:
        """Packed goal: legacy six values, GT UV/XYZ variants nine values.

        Arch16/Arch17/Arch19: ``[skill-end xyz, skill-end xyz - skill-start xyz]`` (displacement goal).
        Arch18:        ``[skill-end xyz, skill-start xyz]`` (two absolute inputs).

        ``skill_start_state`` is the (jitter-consistent) state at which the conditioned skill began:
        the dataset's per-skill start window during training, and the grounded proprio latched by
        the evaluator at the skill switch. Both are episode-grounded like ``skill_end_state``, so the
        difference is independent of the grounding reference and lives in the action axes.
        """
        if getattr(self.config, "bimanual_spatial_auxiliary", False):
            return self._bimanual_uv_goal(batch, require_valid=require_valid)
        if getattr(self.config, "uses_skill_uv_goal_conditioning", False):
            if self.config.uses_dual_bottleneck or self.config.uses_uniform_pi05_vanila_expert:
                # Reuse UV randomization/projection without reading a start pose.
                batch = dict(batch)
                reference = batch.get(SKILL_END_STATE) if self.training else batch.get(SKILL_FOCUS_UV)
                if reference is None:
                    raise KeyError("UV conditioning needs endpoint XYZ for training or goal UV for inference.")
                batch[SKILL_START_STATE] = reference.new_zeros(reference.shape[0], 3)
            # Reuse the XYZ-space noise/projection pipeline, but NEVER append
            # endpoint XYZ to the Expert goal. Runtime UV source stays selectable.
            if self.training:
                goal = self._gt_xyz_uv_goal(batch, require_valid=require_valid)[:, :6]
                if self.config.dual_uses_start_proprio:
                    return self._dual_start_proprio_goal(batch, goal)
                return goal
            if getattr(self.config, "uses_vision_only_expert", False):
                # No explicit start XYZ condition at inference. Keep the UV
                # transport format shared, without requiring or reading a start pose.
                batch = dict(batch)
                uv = batch.get(SKILL_FOCUS_UV)
                if uv is None or uv.ndim != 2 or uv.shape[1] != 2:
                    raise KeyError("Vision-only inference requires skill_focus_uv [batch, 2].")
                batch[SKILL_START_STATE] = uv.new_zeros(uv.shape[0], 3)
            goal = self._uv_goal_with_start_xyz(batch, require_valid=require_valid)
            if self.config.dual_uses_start_proprio:
                return self._dual_start_proprio_goal(batch, goal)
            return goal
        if getattr(self.config, "uses_gt_expert_xyz", False):
            return self._gt_xyz_uv_goal(batch, require_valid=require_valid)
        if getattr(self.config, "uses_top_uv_goal", False):
            # End XYZ is not read, even when present for patch supervision.
            return self._uv_goal_with_start_xyz(batch, require_valid=require_valid)
        label = self.config.architecture_label
        end_state, start_state = batch.get(SKILL_END_STATE), batch.get(SKILL_START_STATE)
        for name, value in (("skill_end_state", end_state), ("skill_start_state", start_state)):
            if value is None or value.ndim != 2 or value.shape[1] < 3:
                raise KeyError(f"{label} requires batch['{name}'] with shape [batch, >=3].")
        end_xyz = end_state[:, :3].float()
        start_xyz = start_state[:, :3].float().to(end_xyz.device)
        if end_xyz.shape != start_xyz.shape:
            raise ValueError(f"{label} skill start/end batch sizes differ: {tuple(start_xyz.shape)} vs {tuple(end_xyz.shape)}.")
        if label.startswith(WRIST_GOAL_NORMALIZED_ARCH_PREFIXES):
            q01, q99 = self.config.goal_xyz_q01, self.config.goal_xyz_q99
            if q01 is None or q99 is None:
                raise ValueError(
                    f"{label} conditions on the goal at the proprio scale and needs "
                    "goal_xyz_q01/goal_xyz_q99 in the policy config."
                )
            end_xyz = SkillExpertPolicy._on_proprio_scale(end_xyz, q01, q99)
            start_xyz = SkillExpertPolicy._on_proprio_scale(start_xyz, q01, q99)
        second_half = (
            start_xyz
            if label.startswith(SKILL_START_END_GOAL_ARCH_PREFIXES)
            or label in LIT_START_END_GOAL_ARCH_LABELS
            else end_xyz - start_xyz
        )
        goal = torch.cat([end_xyz, second_half], dim=1)
        if require_valid:
            valid = batch.get(SKILL_END_STATE_VALID)
            if valid is None:
                raise KeyError(f"{label} training requires skill_end_state_valid in the batch.")
            if not bool(valid.reshape(-1).bool().all()) or not bool(torch.isfinite(goal).all()):
                raise ValueError(f"{label} requires finite skill start/end xyz for every training sample.")
        elif not bool(torch.isfinite(goal).all()):
            raise ValueError(f"{label} skill start/end xyz must be finite.")
        return goal

    def _bimanual_uv_goal(self, batch: dict, *, require_valid: bool = False) -> Tensor:
        uv = batch.get(SKILL_FOCUS_UV)
        valid = batch.get(SKILL_FOCUS_VALID)
        if uv is None or uv.ndim != 3 or tuple(uv.shape[1:]) != (2, 2):
            raise KeyError("ABC SkillVLA requires skill_focus_uv [batch, 2 arms, 2].")
        if valid is None:
            if require_valid:
                raise KeyError("ABC SkillVLA training requires skill_focus_valid [batch, 2].")
            valid = torch.isfinite(uv).all(dim=-1)
        valid = valid.to(uv.device).reshape(uv.shape[0], 2).bool()
        finite = torch.isfinite(uv).all(dim=-1)
        safe = torch.where(finite[..., None], uv.float(), torch.zeros_like(uv).float())
        safe = safe.clamp(-1.0, 1.0)
        return torch.cat((safe.flatten(1), (valid & finite).float()), dim=-1)

    def _dual_start_proprio_goal(self, batch: dict, goal: Tensor) -> Tensor:
        start = batch.get(SKILL_START_STATE_NORMALIZED)
        if start is None or start.ndim != 2 or start.shape[0] != goal.shape[0] or start.shape[1] < 8:
            raise KeyError("Dual noproprio_wovis requires skill_start_state_normalized [batch, >=8].")
        start = start[:, :8].to(device=goal.device, dtype=torch.float32)
        if not bool(torch.isfinite(start).all()):
            raise ValueError("Normalized skill-start proprio must be finite.")
        return torch.cat((goal[:, :3], start), dim=-1)

    def _uv_goal_with_start_xyz(self, batch: dict, *, require_valid: bool = False) -> Tensor:
        """Use the nearest finite image point, including clipped off-screen goals.

        ``skill_focus_valid`` records whether the raw projection was originally
        inside the image.  It must not mask a finite clipped coordinate: border
        UV still carries the direction to an off-screen endpoint.  Only a
        non-finite coordinate is unusable by the model.
        """
        uv, start = batch.get(SKILL_FOCUS_UV), batch.get(SKILL_START_STATE)
        if uv is None or uv.ndim != 2 or uv.shape[1] != 2:
            raise KeyError("Top-UV Bspline requires skill_focus_uv [batch, 2].")
        if start is None or start.ndim != 2 or start.shape[0] != uv.shape[0] or start.shape[1] < 3:
            raise KeyError("Top-UV Bspline requires skill_start_state [batch, >=3].")
        source_valid = batch.get(SKILL_FOCUS_VALID)
        if source_valid is None:
            if require_valid:
                raise KeyError("Top-UV training requires skill_focus_valid.")
            source_valid = torch.ones(uv.shape[0], device=uv.device, dtype=torch.bool)
        source_valid = source_valid.to(uv.device).reshape(-1).bool()
        if source_valid.shape != (uv.shape[0],):
            raise ValueError("Top-UV validity batch size differs from the goal.")
        finite = torch.isfinite(uv).all(-1)
        safe_uv = torch.where(
            finite[:, None], uv.float(), torch.zeros_like(uv).float()
        ).clamp(-1.0, 1.0)
        start = start[:, :3].to(uv.device).float()
        if not bool(torch.isfinite(start).all()):
            raise ValueError("Top-UV skill-start XYZ must be finite.")
        return torch.cat((safe_uv, finite[:, None].float(), start), -1)

    def _gt_xyz_uv_goal(self, batch: dict, *, require_valid: bool = False) -> Tensor:
        """One perturbed metre-valued endpoint for BOTH Expert XYZ and Cond UV.

        Keep the original batch untouched: all auxiliary labels remain clean.
        Runtime evaluators may supply their already-projected, clean UV; training
        requires calibrated cameras and never jitters a cached UV coordinate.
        """
        from lerobot.policies.skill_aux.terminator_uv import TOP_CAMERA, project_goal_uv

        end, start = batch.get(SKILL_END_STATE), batch.get(SKILL_START_STATE)
        if (end is None or start is None or end.ndim != 2 or start.ndim != 2
                or end.shape[1] < 3 or start.shape[0] != end.shape[0] or start.shape[1] < 3):
            raise KeyError("GT XYZ models require raw skill_end_state and skill_start_state [batch, >=3].")
        xyz, start = end[:, :3].float(), start[:, :3].to(end.device).float()
        valid = batch.get(SKILL_END_STATE_VALID)
        if require_valid and valid is None:
            raise KeyError("GT XYZ training requires skill_end_state_valid.")
        if not bool(torch.isfinite(xyz).all() & torch.isfinite(start).all()):
            raise ValueError("GT XYZ models require finite skill start/end XYZ.")
        if valid is not None and not bool(valid.reshape(-1).bool().all()):
            raise ValueError("GT XYZ conditioning requires valid endpoint states.")
        if self.training:
            xyz = xyz + (2.0 * torch.rand_like(xyz) - 1.0) * self.config.goal_input_noise_max_m
        projection = batch.get(TOP_CAMERA)
        if projection is not None:
            projection = projection.to(device=xyz.device, dtype=torch.float32)
            uv, _ = project_goal_uv(xyz, projection)
            point = torch.cat((xyz, torch.ones_like(xyz[:, :1])), -1)
            with torch.autocast(device_type=xyz.device.type, enabled=False):
                projected = torch.bmm(projection, point.unsqueeze(-1)).squeeze(-1)
            uv_valid = torch.isfinite(projected).all(-1) & (projected[:, 2] > 1e-8)
        else:
            if self.training:
                raise KeyError("XYZ input noise requires terminator_top_camera_projection from the dataset.")
            uv = batch.get(SKILL_FOCUS_UV)
            uv_valid = batch.get(SKILL_FOCUS_VALID)
            if uv is None or uv_valid is None or uv.shape != (xyz.shape[0], 2):
                raise KeyError("GT XYZ evaluation requires calibrated projection or clean skill_focus_uv/valid.")
            uv = uv.to(device=xyz.device, dtype=torch.float32)
            uv_valid = uv_valid.to(xyz.device).reshape(-1).bool() & torch.isfinite(uv).all(-1)
            uv = torch.where(uv_valid[:, None], uv.clamp(-1, 1), torch.zeros_like(uv))
        return torch.cat((uv, uv_valid[:, None].float(), start, xyz), -1)

    @staticmethod
    def _on_proprio_scale(xyz: Tensor, q01: list[float], q99: list[float]) -> Tensor:
        """The goal xyz under observation.state's own quantile normalization.

        Exactly the function ``NormalizerProcessorStep`` applies to the proprio state, so the
        Cond/Expert conditioning stops mixing raw metres with normalized proprio. It runs inside
        the policy, which is what makes training and every eval path agree: the evaluator builds
        the goal only after preprocessing has finished.
        """
        bounds = [
            torch.tensor(values[:3], device=xyz.device, dtype=xyz.dtype) for values in (q01, q99)
        ]
        return 2.0 * (xyz - bounds[0]) / (bounds[1] - bounds[0]) - 1.0

    def _wrist_patch_alignment_loss(
        self, batch: dict, *, top_k: int, include_xyz: bool = True, _readouts=None
    ) -> tuple[Tensor, dict[str, float]]:
        """Training-only patch objective for wrist-only and dual-camera alignment modes.

        The target is pure geometry -- the wrist camera is bolted to the gripper, so the skill-end
        xyz the policy is already conditioned on lands at a computable pixel of the wrist image.
        Both the current pose and the goal must therefore be read in metres, before normalization:
        ``skill_decoder_state`` is that raw snapshot. Frames whose goal is out of view, behind the
        camera, or inside the gripper's own patch carry no loss (see ``wrist_patch_target``).
        """
        label = self.config.architecture_label
        if getattr(self.config, "bimanual_spatial_auxiliary", False):
            return self._bimanual_spatial_alignment_loss(
                batch, top_k=top_k, include_xyz=include_xyz, readouts=_readouts
            )
        if self.config.uses_dual_bottleneck and _readouts is None:
            readouts = self.model.predict_training_dual_auxiliaries(include_xyz=include_xyz)
            upper, upper_metrics = self._wrist_patch_alignment_loss(
                batch, top_k=top_k, include_xyz=include_xyz, _readouts=readouts[0],
            )
            lower, lower_metrics = self._wrist_patch_alignment_loss(
                batch, top_k=top_k, include_xyz=include_xyz, _readouts=readouts[1],
            )
            metrics = {key: .5 * (value + lower_metrics[key]) for key, value in upper_metrics.items()}
            metrics.update({f"vision_aux/upper/{key}": value for key, value in upper_metrics.items()})
            metrics.update({f"vision_aux/lower/{key}": value for key, value in lower_metrics.items()})
            return .5 * (upper + lower), metrics
        dual_camera = bool(
            getattr(self.config, "trains_agent_patch_alignment", False)
        )
        end_state_aux = bool(getattr(self.config, "trains_agent_end_state_prediction", False))
        triple_aux = (bool(getattr(self.config, "uses_triple_auxiliary_prediction", False))
                      or bool(getattr(self.config, "uses_gemma_xyz_readout", False)))
        if triple_aux:
            if _readouts is not None:
                agent_logits, wrist_logits, agent_prediction = _readouts
            elif include_xyz:
                agent_logits, wrist_logits, agent_prediction = self.model.predict_training_top_wrist_patch_and_xyz()
            else:
                agent_logits, wrist_logits, agent_prediction = self.model.predict_training_top_wrist_patch_and_xyz(
                    include_xyz=False,
                )
        elif end_state_aux:
            agent_prediction, wrist_logits = self.model.predict_training_end_state_and_wrist_patch()
            agent_logits = None
        elif dual_camera:
            agent_logits, wrist_logits = self.model.predict_training_camera_patch_logits()
        else:
            agent_logits = None
            wrist_logits = self.model.predict_training_wrist_patch_logits()
        grid = int(round(math.sqrt(wrist_logits.shape[-1])))
        if grid * grid != wrist_logits.shape[-1]:
            raise ValueError(
                f"{label} expects a square wrist patch grid, got {wrist_logits.shape[-1]} patches."
            )
        state = batch.get("skill_decoder_state")
        if state is None or state.ndim != 2 or state.shape[1] < 6:
            raise KeyError(
                f"{label} requires batch['skill_decoder_state'] with the raw, pre-normalization "
                "EEF pose [batch, >=6]; make_skill_expert_pre_post_processors must keep it."
            )
        chunk_patch = bool(getattr(self.config, "trains_chunk_end_patch_alignment", False))
        target_key = SKILL_CHUNK_END_STATE if chunk_patch else SKILL_END_STATE
        valid_key = SKILL_CHUNK_END_STATE_VALID if chunk_patch else SKILL_END_STATE_VALID
        end_state = batch.get(target_key)
        if end_state is None or end_state.ndim != 2 or end_state.shape[1] < 3:
            raise KeyError(f"{label} requires batch[{target_key!r}] with shape [batch, >=3].")
        state = state.to(device=wrist_logits.device).float()
        target = end_state[:, :3].to(device=wrist_logits.device).float()
        if top_k > 1:
            state, target = self._repeat_top_k(state, top_k), self._repeat_top_k(target, top_k)
        # The head reads patches of the DINO frame, so the projection uses that frame's size.
        size = int(self.config.dino_image_size)
        cell, _, valid = cached_training_target(
            batch, ('wrist_geometry', top_k, grid, size, wrist_logits.device),
            lambda: rectified_patch_labels(batch,target,grid=grid,size=size,repeat=top_k)
            if 'skill_wrist_camera_matrix' in batch else patch_labels(
                state[:, :3], state[:, 3:6], target, camera_for_batch(batch, repeat=top_k),
                grid=grid, height=size, width=size,
            ),
        )
        if chunk_patch:
            target_valid = batch.get(valid_key)
            if target_valid is None:
                raise KeyError(f"{label} requires batch[{valid_key!r}].")
            target_valid = target_valid.to(valid.device).reshape(-1).bool()
            if top_k > 1:
                target_valid = self._repeat_top_k(target_valid, top_k)
            valid = cached_training_target(
                batch, ('wrist_chunk_valid', top_k, grid, size, wrist_logits.device),
                lambda: valid & target_valid & torch.isfinite(target).all(dim=-1),
            )
        wrist_loss, metrics = wrist_patch_alignment_loss(
            wrist_logits, cell, valid,
            grid=grid, sigma=float(self.config.wrist_patch_align_target_sigma),
        )
        metrics["wrist_patch/raw_loss"] = scalar_metric(wrist_loss.detach())
        if end_state_aux and not triple_aux:
            agent_loss, agent_metrics = self._agent_end_state_alignment_loss(
                batch, agent_prediction, top_k=top_k,
            )
            metrics.update(agent_metrics)
            if getattr(self.config, "uses_predicted_expert_xyz", False):
                wrist_weight = float(self.config.wrist_patch_align_loss_weight)
                agent_weight = float(self.config.agent_end_state_loss_weight)
                metrics.update({
                    "wrist_patch/weight": wrist_weight,
                    "wrist_patch/weighted": scalar_metric(wrist_weight * wrist_loss.detach()),
                    "agent_end_state/weight": agent_weight,
                    "agent_end_state/weighted": scalar_metric(agent_weight * agent_loss.detach()),
                    "patch_alignment/raw_sum": scalar_metric((wrist_loss + agent_loss).detach()),
                })
                return wrist_weight * wrist_loss + agent_weight * agent_loss, metrics
            return wrist_loss + agent_loss, metrics
        if not dual_camera:
            return wrist_loss, metrics

        assert agent_logits is not None
        agent_grid = int(round(math.sqrt(agent_logits.shape[-1])))
        if agent_grid * agent_grid != agent_logits.shape[-1]:
            raise ValueError(
                f"{label} expects a square top-camera patch grid, got "
                f"{agent_logits.shape[-1]} patches."
            )
        uv_key = SKILL_CHUNK_END_FOCUS_UV if chunk_patch else SKILL_FOCUS_UV
        focus_key = SKILL_CHUNK_END_FOCUS_VALID if chunk_patch else SKILL_FOCUS_VALID
        uv = batch.get(uv_key)
        source_focus_valid = batch.get(focus_key)
        goal_valid = batch.get(valid_key)
        if uv is None or source_focus_valid is None or goal_valid is None:
            raise KeyError(
                f"{label} requires {uv_key}, {focus_key}, and {valid_key} "
                "for the top-camera patch target."
            )
        uv = uv.to(device=agent_logits.device, dtype=torch.float32)
        source_focus_valid = source_focus_valid.to(device=agent_logits.device).reshape(-1).bool()
        goal_valid = goal_valid.to(device=agent_logits.device).reshape(-1).bool()
        if source_focus_valid.shape != goal_valid.shape:
            raise ValueError("Top-camera focus and endpoint validity batch sizes differ.")
        if top_k > 1:
            uv = self._repeat_top_k(uv, top_k)
            goal_valid = self._repeat_top_k(goal_valid, top_k)
            source_focus_valid = self._repeat_top_k(source_focus_valid, top_k)
        def top_labels():
            cell_xy = torch.floor((uv + 1.0) * 0.5 * agent_grid).long().clamp(0, agent_grid - 1)
            valid = (
                goal_valid & torch.isfinite(uv).all(dim=-1) & (uv.abs() <= 1.0).all(dim=-1)
            )
            if 'skill_wrist_camera_matrix' in batch:
                valid = valid & source_focus_valid
            return cell_xy[:, 1] * agent_grid + cell_xy[:, 0], valid

        agent_cell, agent_valid = cached_training_target(
            batch, ('top_patch_labels', top_k, agent_grid, uv_key, valid_key, agent_logits.device), top_labels,
        )
        agent_loss, agent_metrics = wrist_patch_alignment_loss(
            agent_logits,
            agent_cell,
            agent_valid,
            grid=agent_grid,
            sigma=float(self.config.wrist_patch_align_target_sigma),
            prefix="agent_patch",
        )
        metrics.update(agent_metrics)
        metrics["agent_patch/raw_loss"] = scalar_metric(agent_loss.detach())
        if triple_aux:
            if not include_xyz:
                patch_weight = float(self.config.wrist_patch_align_loss_weight)
                metrics.update({
                    "agent_patch/weight": patch_weight,
                    "agent_patch/weighted": scalar_metric(patch_weight * agent_loss.detach()),
                    "wrist_patch/weight": patch_weight,
                    "wrist_patch/weighted": scalar_metric(patch_weight * wrist_loss.detach()),
                })
                return patch_weight * (agent_loss + wrist_loss), metrics
            xyz_loss, xyz_metrics = self._agent_end_state_alignment_loss(batch, agent_prediction, top_k=top_k)
            patch_weight = float(self.config.wrist_patch_align_loss_weight)
            xyz_weight = float(self.config.agent_end_state_loss_weight)
            metrics.update(xyz_metrics)
            metrics.update({
                "agent_patch/weight": patch_weight,
                "agent_patch/weighted": scalar_metric(patch_weight * agent_loss.detach()),
                "wrist_patch/weight": patch_weight,
                "wrist_patch/weighted": scalar_metric(patch_weight * wrist_loss.detach()),
                "agent_end_state/weight": xyz_weight,
                "agent_end_state/weighted": scalar_metric(xyz_weight * xyz_loss.detach()),
                "patch_alignment/raw_sum": scalar_metric((agent_loss + wrist_loss + xyz_loss).detach()),
            })
            return patch_weight * (agent_loss + wrist_loss) + xyz_weight * xyz_loss, metrics
        if chunk_patch:
            metrics["patch_alignment/chunk_end_target"] = 1.0
        return wrist_loss + agent_loss, metrics

    def _bimanual_spatial_alignment_loss(
        self, batch: dict, *, top_k: int, include_xyz: bool, readouts=None
    ) -> tuple[Tensor, dict[str, float]]:
        if top_k != 1:
            raise ValueError("ABC bimanual spatial auxiliary currently requires top_k=1.")
        if readouts is None:
            dual = self.model.predict_training_dual_auxiliaries(include_xyz=include_xyz)
            upper_loss, upper_metrics = self._bimanual_spatial_alignment_loss(
                batch, top_k=1, include_xyz=include_xyz, readouts=dual[0]
            )
            lower_loss, lower_metrics = self._bimanual_spatial_alignment_loss(
                batch, top_k=1, include_xyz=include_xyz, readouts=dual[1]
            )
            metrics = {f"vision_aux/upper/{key}": value for key, value in upper_metrics.items()}
            metrics.update({f"vision_aux/lower/{key}": value for key, value in lower_metrics.items()})
            metrics["vision_aux/dual_loss"] = scalar_metric((0.5 * (upper_loss + lower_loss)).detach())
            return 0.5 * (upper_loss + lower_loss), metrics

        top_left, top_right, wrist_left, wrist_right, xyz_prediction = readouts
        logits = (top_left, top_right, wrist_left, wrist_right)
        patches = logits[0].shape[-1]
        if any(value.shape[-1] != patches for value in logits):
            raise ValueError("ABC camera patch heads must use the same patch grid.")
        grid = int(round(math.sqrt(patches)))
        if grid * grid != patches:
            raise ValueError(f"ABC expected square patch logits, got {patches}.")

        top_uv = batch.get(SKILL_FOCUS_UV)
        top_valid = batch.get(SKILL_FOCUS_VALID)
        wrist_uv = batch.get(SKILL_WRIST_FOCUS_UV)
        wrist_valid = batch.get(SKILL_WRIST_FOCUS_VALID)
        wrist_clipped = batch.get(SKILL_WRIST_FOCUS_CLIPPED)
        if any(value is None for value in (top_uv, top_valid, wrist_uv, wrist_valid, wrist_clipped)):
            raise KeyError("ABC spatial auxiliary requires top and wrist UV/valid/clipped targets.")
        top_uv = top_uv.to(logits[0].device).float().reshape(-1, 2, 2)
        wrist_uv = wrist_uv.to(logits[0].device).float().reshape(-1, 2, 2)
        top_valid = top_valid.to(logits[0].device).bool().reshape(-1, 2)
        wrist_valid = wrist_valid.to(logits[0].device).bool().reshape(-1, 2)
        wrist_valid = wrist_valid & ~wrist_clipped.to(logits[0].device).bool().reshape(-1, 2)
        uv = torch.cat((top_uv[:, 0], top_uv[:, 1], wrist_uv[:, 0], wrist_uv[:, 1]), dim=0)
        valid = torch.cat((top_valid[:, 0], top_valid[:, 1], wrist_valid[:, 0], wrist_valid[:, 1]), dim=0)
        valid = valid & torch.isfinite(uv).all(dim=-1) & (uv.abs() <= 1.0).all(dim=-1)
        cells_xy = torch.floor((uv.clamp(-1, 1) + 1.0) * 0.5 * grid).long().clamp(0, grid - 1)
        cells = cells_xy[:, 1] * grid + cells_xy[:, 0]
        patch_loss, metrics = wrist_patch_alignment_loss(
            torch.cat(logits, dim=0), cells, valid,
            grid=grid,
            sigma=float(self.config.wrist_patch_align_target_sigma),
            prefix="bimanual_patch",
        )
        patch_weight = float(self.config.wrist_patch_align_loss_weight)
        total = patch_weight * patch_loss
        metrics["bimanual_patch/raw_loss"] = scalar_metric(patch_loss.detach())
        metrics["bimanual_patch/weighted"] = scalar_metric(total.detach())

        if include_xyz:
            endpoint = batch.get(SKILL_END_XYZ)
            endpoint_valid = batch.get(SKILL_END_XYZ_VALID)
            if endpoint is None or endpoint_valid is None or xyz_prediction is None:
                raise KeyError("ABC XYZ auxiliary requires endpoint XYZ, validity, and prediction.")
            endpoint = endpoint.to(xyz_prediction.device).float().reshape(-1, 2, 3)
            arm_valid = endpoint_valid.to(xyz_prediction.device).bool().reshape(-1, 2)
            q01 = xyz_prediction.new_tensor(self.config.bimanual_goal_xyz_q01).reshape(2, 3)
            q99 = xyz_prediction.new_tensor(self.config.bimanual_goal_xyz_q99).reshape(2, 3)
            target = 2.0 * (endpoint - q01) / (q99 - q01).clamp_min(1e-6) - 1.0
            prediction = xyz_prediction.float().reshape(-1, 2, 3)
            arm_valid = arm_valid & torch.isfinite(target).all(dim=-1)
            denominator = arm_valid.sum().clamp_min(1).to(prediction.dtype) * 3
            xyz_loss = ((prediction - target).square() * arm_valid[..., None]).sum() / denominator
            xyz_weight = float(self.config.agent_end_state_loss_weight)
            total = total + xyz_weight * xyz_loss
            metrics.update({
                "bimanual_xyz/loss": scalar_metric(xyz_loss.detach()),
                "bimanual_xyz/weighted": scalar_metric((xyz_weight * xyz_loss).detach()),
                "bimanual_xyz/valid_fraction": scalar_metric(arm_valid.float().mean().detach()),
            })
        return total, metrics

    def _agent_end_state_alignment_loss(self, batch: dict, prediction: Tensor, *, top_k: int):
        """Supervise absolute skill-end state8/XYZ3 on the saved PT quantile scale.

        XYZ is episode-grounded, rotation is axis-angle, fingers are measured
        positions (not an action command). UV visibility does not mask this
        target; only missing/invalid endpoint states do. GT never enters the
        Expert through this head; diffaux2 uses its own predicted XYZ instead.
        """
        xyz_only = bool(getattr(self.config, "predicts_xyz_only", False))
        dims = 3 if xyz_only else 8
        target, valid = batch.get(SKILL_END_STATE), batch.get(SKILL_END_STATE_VALID)
        if (target is None or target.ndim != 2 or valid is None
                or (target.shape[1] < 3 if xyz_only else target.shape[1] != 8)):
            shape = ">=3" if xyz_only else "8"
            raise KeyError(f"Diffaux requires raw skill_end_state [batch, {shape}] and skill_end_state_valid.")
        def normalized_target():
            selected = target[:, :dims].to(device=prediction.device, dtype=torch.float32)
            usable = valid.to(device=prediction.device).reshape(-1).bool()
            if usable.shape != (selected.shape[0],):
                raise ValueError("Diffaux endpoint validity must have one value per sample.")
            usable = usable & torch.isfinite(selected).all(-1)
            if top_k > 1:
                selected, usable = self._repeat_top_k(selected, top_k), self._repeat_top_k(usable, top_k)
            q01 = constant_tensor(self.config.chunk_end_state_q01[:dims], device=prediction.device)
            q99 = constant_tensor(self.config.chunk_end_state_q99[:dims], device=prediction.device)
            selected = torch.where(usable[:, None], selected, q01)
            selected = 2 * (selected - q01) / (q99 - q01).clamp_min(1e-6) - 1
            return selected, usable, usable.sum().clamp_min(1)

        target, valid, count = cached_training_target(
            batch, ('normalized_xyz', dims, top_k, prediction.device,
                    tuple(self.config.chunk_end_state_q01[:dims]), tuple(self.config.chunk_end_state_q99[:dims])),
            normalized_target,
        )
        if prediction.shape != target.shape:
            raise ValueError(f"Diffaux endpoint shape mismatch: {prediction.shape} vs {target.shape}.")
        error = prediction.float() - target
        loss = (error.square().mean(-1) * valid).sum() / count
        metrics = {
            "agent_end_state/raw_loss": scalar_metric(loss.detach()),
            "agent_end_state/valid_fraction": scalar_metric(valid.float().mean()),
        }
        for name, group in (("xyz", slice(0, 3)), ("rotation", slice(3, 6)), ("gripper", slice(6, 8))):
            if group.stop > dims:
                continue
            metrics[f"agent_end_state/{name}_mae_normalized"] = scalar_metric(
                (error.detach()[:, group].abs().mean(-1) * valid).sum() / count
            )
        return loss, metrics

    def _skill_start_patch_alignment_loss(self, batch: dict) -> tuple[Tensor, dict[str, float]]:
        """Use the SAME heads, but the held start images' own raw pose/UV.

        Called immediately after start encoding, before current encoding can
        overwrite the shared patch-readout caches. The top camera is static;
        its unaugmented target is saved separately from current-frame metadata.
        Wrist geometry is recomputed from the causal skill-start raw EEF pose.
        """
        start = batch.get(SKILL_START_STATE)
        if start is None or start.ndim != 2 or start.shape[1] < 6:
            raise KeyError("Start patch loss requires raw skill_start_state [batch, >=6].")
        if SKILL_START_FOCUS_UV not in batch or SKILL_START_FOCUS_VALID not in batch:
            raise KeyError(
                "Start patch loss requires skill_start_focus_uv/skill_start_focus_valid; "
                "use the updated SkillVLADataset (no dataset rebuild needed)."
            )
        start_batch = dict(batch)
        start_batch["skill_decoder_state"] = start
        start_batch[SKILL_FOCUS_UV] = batch[SKILL_START_FOCUS_UV]
        start_batch[SKILL_FOCUS_VALID] = batch[SKILL_START_FOCUS_VALID]
        if (getattr(self.config, "uses_start_xyz_auxiliary", False)
                and not getattr(self.config, "uses_separate_vision_tower_xyz", False)):
            return self._wrist_patch_alignment_loss(start_batch, top_k=1, include_xyz=False)
        return self._wrist_patch_alignment_loss(start_batch, top_k=1)

    def _start_xyz_auxiliary_loss(self, batch, skill_code, end_pose):
        """Supervise the current skill's endpoint from its start images only."""
        if getattr(self.config, "uses_current_bspline_vision", False):
            # Training-only branch. Never replace the current Expert vision or
            # the detached previous-skill plan with this start representation.
            state = batch.get(SKILL_START_STATE_NORMALIZED)
            if state is None:
                raise KeyError("Start XYZ auxiliary needs normalized skill-start state.")
            images = self._predictor_start_images(batch, force_both=True)
            self.model.encode_skill_start(
                images, pad_vector(state, self.config.max_state_dim), skill_code, end_pose,
            )
        # Held-start models already encoded these images in _prepare_start_vision.
        prediction = self.model.predict_training_gemma_xyz()
        return self._agent_end_state_alignment_loss(batch, prediction, top_k=1)

    def _visual_auxiliary_loss(self, batch, *, top_k, start_patch_result=None, start_xyz_result=None):
        start_xyz_only = (bool(getattr(self.config, "uses_start_xyz_auxiliary", False))
                          and not getattr(self.config, "uses_separate_vision_tower_xyz", False))
        kwargs = {"include_xyz": False} if start_xyz_only else {}
        loss, metrics = self._wrist_patch_alignment_loss(batch, top_k=top_k, **kwargs)
        if start_patch_result is not None:
            start_loss, start_metrics = start_patch_result
            current_loss = loss
            loss = 0.5 * (current_loss + start_loss)
            metrics.update({f"start_{key}": value for key, value in start_metrics.items()})
            metrics.update({
                "patch_alignment/current_loss": scalar_metric(current_loss.detach()),
                "patch_alignment/start_loss": scalar_metric(start_loss.detach()),
                "patch_alignment/symmetric_start": 1.0,
            })
        if start_xyz_only:
            if start_xyz_result is None:
                raise RuntimeError("Start XYZ auxiliary requires the start-image loss.")
            xyz_loss, xyz_metrics = start_xyz_result
            weight = float(self.config.agent_end_state_loss_weight)
            # Add AFTER patch averaging: XYZ retains its full 0.1 coefficient.
            loss = loss + weight * xyz_loss
            metrics.update({f"start_{key}": value for key, value in xyz_metrics.items()})
            metrics.update({
                "start_agent_end_state/weight": weight,
                "start_agent_end_state/weighted": scalar_metric(weight * xyz_loss.detach()),
            })
        if getattr(self.config, "uses_separate_vision_tower_xyz", False):
            metrics.update({
                key.replace("agent_end_state/", "bottleneck_xyz/"): value
                for key, value in list(metrics.items()) if "agent_end_state/" in key
            })
        return loss, metrics

    def _xyz_cond_end_pose(self, batch: dict, *, require_valid: bool = False) -> Tensor:
        """Skill-end EEF pose for Arch13/Arch14/Arch15/Arch20: XYZ (3) or, in Arch14/Arch15 pose mode,
        XYZ+axis-angle (6). Arch19 packs its goal with ``_skill_delta_goal`` instead.

        XYZ comes from ``skill_end_xyz`` with ``skill_end_state[:, :3]`` as fallback; the 6-D
        pose exists only in ``skill_end_state``. Training additionally demands the dataset's
        per-sample validity flag.
        """
        label = self.config.architecture_label
        pose_dim = 3 if self.config.skill_end_pose_mode == "xyz" else 6
        end_state = batch.get(SKILL_END_STATE)
        pose, valid = None, None
        if pose_dim == 3 and batch.get(SKILL_END_XYZ) is not None:
            pose, valid = batch[SKILL_END_XYZ], batch.get(SKILL_END_XYZ_VALID)
        elif end_state is not None and end_state.ndim == 2 and end_state.shape[1] >= pose_dim:
            pose, valid = end_state[:, :pose_dim], batch.get(SKILL_END_STATE_VALID)
        if pose is None:
            source = "skill_end_xyz (or skill_end_state)" if pose_dim == 3 else "skill_end_state"
            raise KeyError(f"{label} requires batch['{source}'] with a [batch, >={pose_dim}] skill-end pose.")
        pose = pose.float()
        if pose.ndim != 2 or pose.shape[1] != pose_dim:
            raise ValueError(f"{label} skill-end pose must have shape [batch, {pose_dim}], got {tuple(pose.shape)}.")
        if require_valid:
            if valid is None:
                raise KeyError(f"{label} training requires the skill-end pose validity flag in the batch.")
            if not bool(valid.reshape(-1).bool().all()) or not bool(torch.isfinite(pose).all()):
                raise ValueError(f"{label} requires a finite skill-end EEF pose for every training sample.")
        return pose

    def set_training_step(self, step: int) -> None:
        """Receive the true optimizer step so resumed runs keep the debug schedule."""
        self.model.set_training_step(step)

    def parameter_counts(self) -> dict[str, int]:
        def count(module: nn.Module | None, *, trainable: bool = False) -> int:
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
            "dino": count(self.model.dino),
            "conditioner": count(getattr(self.model, "cond_encoder", None)),
            "expert": count(self.model.gemma_expert),
            "dsbc": count(self.newtask_dsbc_head),
        }

    def training_debug_metrics(self) -> dict[str, float]:
        residual_metrics = {}
        if getattr(self.config, "uses_direct_action", False):
            shared_gradients = [p.grad.detach().float().square().sum()
                                for p in self.model.action_out_proj.parameters() if p.grad is not None]
            residual_metrics["direct/shared_head_grad_norm"] = (
                torch.stack(shared_gradients).sum().sqrt().item() if shared_gradients else 0.0
            )
        head = getattr(self.model, "residual_action_head", None)
        if head is not None:
            gradients = [p.grad.detach().float().square().sum() for p in head.parameters() if p.grad is not None]
            residual_metrics["residual/residual_head_grad_norm"] = (
                torch.stack(gradients).sum().sqrt().item() if gradients else 0.0
            )
        if not self.model._vsa_debug_active:
            return residual_metrics

        def grad_stats(module: nn.Module | None) -> tuple[float, float, float]:
            if module is None:
                return 0.0, 0.0, 0.0
            parameters = [
                parameter for parameter in module.parameters() if parameter.requires_grad
            ]
            if not parameters:
                return 0.0, 0.0, 0.0
            parameter_squared_sum = torch.stack(
                [parameter.detach().float().square().sum() for parameter in parameters]
            ).sum()
            parameter_count = sum(parameter.numel() for parameter in parameters)
            parameter_rms = (parameter_squared_sum / max(parameter_count, 1)).sqrt()
            gradients = [
                parameter.grad.detach().float()
                for parameter in parameters
                if parameter.grad is not None
            ]
            if not gradients:
                return 0.0, float(parameter_rms.item()), 0.0
            gradient_squared_sum = torch.stack(
                [gradient.square().sum() for gradient in gradients]
            ).sum()
            gradient_count = sum(gradient.numel() for gradient in gradients)
            gradient_rms = (gradient_squared_sum / max(gradient_count, 1)).sqrt()
            return (
                float(gradient_rms.item()),
                float(parameter_rms.item()),
                float((gradient_rms / parameter_rms.clamp_min(1e-12)).item()),
            )

        def module_list(*items: nn.Module | None) -> nn.ModuleList:
            return nn.ModuleList([item for item in items if item is not None])

        modules = {
            "dino": self.model.dino,
            "conditioner": self.model.cond_encoder,
            "expert": self.model.gemma_expert,
            "state_path": module_list(self.model.state_proj),
            "skill_path": module_list(self.model.skill_proj),
            "action_io": module_list(
                self.model.action_in_proj, self.model.action_out_proj
            ),
            "time_mlp": module_list(
                self.model.time_mlp_in, self.model.time_mlp_out
            ),
        }
        layerwise_interface = getattr(
            self.model, "layerwise_condition_readers", None
        )
        if layerwise_interface is not None:
            modules["layerwise_interface"] = module_list(
                layerwise_interface,
                getattr(self.model, "layerwise_condition_memory_norm", None),
                getattr(self.model, "visual_bridge_query_norm", None),
                getattr(self.model, "visual_bridge_attention", None),
            )
            layerwise_queries = getattr(
                self.model, "layerwise_latent_queries", None
            )
            if isinstance(layerwise_queries, nn.Parameter):
                modules["layerwise_queries"] = nn.ParameterList(
                    [layerwise_queries]
                )
        if self.model.mode_latent_mlp is not None:
            modules["mode_latent"] = self.model.mode_latent_mlp
        metrics = dict(residual_metrics)
        for name, module in modules.items():
            gradient_rms, parameter_rms, ratio = grad_stats(module)
            metrics[f"vsa_debug/gradient/preclip/{name}_grad_rms"] = gradient_rms
            metrics[f"vsa_debug/parameter/{name}_rms"] = parameter_rms
            metrics[f"vsa_debug/gradient/preclip/{name}_to_parameter_rms_ratio"] = ratio
        bridge_gates = getattr(self.model, "visual_bridge_gates", None)
        if bridge_gates is not None:
            active_gates = getattr(
                self.model, "_active_visual_bridge_gates", lambda: bridge_gates
            )()
            gate_gradient = bridge_gates.grad
            if (
                gate_gradient is not None
                and active_gates.numel() != bridge_gates.numel()
            ):
                active_layers = getattr(self.model, "current_bridge_layers", None)
                if active_layers is not None:
                    gate_gradient = gate_gradient[list(active_layers)]
                else:
                    start = bridge_gates.numel() - active_gates.numel()
                    gate_gradient = gate_gradient[start:]
            metrics["vsa_debug/bridge_gate/grad_rms"] = (
                0.0
                if gate_gradient is None
                else float(gate_gradient.detach().float().square().mean().sqrt().item())
            )
        # The scheduled training update is complete. Avoid carrying debug mode
        # into checkpoint-time evaluation or any auxiliary forward.
        self.model._vsa_debug_active = False
        return metrics

    def _torch_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.config.dtype == "bfloat16" else torch.float32

    def reset(self) -> None:
        self._vsa_top_crop = None
        self._action_queue = deque(maxlen=self.config.n_action_steps)
        self._preskill_identity = None
        self._preskill_plan_cache = None
        if hasattr(getattr(self, "model", None), "set_preskill_plan"):
            self.model.set_preskill_plan(None, None)
        self._start_vision_identity: Tensor | None = None
        self._start_vision_latent: Tensor | None = None
        self._start_xyz_identity: Tensor | None = None
        self._inference_start_xyz: Tensor | None = None
        self._independent_plan_identity = None
        self._independent_plan_latent = None
        self._independent_plan_prediction = None
        if hasattr(getattr(self, "model", None), "set_independent_plan"):
            self.model.set_independent_plan(None, None)
        if getattr(self.config, "uses_predicted_expert_xyz", False):
            self.model._last_predicted_expert_xyz = None
        if isinstance(getattr(self, "model", None), FullskillVisSkillExpert):
            self.model.set_skill_start_latent(None)
        self._mode_latent_cache: Tensor | None = None
        self._mode_latent_skill_code: Tensor | None = None
        # ``_training_skill_code`` refreshes these in the legacy GT/predicted
        # conditioning path. Joint calls ``_skill_code`` directly, so they must
        # still exist before the first VSA metrics block runs.
        self._last_predicted_skill_accuracy: Tensor | None = None
        self._last_predicted_diff_from_current: Tensor | None = None
        self._last_unique_predicted_skills: int | None = None
        self._last_hindsight_mode_noise: Tensor | None = None
        self._last_eval_baseline_mode_latent: Tensor | None = None
        self._last_eval_mode_latent: Tensor | None = None

    @torch.no_grad()
    def _inference_mode_latent(self, skill_code: Tensor) -> Tensor | None:
        """Keep one sampled mode code while the active discrete skill is unchanged."""
        if not getattr(self.config, "skill_flow_latent_best_of_n_enabled", False):
            return None
        flat_code = skill_code.detach().reshape(-1)
        needs_new_cache = (
            self._mode_latent_cache is None
            or self._mode_latent_skill_code is None
            or self._mode_latent_cache.shape[0] != flat_code.shape[0]
            or self._mode_latent_cache.device != flat_code.device
        )
        if needs_new_cache:
            self._mode_latent_cache = self.model.sample_mode_latent(
                (flat_code.shape[0],), flat_code.device
            )
            self._mode_latent_skill_code = flat_code.clone()
            return self._mode_latent_cache
        changed = flat_code != self._mode_latent_skill_code
        if bool(changed.any()):
            fresh = self.model.sample_mode_latent(
                (flat_code.shape[0],), flat_code.device
            )
            self._mode_latent_cache = torch.where(
                changed[:, None], fresh, self._mode_latent_cache
            )
            self._mode_latent_skill_code = flat_code.clone()
        return self._mode_latent_cache

    def _initialize_frozen_skill_predictor(
        self, checkpoint_path: str | Path | None
    ) -> None:
        predictor = self.model.skill_predictor
        if predictor is None:
            raise RuntimeError("Predicted-skill training requires a predictor module.")
        path = Path(str(checkpoint_path or ""))
        config_path = path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Stage-1 predictor config not found: {config_path}")
        source_config = json.loads(config_path.read_text())
        if source_config.get("type") not in {"skill_expert", "skill_aux"}:
            raise ValueError(
                "Predictor source must be a skill_expert or skill_aux checkpoint, got "
                f"{source_config.get('type')!r}."
            )
        if not source_config.get("train_skill_predictor", False):
            raise ValueError("Stage-1 predictor source has no trained predictor.")
        mismatches = [
            f"{field}: checkpoint={_predictor_contract_value(source_config, field)!r}, "
            f"current={getattr(self.config, field)!r}"
            for field in _PREDICTOR_CHECKPOINT_CONTRACT_FIELDS
            if _predictor_contract_value(source_config, field)
            != getattr(self.config, field)
        ]
        if mismatches:
            raise ValueError(
                "Stage-1 predictor module contract mismatch: " + "; ".join(mismatches)
            )
        if not bool(_predictor_contract_value(source_config, "skill_predictor_freeze_vlm")) or bool(
            _predictor_contract_value(source_config, "skill_predictor_train_vision_encoder")
        ):
            loaded = _load_complete_predictor_parameters(predictor, path)
        else:
            loaded = _load_learned_predictor_parameters(predictor, path)
        predictor.requires_grad_(False).eval()
        log.info(
            "Stage 1 <- frozen predictor %s: loaded %d learned tensors.",
            path,
            loaded,
        )

    def _initialize_joint_skill_predictor(
        self, checkpoint_path: str | Path | None
    ) -> None:
        """Warm-start the complete Predictor while adding fresh proprio adapters."""
        predictor = self.model.skill_predictor
        if predictor is None:
            raise RuntimeError("NewTask Joint requires a Predictor module.")
        path = Path(str(checkpoint_path or ""))
        config_path = path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Joint Predictor config not found: {config_path}")
        source = json.loads(config_path.read_text())
        if source.get("type") not in {"skill_expert", "skill_aux"} or not source.get(
            "train_skill_predictor", False
        ):
            raise ValueError(
                "Joint Predictor warm-start requires a trained skill_expert/skill_aux "
                "predictor checkpoint."
            )
        mismatches = [
            f"{field}: checkpoint={_predictor_contract_value(source, field)!r}, "
            f"current={getattr(self.config, field)!r}"
            for field in _PREDICTOR_CHECKPOINT_CONTRACT_FIELDS
            if field not in _PREDICTOR_VLM_ADAPTATION_FIELDS
            and field not in {
                "skill_predictor_start_proprio",
                "skill_predictor_start_proprio_dim",
            }
            and _predictor_contract_value(source, field)
            != getattr(self.config, field)
        ]
        if mismatches:
            raise ValueError(
                "Joint Predictor warm-start contract mismatch: " + "; ".join(mismatches)
            )
        loaded = _load_complete_predictor_parameters(
            predictor,
            path,
            allowed_missing_substrings=(
                "start_proprio_skill_projection.",
                "start_proprio_end_state_projection.",
            ),
        )
        predictor.requires_grad_(False).eval()
        log.info(
            "NewTask Joint <- Predictor %s: loaded %d tensors; fresh zero-init proprio adapters.",
            path,
            loaded,
        )

    def load_external_skill_predictor(
        self, checkpoint_path: str | Path | None
    ) -> None:
        """Override an existing predictor or attach one to a predictor-free VSA."""
        if self.model.skill_predictor is not None:
            self._initialize_frozen_skill_predictor(checkpoint_path)
            return

        path = Path(str(checkpoint_path or ""))
        config_path = path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Stage-1 predictor config not found: {config_path}")
        source_config = json.loads(config_path.read_text())
        if source_config.get("type") not in {"skill_expert", "skill_aux"}:
            raise ValueError(
                "Predictor source must be a skill_expert or skill_aux checkpoint, got "
                f"{source_config.get('type')!r}."
            )
        if not source_config.get("train_skill_predictor", False):
            raise ValueError("Stage-1 predictor source has no trained predictor.")
        # This branch attaches a predictor to a target that has none of its own,
        # so its unused skill_predictor_* defaults must not dictate the module
        # shape. Only the skill geometry has to agree; the module itself is
        # rebuilt from the source checkpoint that trained these weights.
        mismatches = [
            f"{field}: checkpoint={source_config.get(field)!r}, "
            f"current={getattr(self.config, field)!r}"
            for field in _PREDICTOR_SKILL_GEOMETRY_FIELDS
            if source_config.get(field) != getattr(self.config, field)
        ]
        if mismatches:
            raise ValueError(
                "Stage-1 predictor skill geometry mismatch: " + "; ".join(mismatches)
            )
        predictor_config = copy.deepcopy(self.config)
        # The predictor owns its backbone independently of the action policy.
        # In particular, a GR00T VSA can consume a pi0.5-trained skill/UV reader.
        predictor_config.skillvla_backbone = source_config.get("skillvla_backbone", "pi05")
        if predictor_config.skillvla_backbone.startswith("groot_"):
            predictor_base = Path(source_config["groot_base_path"])
            if not predictor_base.is_dir():
                # Saved paths belong to the training host. Remote evaluation
                # keeps the same pretrained assets under its own project root.
                project = next(
                    parent for parent in Path(__file__).resolve().parents
                    if (parent / "lerobot/src/lerobot").is_dir()
                )
                predictor_base = project / "models" / predictor_base.name
            predictor_config.groot_base_path = str(predictor_base)
        for field in _PREDICTOR_MODULE_FIELDS:
            value = _predictor_contract_value(source_config, field)
            if value is not None:
                setattr(predictor_config, field, value)

        predictor_dtype = self._torch_dtype()
        if predictor_config.skillvla_backbone != self.config.skillvla_backbone:
            # An independently trained backbone keeps its own saved precision.
            # GR00T's FP32 action policy must not double a BF16 pi0.5
            # predictor's memory or change its inference precision.
            predictor_config.dtype = source_config.get("dtype", predictor_config.dtype)
            predictor_dtype = (
                torch.bfloat16 if predictor_config.dtype == "bfloat16" else torch.float32
            )
        predictor_class = FrozenVLMSkillPredictor
        if predictor_config.skillvla_backbone.startswith("groot_"):
            from lerobot.policies.skill_groot.predictor import GrootSkillPredictor
            predictor_class = GrootSkillPredictor
        predictor = predictor_class(predictor_config).to(dtype=predictor_dtype)
        loaded = _load_complete_predictor_parameters(predictor, path)
        device = next(self.model.parameters()).device
        predictor.to(device=device)
        predictor.requires_grad_(False).eval()
        self.model.skill_predictor = predictor
        log.info(
            "Stage 1 <- attached external predictor %s: loaded %d tensors.",
            path,
            loaded,
        )

    def load_external_skill_head(
        self, checkpoint_path: str | Path | None
    ) -> None:
        """Replace only skill reader/head, preserving the active VLM and XYZ branch."""
        predictor = self.model.skill_predictor
        if predictor is None:
            raise RuntimeError(
                "Load a complete external predictor before overlaying its skill head."
            )
        path = Path(str(checkpoint_path or ""))
        config_path = path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Stage-1 predictor skill-head config not found: {config_path}"
            )
        source = json.loads(config_path.read_text())
        if source.get("type") not in {"skill_expert", "skill_aux"}:
            raise ValueError(
                "Predictor skill-head source must be a skill_expert or skill_aux "
                f"checkpoint, got {source.get('type')!r}."
            )
        if not source.get("train_skill_predictor", False):
            raise ValueError("Predictor skill-head source has no trained predictor.")
        if not bool(
            _predictor_contract_value(source, "skill_predictor_freeze_vlm")
        ) or bool(_predictor_contract_value(source, "skill_predictor_lora")) or bool(
            _predictor_contract_value(source, "skill_predictor_train_vision_encoder")
        ):
            raise ValueError(
                "A skill-head-only overlay requires a frozen-VLM, no-LoRA "
                "predictor checkpoint."
            )
        if not bool(predictor.config.skill_predictor_freeze_vlm) or bool(
            predictor.config.skill_predictor_lora
        ) or bool(predictor.config.skill_predictor_train_vision_encoder):
            raise ValueError(
                "The active predictor must also use a frozen VLM without LoRA "
                "for a skill-head-only overlay."
            )
        mismatches = [
            f"{field}: checkpoint={_predictor_contract_value(source, field)!r}, "
            f"active={getattr(predictor.config, field)!r}"
            for field in _PREDICTOR_CHECKPOINT_CONTRACT_FIELDS
            if _predictor_contract_value(source, field)
            != getattr(predictor.config, field)
        ]
        source_space = str(source.get("skill_code_space_id", "") or "").strip()
        active_space = str(
            getattr(predictor.config, "skill_code_space_id", "") or ""
        ).strip()
        if source_space and active_space and source_space != active_space:
            mismatches.append(
                "skill_code_space_id: "
                f"checkpoint={source_space!r}, active={active_space!r}"
            )
        if mismatches:
            raise ValueError(
                "Predictor skill-head contract mismatch: " + "; ".join(mismatches)
            )
        loaded = _load_skill_head_parameters(predictor, path)
        predictor.requires_grad_(False).eval()
        log.info(
            "Stage 1 <- skill reader/head overlay %s: loaded %d tensors; "
            "VLM and spatial branch unchanged.",
            path,
            loaded,
        )

    def load_external_terminator(
        self, checkpoint_path: str | Path | None
    ) -> None:
        """Attach or override the co-trained terminator used during evaluation."""
        path = Path(str(checkpoint_path or ""))
        config_path = path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Stage-1 terminator config not found: {config_path}")
        source_config = json.loads(config_path.read_text())
        if source_config.get("type") not in {"skill_expert", "skill_aux"}:
            raise ValueError(
                "Terminator source must be a skill_expert or skill_aux checkpoint, got "
                f"{source_config.get('type')!r}."
            )
        if not source_config.get("train_terminator", False):
            raise ValueError("Stage-1 terminator source has no trained terminator.")
        if source_config.get("skill_fsq_levels") != self.config.skill_fsq_levels:
            raise ValueError(
                "Stage-1 terminator FSQ mismatch: "
                f"checkpoint={source_config.get('skill_fsq_levels')!r}, "
                f"current={self.config.skill_fsq_levels!r}."
            )

        # Rebuild from the source checkpoint's complete terminator contract.
        # Reusing the target policy's attached module is incorrect when an
        # external overlay changes context (proprio/prev_action/none), camera
        # selection, fusion architecture, or vision backbone (ResNet/DINO).
        def optional_bool(key: str) -> bool | None:
            value = source_config.get(key)
            return None if value is None else bool(value)

        terminator_kwargs = dict(
            termination_only=optional_bool("terminator_termination_only"),
            progress_detach_backbone=optional_bool(
                "terminator_progress_detach_backbone"
            ),
            context=source_config.get("terminator_context"),
            cameras=source_config.get("terminator_cameras", "both"),
            default_arch=source_config.get("terminator_arch"),
            vision_backbone=source_config.get("terminator_vision_backbone"),
            freeze_vision_encoder=optional_bool(
                "terminator_freeze_vision_encoder"
            ),
        )
        if source_config.get("terminator_dino_model_path"):
            terminator_kwargs["dino_model_path"] = source_config["terminator_dino_model_path"]
        # Old checkpoints predate these optional contracts. Omitting absent
        # kwargs preserves the builder's historical defaults while still
        # reconstructing newer goal-conditioned/alignment terminators exactly.
        if "terminator_goal_xyz" in source_config:
            terminator_kwargs["goal_xyz"] = optional_bool("terminator_goal_xyz")
        if "terminator_goal_uv" in source_config:
            terminator_kwargs["goal_uv"] = optional_bool("terminator_goal_uv")
        if "terminator_skill_skip" in source_config:
            terminator_kwargs["skill_skip"] = optional_bool("terminator_skill_skip")
        if "terminator_current_proprio" in source_config:
            terminator_kwargs["current_proprio"] = optional_bool("terminator_current_proprio")
        if "terminator_proprio_history" in source_config:
            terminator_kwargs["history_mask_padding"] = bool(source_config.get("terminator_history_mask_padding", False))
            terminator_kwargs["history_reset_on_skill"] = bool(source_config.get("terminator_history_reset_on_skill", False))
            terminator_kwargs["proprio_history"] = optional_bool(
                "terminator_proprio_history"
            )
            terminator_kwargs["history_length"] = int(
                source_config.get("terminator_history_length", 20)
            )
            terminator_kwargs["history_dim"] = int(
                source_config.get("terminator_history_dim", 128)
            )
            terminator_kwargs["history_layers"] = int(
                source_config.get("terminator_history_layers", 2)
            )
            terminator_kwargs["history_heads"] = int(
                source_config.get("terminator_history_heads", 4)
            )
        if "terminator_start_proprio" in source_config:
            terminator_kwargs["start_proprio"] = optional_bool(
                "terminator_start_proprio"
            )
        if "terminator_proprio_conditioning" in source_config:
            terminator_kwargs["proprio_conditioning"] = str(
                source_config["terminator_proprio_conditioning"]
            )
        if "terminator_proprio_noise_magnitude" in source_config:
            terminator_kwargs["proprio_noise_magnitude"] = float(
                source_config["terminator_proprio_noise_magnitude"]
            )
            terminator_kwargs["proprio_noise_distribution"] = str(
                source_config.get(
                    "terminator_proprio_noise_distribution", "uniform"
                )
            )
            terminator_kwargs["proprio_noise_exclude_last_n"] = int(
                source_config.get("terminator_proprio_noise_exclude_last_n", 2)
            )
            terminator_kwargs["proprio_noise_clamp"] = bool(
                source_config.get("terminator_proprio_noise_clamp", True)
            )
        if "terminator_agent_patch_align_weight" in source_config:
            terminator_kwargs["agent_patch_alignment"] = (
                float(source_config["terminator_agent_patch_align_weight"]) > 0.0
            )
        if "terminator_wrist_patch_align_weight" in source_config:
            terminator_kwargs["wrist_patch_alignment"] = (
                float(source_config["terminator_wrist_patch_align_weight"]) > 0.0
            )
        if "terminator_chunk_end_pose_mode" in source_config:
            terminator_kwargs["chunk_end_pose_mode"] = str(
                source_config["terminator_chunk_end_pose_mode"]
            )
            terminator_kwargs["chunk_end_state_dim"] = int(
                source_config.get("terminator_chunk_end_state_dim", 8)
            )
        terminator = build_trainable_fsq_terminator(
            self.config.fsq_path, **terminator_kwargs
        ).to(dtype=torch.float32)
        loaded = _load_complete_terminator_parameters(terminator, path)
        device = next(self.model.parameters()).device
        terminator.to(device=device, dtype=torch.float32)
        terminator.requires_grad_(False).eval()
        self.model.fsq_term_train = terminator
        log.info(
            "Stage 1 <- external terminator %s: loaded %d tensors.",
            path,
            loaded,
        )

    def load_external_image_only_terminator(
        self, checkpoint_path: str | Path | None
    ) -> None:
        """Attach the image-only terminator trained by ``skill_aux``."""
        path = Path(str(checkpoint_path or ""))
        config_path = path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Stage-1 image-only terminator config not found: {config_path}"
            )
        source_config = json.loads(config_path.read_text())
        if source_config.get("type") != "skill_aux":
            raise ValueError(
                "Image-only terminator source must be a skill_aux checkpoint, got "
                f"{source_config.get('type')!r}."
            )
        if not source_config.get("train_image_only_terminator", False):
            raise ValueError(
                "Stage-1 image-only terminator source has no trained image-only "
                "terminator."
            )
        if source_config.get("skill_fsq_levels") != self.config.skill_fsq_levels:
            raise ValueError(
                "Stage-1 image-only terminator FSQ mismatch: "
                f"checkpoint={source_config.get('skill_fsq_levels')!r}, "
                f"current={self.config.skill_fsq_levels!r}."
            )

        terminator = getattr(self.model, "fsq_image_term_train", None)
        if terminator is None:
            terminator = build_fsq_image_only_terminator(
                self.config.fsq_path,
                termination_only=bool(
                    source_config.get("image_only_terminator_termination_only", False)
                ),
            ).to(dtype=torch.float32)
        loaded = _load_complete_terminator_parameters(
            terminator,
            path,
            prefix="model.fsq_image_term_train.",
            label="image-only terminator",
        )
        device = next(self.model.parameters()).device
        terminator.to(device=device, dtype=torch.float32)
        terminator.requires_grad_(False).eval()
        self.model.fsq_image_term_train = terminator
        log.info(
            "Stage 1 <- external image-only terminator %s: loaded %d tensors.",
            path,
            loaded,
        )

    def image_only_terminator_predict(
        self,
        true_code: Tensor,
        image: Tensor,
        wrist_image: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run an attached image-only terminator on current camera frames."""
        terminator = getattr(self.model, "fsq_image_term_train", None)
        if terminator is None:
            raise RuntimeError("Image-only terminator is unavailable.")
        device = next(terminator.parameters()).device
        dtype = next(terminator.parameters()).dtype
        z_q = self.model._code_to_zq(  # noqa: SLF001
            true_code.to(self.model._fsq_strides.device)  # noqa: SLF001
        ).to(device=device, dtype=dtype)
        return terminator(
            z_q,
            image.to(device=device, dtype=dtype),
            wrist_image.to(device=device, dtype=dtype),
        )

    # I/O interface layers stay on AdamW under the Muon probe, following the
    # standard Muon convention of excluding embeddings and heads. Non-2D
    # tensors (norms, biases, DINO patch/cls embeddings) are excluded by shape.
    _MUON_ADAMW_ONLY_NAME_PARTS = (
        "embed",
        "action_in_proj",
        "action_out_proj",
        "residual_action_head",
        "state_proj",
        "visual_state_film",
        "skill_proj",
        "image_proj",
        "layerwise_latent_queries",
    )

    def _maybe_split_param_groups_for_muon(self, groups: list[dict]) -> list[dict]:
        """With use_muon, split each group into Muon(2D)/AdamW halves; else no-op."""
        if not getattr(self.config, "use_muon", False):
            return groups
        adamw_only_ids = {
            id(parameter)
            for name, parameter in self.named_parameters()
            if any(part in name for part in self._MUON_ADAMW_ONLY_NAME_PARTS)
        }
        return split_param_groups_for_muon(groups, adamw_only_ids)

    def get_optim_params(self) -> list[dict]:
        """Return only action-model and DINO groups; auxiliaries are frozen."""
        if self.config.termination_only_training:
            self._freeze_for_termination_only()
            return [{"params": list(self.model.vlm_termination_bottleneck.parameters()),
                     "group_name": "vlm_termination", "lr_scale": 1.0}]
        joint_predictor = None
        joint_terminator = None
        for name in (
            "skill_predictor",
            "fsq_term_train",
            "fsq_image_term_train",
            "fsq_wrist_term_train",
        ):
            auxiliary = getattr(self.model, name, None)
            if auxiliary is not None:
                auxiliary.requires_grad_(False).eval()
                if name == "skill_predictor" and self.config.newtask_joint_enabled:
                    joint_predictor = auxiliary
                if (
                    name == "fsq_term_train"
                    and self.config.newtask_joint_enabled
                    and self.config.newtask_joint_terminator_enabled
                ):
                    joint_terminator = auxiliary
        groups = self._get_cond_gemma_optim_params()

        if joint_terminator is not None:
            joint_terminator.requires_grad_(True)
            if bool(getattr(joint_terminator, "freeze_vision_encoder", False)):
                joint_terminator.vision_encoder.requires_grad_(False).eval()
            terminator_parameters = [
                parameter
                for parameter in joint_terminator.parameters()
                if parameter.requires_grad
            ]
            if terminator_parameters:
                scale = float(self.config.newtask_joint_terminator_lr_scale)
                groups.append(
                    {
                        "params": terminator_parameters,
                        "lr": self.config.optimizer_lr * scale,
                        "lr_scale": scale,
                        "group_name": "joint_terminator",
                    }
                )
            joint_terminator.train(self.training)
            if bool(getattr(joint_terminator, "freeze_vision_encoder", False)):
                joint_terminator.vision_encoder.eval()

        if joint_predictor is None:
            return groups

        # Joint defaults to a frozen, deterministic VLM.  Only the two readers,
        # heads, and zero-initialized proprio adapters are registered here.
        joint_predictor.set_train_vlm_base(
            not self.config.skill_predictor_freeze_vlm
        )
        for parameter in joint_predictor.reader_head_parameters():
            parameter.requires_grad_(True)
        predictor_parameters = [
            parameter
            for parameter in joint_predictor.reader_head_parameters()
            if parameter.requires_grad
        ]
        if predictor_parameters:
            scale = float(self.config.newtask_joint_predictor_lr_scale)
            groups.append(
                {
                    "params": predictor_parameters,
                    "lr": self.config.optimizer_lr * scale,
                    "lr_scale": scale,
                    "group_name": "joint_predictor_heads",
                }
            )
        vlm_parameters = joint_predictor.vlm_parameters()
        if vlm_parameters:
            if self.config.gradient_checkpointing:
                joint_predictor.gradient_checkpointing_enable()
            scale = float(self.config.skill_predictor_vlm_lr_scale)
            groups.append(
                {
                    "params": vlm_parameters,
                    "lr": self.config.optimizer_lr * scale,
                    "lr_scale": scale,
                    "group_name": "joint_predictor_vlm",
                }
            )
        joint_predictor.train(self.training)
        return groups

    def isolated_main_optimizer_grad_groups(self) -> dict[str, list[nn.Parameter]]:
        """Clip parameter-disjoint auxiliaries independently from the VSA graph."""
        groups: dict[str, list[nn.Parameter]] = {}
        if self.config.uses_detached_termination_bottleneck:
            parameters = [p for p in self.model.vlm_termination_bottleneck.parameters() if p.requires_grad]
            if parameters:
                groups["vlm_termination"] = parameters
        if (
            self.config.newtask_joint_enabled
            and self.config.newtask_joint_terminator_enabled
        ):
            terminator = getattr(self.model, "fsq_term_train", None)
            if terminator is not None:
                parameters = [
                    parameter
                    for parameter in terminator.parameters()
                    if parameter.requires_grad
                ]
                if parameters:
                    # Preserve the trainer's existing train_terminator W&B route.
                    groups["terminator"] = parameters
        dsbc_head = getattr(self, "newtask_dsbc_head", None)
        if dsbc_head is not None:
            parameters = [
                parameter
                for parameter in dsbc_head.parameters()
                if parameter.requires_grad
            ]
            if parameters:
                groups["dsbc"] = parameters
        return groups

    def _get_cond_gemma_optim_params(self) -> list[dict]:
        """Build Cond-Gemma action-model and relative-DINO-LR groups only."""
        excluded_ids: set[int] = set()
        dino_parameters = []
        condition_vlm = getattr(self.config, "uses_pi05_vlm_vision", False)
        image_encoder = self.model.cond_encoder.vlm.vision_tower if condition_vlm else self.model.dino
        if (
            image_encoder is not None
            and not self.config.freeze_vision_encoder
        ):
            dino_parameters = [
                parameter
                for parameter in image_encoder.parameters()
                if parameter.requires_grad
            ]
            excluded_ids.update(id(parameter) for parameter in dino_parameters)

        base_parameters = [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in excluded_ids
        ]
        groups = (
            [{"params": base_parameters, "group_name": "cond_gemma", "lr_scale": 1.0}]
            if base_parameters
            else []
        )
        if dino_parameters:
            # dino_lr is retained only so historical saved configs remain loadable.
            # New unified Stage-1 runs always use the relative dino_lr_scale.
            dino_lr = (
                self.config.dino_lr
                if self.config.dino_lr is not None
                else self.config.optimizer_lr * self.config.dino_lr_scale
            )
            groups.append(
                {
                    "params": dino_parameters,
                    "lr": dino_lr,
                    "lr_scale": dino_lr / self.config.optimizer_lr,
                    "group_name": "siglip" if condition_vlm else "dino",
                }
            )
        groups = self._maybe_split_param_groups_for_muon(groups)
        for group in groups:
            log.info(
                "Stage-1 optimizer group %s: %.1fM params, lr_scale=%g, lr=%g",
                group.get("group_name", "unnamed"),
                sum(parameter.numel() for parameter in group["params"]) / 1e6,
                float(group.get("lr_scale", 1.0)),
                float(group.get("lr", self.config.optimizer_lr)),
            )
        return groups

    def _collect_images(self, batch: dict, *, for_predictor: bool = False) -> list[Tensor]:
        device = next(self.parameters()).device
        wrist_only = self.config.architecture_label.startswith(
            WRIST_ONLY_ARCH_PREFIXES
        ) and not for_predictor
        camera_keys = (
            ("observation.images.wrist_image",)
            if wrist_only else
            tuple(getattr(
                self.config,
                "skill_image_keys",
                ("observation.images.image", "observation.images.wrist_image"),
            ))
        )
        if for_predictor and not getattr(self.model.skill_predictor, "uses_wrist", True):
            camera_keys = ("observation.images.image",)
        missing = [key for key in camera_keys if key not in batch]
        if missing:
            raise ValueError(
                f"Stage 1 requires {'wrist' if wrist_only else 'the configured ordered'} cameras; "
                f"missing={missing}."
            )
        images = []
        for key in camera_keys:
            image = batch[key].to(device=device).float()
            if image.ndim == 4 and image.shape[1] != 3 and image.shape[-1] == 3:
                image = image.permute(0, 3, 1, 2)
            images.append(image)
        return images

    def _skill_code(self, batch: dict) -> Tensor:
        # SkillVLADataset already resolves one coherent transition-jitter draw for
        # skill-start images/state and its target code. Reuse that same code for VSA.
        if "skill_code" in batch:
            code = batch["skill_code"].view(-1).long()
            if "skill_sequence" in batch and "skill_index" in batch:
                sequence = batch["skill_sequence"].long()
                current_index = batch["skill_index"].long().view(-1).clamp(
                    0, sequence.shape[1] - 1
                )
                current_code = sequence.gather(1, current_index[:, None]).squeeze(1)
                self._last_transition_jitter_fraction = (
                    code != current_code
                ).float().mean()
            else:
                self._last_transition_jitter_fraction = torch.zeros(
                    (), device=code.device
                )
            return code.clamp(0, self.config.skill_vocab_size - 1)

        # Compatibility fallback for raw frame datasets and direct policy tests.
        sequence = batch["skill_sequence"].long()
        index = batch["skill_index"].long().reshape(-1)
        index = index.clamp(0, sequence.shape[1] - 1)
        if self.training and self.config.transition_jitter_pmax > 0:
            from lerobot.policies.skillVLA.skill_jitter import choose_jitter_torch  # noqa: PLC0415

            original_index = index
            directional_values = {
                "early_start_pmax": getattr(
                    self.config, "transition_jitter_early_start_pmax", -1
                ),
                "late_start_pmax": getattr(
                    self.config, "transition_jitter_late_start_pmax", -1
                ),
                "early_end_pmax": getattr(
                    self.config, "transition_jitter_early_end_pmax", -1
                ),
                "late_end_pmax": getattr(
                    self.config, "transition_jitter_late_end_pmax", -1
                ),
            }
            directional_kwargs = (
                directional_values
                if any(value >= 0 for value in directional_values.values())
                else {}
            )
            index, _ = choose_jitter_torch(
                index,
                batch["skill_ds"].long().reshape(-1),
                batch["skill_de"].long().reshape(-1),
                batch["skill_sequence_len"].long().reshape(-1),
                self.config.transition_jitter_pmax,
                distribution=self.config.transition_jitter_distribution,
                **directional_kwargs,
            )
            index = index.clamp(0, sequence.shape[1] - 1)
            self._last_transition_jitter_fraction = (index != original_index).float().mean()
        else:
            self._last_transition_jitter_fraction = torch.zeros((), device=index.device)
        return sequence.gather(1, index[:, None]).squeeze(1).clamp(
            0, self.config.skill_vocab_size - 1
        )

    def _prepare_preskill_memory(self, batch, *, inference=False):
        """Detached previous observation plan; cache by occurrence, never by FSQ code alone."""
        if not getattr(self.config, "uses_bspline_preskill_memory", False):
            return
        from lerobot.policies.skillVLA import preskill_plan as memory

        device = next(self.parameters()).device
        valid = batch[memory.VALID].to(device).reshape(-1).bool()
        count = valid.shape[0]
        identity = None
        changed = torch.ones_like(valid)
        if inference:
            if memory.CACHE_ID not in batch:
                raise KeyError("Preskill inference requires an occurrence cache id, including at BOS.")
            identity = batch[memory.CACHE_ID].to(device).reshape(-1)
            old = getattr(self, "_preskill_identity", None)
            if old is not None and old.shape == identity.shape:
                changed = old != identity
        cache = getattr(self, "_preskill_plan_cache", None)
        if not inference or cache is None or cache.shape[0] != count:
            plan = torch.zeros(
                count, self.config.bspline_tokens, self.config.visual_bottleneck_width,
                device=device, dtype=torch.float32,
            )
            changed = torch.ones_like(valid)
        else:
            plan = self._preskill_plan_cache.clone()
        selected = changed & valid
        if bool(selected.any()):
            previous = {
                "observation.images.image": batch[memory.IMAGE][selected],
                "observation.images.wrist_image": batch[memory.WRIST_IMAGE][selected],
                SKILL_START_STATE: batch[memory.START_STATE][selected],
                SKILL_END_STATE: batch[memory.END_STATE][selected],
            }
            if getattr(self.config, "uses_top_uv_goal", False):
                previous[SKILL_FOCUS_UV] = batch[memory.FOCUS_UV][selected]
                previous[SKILL_FOCUS_VALID] = batch[memory.FOCUS_VALID][selected]
            if getattr(self.config, "uses_gt_expert_xyz", False) and self.training:
                from lerobot.policies.skill_aux.terminator_uv import TOP_CAMERA
                previous[TOP_CAMERA] = batch[TOP_CAMERA][selected]
            state = pad_vector(batch[memory.STATE_NORMALIZED][selected].to(device), self.config.max_state_dim)
            goal = self._skill_delta_goal(previous)
            encoded = self.model.encode_preskill_plan(
                self._collect_images(previous), state, batch[memory.CODE][selected].to(device).long(), goal,
            )
            plan[selected] = encoded.detach()
        plan[~valid] = 0
        if inference:
            self._preskill_identity = identity.detach().clone()
            self._preskill_plan_cache = plan.detach()
        self.model.set_preskill_plan(plan, valid)

    @staticmethod
    def _start_observation_identity(batch, skill_code):
        occurrence = batch.get("skill_start_cache_id")
        parts = [skill_code.reshape(-1, 1).float()]
        if occurrence is not None:
            parts.append(occurrence.reshape(-1, 1).float())
        elif SKILL_START_STATE in batch:
            parts.append(batch[SKILL_START_STATE][:, :3].float())
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def _inference_start_xyz_goal(self, batch, skill_code):
        """Predict once per skill occurrence, using its actual start observation."""
        goal = self._uv_goal_with_start_xyz(batch)
        identity = self._start_observation_identity(batch, skill_code)
        old = getattr(self, "_start_xyz_identity", None)
        fresh = old is None or old.shape != identity.shape
        changed = torch.ones(identity.shape[0], dtype=torch.bool, device=identity.device) if fresh else (old != identity).any(-1)
        if bool(changed.any()):
            state = batch.get(SKILL_START_STATE_NORMALIZED, batch[OBS_STATE])
            state = pad_vector(state, self.config.max_state_dim)
            images = self._predictor_start_images(batch, force_both=True) if "skill_start_image" in batch else self._collect_images(batch)
            latent = self.model.encode_skill_start(
                [image[changed] for image in images], state[changed], skill_code[changed], goal[changed],
            )
            normalized = self.model.predict_start_xyz().float()
            q01 = normalized.new_tensor(self.config.chunk_end_state_q01[:3])
            q99 = normalized.new_tensor(self.config.chunk_end_state_q99[:3])
            xyz = (normalized + 1) * .5 * (q99 - q01).clamp_min(1e-6) + q01
            if xyz.shape != (int(changed.sum()), 3) or not bool(torch.isfinite(xyz).all()):
                raise RuntimeError("Start-image XYZ head returned invalid predictions; no GT fallback is allowed.")
            if fresh:
                self._inference_start_xyz = xyz.detach().clone()
            else:
                self._inference_start_xyz = self._inference_start_xyz.clone()
                self._inference_start_xyz[changed] = xyz.detach()
            self._start_xyz_identity = identity.detach().clone()
            if not self.config.uses_current_bspline_vision:
                if fresh:
                    self._start_vision_latent = latent.detach().clone()
                else:
                    self._start_vision_latent = self._start_vision_latent.clone()
                    self._start_vision_latent[changed] = latent.detach()
                # Reuse this same encoding for the held-start visual bridge.
                self._start_vision_identity = identity.detach().clone()
        return torch.cat((goal, self._inference_start_xyz), dim=-1)

    def get_inference_goal_xyz(self):
        """The XYZ actually used by the latest Expert call, in grounded metres."""
        xyz = (
            getattr(self.model, "_last_predicted_expert_xyz", None)
            if getattr(self.config, "uses_predicted_expert_xyz", False)
            else getattr(self, "_inference_start_xyz", None)
        )
        if xyz is None:
            raise RuntimeError("No Expert XYZ prediction is available for this rollout yet.")
        return xyz.detach().clone()

    @torch.no_grad()
    def predict_expert_xyz(self, batch: dict) -> Tensor:
        """Run only the diffaux3/4 start-image XYZ head.

        This is the simulator-free diagnostic counterpart of rollout inference:
        it uses the exact same encoding, quantile inverse-normalization and
        occurrence cache, but never samples an action chunk.
        """
        self.eval()
        if not getattr(self.config, "uses_start_predicted_expert_xyz", False):
            raise RuntimeError(
                "predict_expert_xyz is available only for diffaux3/4 checkpoints "
                "with a start-image XYZ head."
            )
        skill_code = self._skill_code(batch)
        packed_goal = self._inference_start_xyz_goal(batch, skill_code)
        return packed_goal[:, -3:].detach().clone()

    def _prepare_start_vision(self, batch, skill_code, end_pose, *, inference=False):
        """Prepare held-start models; current-only Bspline needs no separate pass/cache."""
        if getattr(self.config, "omits_start_vision", False):
            return
        if inference and getattr(self.config, "uses_vanila_expert", False):
            return
        if (self.config.architecture_label not in START_VISION_ARCH_LABELS
                or getattr(self.config, "uses_current_bspline_vision", False)):
            return
        if inference and not getattr(self.config, "uses_skill_prefix_vision", True):
            return  # No prefix image conditioning or Expert XYZ prediction.
        start_state = batch.get(SKILL_START_STATE_NORMALIZED)
        if start_state is None:
            if not inference:
                raise KeyError("Fullskill visual models need normalized skill-start state from their preprocessor.")
            start_state = batch[OBS_STATE]
        start_state = pad_vector(start_state, self.config.max_state_dim)
        images = self._predictor_start_images(batch, force_both=True) if "skill_start_image" in batch else None
        if images is None:
            if not inference:
                raise KeyError("Fullskill visual models need jitter-consistent skill-start images.")
            images = self._collect_images(batch)
        if not inference:
            self.model.set_skill_start_latent(self.model.encode_skill_start(
                images, start_state, skill_code, end_pose,
            ))
            return
        # The evaluator supplies an occurrence id: consecutive equal codes still
        # represent different skill activations. Raw callers fall back to code
        # and an explicitly latched start XYZ when available.
        identity = self._start_observation_identity(batch, skill_code)
        old = getattr(self, "_start_vision_identity", None)
        changed = (torch.ones(identity.shape[0], dtype=torch.bool, device=identity.device)
                   if old is None or old.shape != identity.shape
                   else (old != identity).any(dim=-1))
        if changed.any():
            encoded = self.model.encode_skill_start(
                [image[changed] for image in images], start_state[changed],
                skill_code[changed], None if end_pose is None else end_pose[changed],
            )
            if old is None or old.shape != identity.shape:
                self._start_vision_latent = encoded.detach().clone()
            else:
                self._start_vision_latent = self._start_vision_latent.clone()
                self._start_vision_latent[changed] = encoded.detach()
            self._start_vision_identity = identity.detach().clone()
        self.model.set_skill_start_latent(self._start_vision_latent)

    def _prepare_independent_skill_plan(self, batch, skill_code, end_pose, *, inference=False, supervise=True):
        if not getattr(self.config, "uses_independent_skill_planner", False):
            return None
        if inference and self.config.uses_dual_bottleneck:
            return None  # No auxiliary denoising chain during action inference.
        if inference and not self.config.reads_bspline_plan:
            self.model.set_independent_plan(None, None)
            return None
        if not inference:
            target = None
            if supervise:
                if SKILL_BSPLINE_STATES not in batch:
                    raise KeyError("Independent planner requires skill_bspline_states.")
                target = batch[SKILL_BSPLINE_STATES].to(device=skill_code.device, dtype=torch.float32)
                expected = (
                    skill_code.shape[0],
                    self.config.bspline_tokens,
                    getattr(self.config, "skill_plan_state_dim", 8),
                )
                if tuple(target.shape) != expected or not bool(torch.isfinite(target).all()):
                    raise ValueError(f"Independent planner target must be finite {expected}.")
                low, high = self.config.bspline_plan_quantiles
                q01 = constant_tensor(low, device=target.device, dtype=target.dtype)
                q99 = constant_tensor(high, device=target.device, dtype=target.dtype)
                target = 2 * (target - q01) / (q99 - q01).clamp_min(1e-6) - 1
            if self.config.uses_dual_bottleneck:
                return target  # The action forward will share its current VLM graph with FM.
            plan, prediction, flow_loss = self.model.generate_independent_plan(skill_code, end_pose, target=target)
            self.model.set_independent_plan(plan, prediction)
            return flow_loss

        identity = self._start_observation_identity(batch, skill_code)
        old = self._independent_plan_identity
        fresh = old is None or old.shape != identity.shape
        changed = (torch.ones(identity.shape[0], device=identity.device, dtype=torch.bool)
                   if fresh else (old != identity).any(-1))
        if bool(changed.any()):
            plan, prediction, _ = self.model.generate_independent_plan(
                skill_code[changed], end_pose[changed],
                start_latent=(self.model._required_start_latent()[changed]
                              if self.config.uses_skill_prefix_vision else None),
            )
            if fresh:
                self._independent_plan_latent = plan.detach().clone()
                self._independent_plan_prediction = prediction.detach().clone()
            else:
                self._independent_plan_latent = self._independent_plan_latent.clone()
                self._independent_plan_prediction = self._independent_plan_prediction.clone()
                self._independent_plan_latent[changed] = plan.detach()
                self._independent_plan_prediction[changed] = prediction.detach()
            self._independent_plan_identity = identity.detach().clone()
        self.model.set_independent_plan(self._independent_plan_latent, self._independent_plan_prediction)
        return None

    def _predictor_start_images(self, batch: dict, *, force_both: bool = False) -> list[Tensor]:
        device = next(self.parameters()).device
        images = []
        keys = ("skill_start_image", "skill_start_wrist_image")
        if not force_both and not getattr(getattr(self.model, "skill_predictor", None), "uses_wrist", True):
            keys = keys[:1]
        for key in keys:
            if key not in batch:
                raise ValueError(
                    f"Missing {key!r}; Stage-1 predictor training requires SkillVLADataset."
                )
            image = batch[key].to(device=device).float()
            if image.ndim == 4 and image.shape[1] != 3 and image.shape[-1] == 3:
                image = image.permute(0, 3, 1, 2)
            images.append(image)
        return images

    def _predictor_start_proprio(self, batch: dict) -> Tensor | None:
        predictor = self.model.skill_predictor
        if predictor is None or not getattr(
            predictor.config, "skill_predictor_start_proprio", False
        ):
            return None
        if SKILL_START_STATE_NORMALIZED in batch:
            return batch[SKILL_START_STATE_NORMALIZED]
        if OBS_STATE in batch:
            # At a runtime boundary the current normalized proprioception is
            # exactly the new skill-start proprioception.
            return batch[OBS_STATE]
        raise KeyError(
            "Predictor start-proprio adapter requires normalized skill-start state."
        )

    @torch.no_grad()
    def _predicted_training_skill_code(self, batch: dict) -> Tensor:
        """Predict the held skill from the dataset's jittered skill-start view."""
        predictor = self.model.skill_predictor
        if predictor is None:
            raise RuntimeError("Predicted-skill training has no loaded predictor.")
        device = next(self.parameters()).device
        return predictor.predict(
            self._predictor_start_images(batch),
            batch[OBS_LANGUAGE_TOKENS].to(device),
            batch[OBS_LANGUAGE_ATTENTION_MASK].to(device),
            self._predictor_start_proprio(batch),
            **self._predictor_history_kwargs(batch),
        ).view(-1).long()

    def _predictor_history_kwargs(self, batch: dict) -> dict:
        predictor = self.model.skill_predictor
        config = getattr(predictor, "config", self.config)
        from lerobot.configs.skill_predictor_modes import predictor_uses_previous_skill
        if not predictor_uses_previous_skill(getattr(config, "skill_predictor_mode", "mode1")):
            return {}
        previous = batch.get("skill_previous_code")
        if previous is None:
            raise ValueError("Preskill Predictor requires skill_previous_code (-1 for episode BOS).")
        return {"previous_skill_code": previous.to(next(predictor.parameters()).device)}

    def _predictor_skill_hidden(self, batch, memory, key_ignore, start_state):
        predictor = self.model.skill_predictor
        history = self._predictor_history_kwargs(batch)
        if history:
            return predictor.skill_reader_hidden(memory, key_ignore, start_state, **history)
        condition = predictor.start_proprio_condition(
            start_state, branch="skill", dtype=memory.dtype
        )
        return predictor.reader(memory, key_ignore, probe_condition=condition)

    def _training_skill_code(self, batch: dict) -> Tensor:
        # Resolve the coherent post-jitter GT only as an audit label and for the
        # legacy route.  Predictor mode never feeds this label to the VSA.
        jittered_gt = self._skill_code(batch)
        self._last_predicted_skill_accuracy = None
        self._last_predicted_diff_from_current = None
        self._last_unique_predicted_skills = None
        if getattr(self.config, "training_skill_source", "gt") == "gt":
            return jittered_gt

        predicted = self._predicted_training_skill_code(batch).clamp(
            0, self.config.skill_vocab_size - 1
        )
        jittered_gt = jittered_gt.to(predicted.device)
        self._last_predicted_skill_accuracy = (
            predicted == jittered_gt
        ).float().mean()
        self._last_unique_predicted_skills = torch.unique(predicted).numel()
        if "skill_code_true" in batch:
            current_gt = batch["skill_code_true"].to(predicted.device).view(-1).long()
            self._last_predicted_diff_from_current = (
                predicted != current_gt
            ).float().mean()
        return predicted

    @torch.no_grad()
    def predict_skill_code(self, batch: dict) -> Tensor:
        """Predict a skill from the current observation at a runtime boundary."""
        predictor = self.model.skill_predictor
        if predictor is None:
            raise RuntimeError(
                "This checkpoint has no loaded Stage-1 skill predictor."
            )
        device = next(self.parameters()).device
        return predictor.predict(
            self._collect_images(batch, for_predictor=True),
            batch[OBS_LANGUAGE_TOKENS].to(device),
            batch[OBS_LANGUAGE_ATTENTION_MASK].to(device),
            self._predictor_start_proprio(batch),
            **self._predictor_history_kwargs(batch),
        ).long()

    @torch.no_grad()
    def predict_skill_code_and_focus_uv(
        self, batch: dict
    ) -> tuple[Tensor, Tensor]:
        """Predict one skill and its endpoint focus from one shared VLM pass.

        The focus branch was trained with the GT skill as its condition.  At
        inference it instead consumes the hard skill selected by the skill
        head, matching the intended high-level controller contract.
        """
        predictor = self.model.skill_predictor
        if predictor is None:
            raise RuntimeError(
                "This checkpoint has no loaded Stage-1 skill predictor."
            )
        if not bool(
            getattr(predictor.config, "skill_predictor_focus_uv_enabled", False)
        ):
            raise RuntimeError(
                "The loaded Stage-1 skill predictor has no focus-UV head."
            )
        device = next(self.parameters()).device
        skill_code, focus_uv = predictor.predict_focus_uv(
            self._collect_images(batch, for_predictor=True),
            batch[OBS_LANGUAGE_TOKENS].to(device),
            batch[OBS_LANGUAGE_ATTENTION_MASK].to(device),
            **self._predictor_history_kwargs(batch),
        )
        return skill_code.view(-1).long(), focus_uv.reshape(-1, 2)

    @torch.no_grad()
    def predict_skill_code_and_end_state(
        self, batch: dict, skill_code: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Predict skill and episode-grounded endpoint XYZ/full state together.

        ``skill_code`` overrides the predictor's own choice. The spatial head is conditioned on the
        skill, so feeding it a GT code isolates the predicted GOAL from the predicted skill.
        """
        predictor = self.model.skill_predictor
        if predictor is None or predictor.config.skill_predictor_end_state_mode == "off":
            raise RuntimeError("The loaded Stage-1 skill predictor has no end-state head.")
        device = next(self.parameters()).device
        skill_code, end_state = predictor.predict_end_state(
            self._collect_images(batch, for_predictor=True),
            batch[OBS_LANGUAGE_TOKENS].to(device),
            batch[OBS_LANGUAGE_ATTENTION_MASK].to(device),
            skill_code=None if skill_code is None else skill_code.to(device),
            start_state=self._predictor_start_proprio(batch),
            **self._predictor_history_kwargs(batch),
        )
        if getattr(predictor, "relative_xyz", False):
            end_state = predictor.absolute_end_state(end_state, self._predictor_raw_start_xyz(batch))
        return skill_code.view(-1).long(), end_state

    @staticmethod
    def _predictor_raw_start_xyz(batch: dict) -> Tensor:
        from lerobot.configs.skill_predictor_modes import PREDICTOR_START_XYZ
        for key in (PREDICTOR_START_XYZ, SKILL_START_STATE, "skill_decoder_state"):
            if key in batch:
                return batch[key][..., :3]
        raise ValueError("Relative Predictor output requires raw skill-start XYZ, not normalized observation.state.")

    @torch.no_grad()
    def predict_skill_and_end_state_diagnostics(
        self, batch: dict, gt_skill_code: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predict skill plus XYZ/state under predicted- and GT-skill conditions.

        All outputs share one frozen-VLM forward. This keeps closed-loop
        diagnostics cheap and makes the two spatial errors differ only in the
        discrete skill supplied to the independent end-state branch.
        """
        predictor = self.model.skill_predictor
        if predictor is None or predictor.config.skill_predictor_end_state_mode == "off":
            raise RuntimeError(
                "Predictor diagnostics require a loaded predictor with an end-state head."
            )
        device = next(self.parameters()).device
        memory, key_ignore = predictor.reader_memory(
            self._collect_images(batch, for_predictor=True),
            batch[OBS_LANGUAGE_TOKENS].to(device),
            batch[OBS_LANGUAGE_ATTENTION_MASK].to(device),
        )
        start_state = self._predictor_start_proprio(batch)
        skill_hidden = self._predictor_skill_hidden(batch, memory, key_ignore, start_state)
        predicted_skill = predictor.head.decode(skill_hidden).reshape(-1).long()
        gt_skill = gt_skill_code.to(device=device).reshape(-1).long()
        if gt_skill.shape != predicted_skill.shape:
            raise ValueError(
                "GT skill batch shape does not match predictor output: "
                f"gt={tuple(gt_skill.shape)}, predicted={tuple(predicted_skill.shape)}."
            )
        predicted_conditioned = predictor.predict_end_state_from_memory(
            memory, key_ignore, predicted_skill, start_state
        )
        gt_conditioned = predictor.predict_end_state_from_memory(
            memory, key_ignore, gt_skill, start_state
        )
        if getattr(predictor, "relative_xyz", False):
            origin = self._predictor_raw_start_xyz(batch)
            predicted_conditioned = predictor.absolute_end_state(predicted_conditioned, origin)
            gt_conditioned = predictor.absolute_end_state(gt_conditioned, origin)
        return predicted_skill, gt_conditioned, predicted_conditioned

    def _valid_action_steps(self, actions: Tensor, batch: dict) -> Tensor:
        """Return action offsets supervised by the selected loss-mask contract."""
        valid = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
        if "action_is_pad" in batch:
            action_is_pad = batch["action_is_pad"].to(actions.device).bool()
            if action_is_pad.ndim != 2 or action_is_pad.shape[0] != actions.shape[0]:
                raise ValueError(
                    "action_is_pad must have shape [B,T], got "
                    f"{tuple(action_is_pad.shape)} for actions {tuple(actions.shape)}."
                )
            if action_is_pad.shape[1] < actions.shape[1]:
                raise ValueError(
                    "action_is_pad is shorter than the requested action horizon: "
                    f"{action_is_pad.shape[1]} < {actions.shape[1]}."
                )
            valid &= ~action_is_pad[:, : actions.shape[1]]
        if getattr(self.config, "mask_actions_after_skill_end", False):
            boundary_key = (
                "skill_effective_de"
                if "skill_effective_de" in batch
                else "skill_de"
            )
            if boundary_key not in batch:
                raise KeyError(
                    "mask_actions_after_skill_end=true requires batch['skill_effective_de'] "
                    "or batch['skill_de']."
                )
            if (
                (
                    getattr(self.config, "transition_jitter_pmax", 0) > 0
                    or getattr(self.config, "transition_jitter_pmax_percent", 0.0) > 0.0
                )
                and boundary_key != "skill_effective_de"
            ):
                raise KeyError(
                    "Transition jitter with skill-end loss masking requires "
                    "batch['skill_effective_de'] from SkillVLADataset."
                )
            distance_to_end = batch[boundary_key].to(actions.device).long().reshape(-1)
            if distance_to_end.shape[0] != actions.shape[0]:
                raise ValueError(
                    "skill_de batch size does not match actions: "
                    f"{distance_to_end.shape[0]} != {actions.shape[0]}."
                )
            if bool((distance_to_end < 0).any()):
                raise ValueError("skill_de must be non-negative.")
            offsets = torch.arange(actions.shape[1], device=actions.device).unsqueeze(0)
            valid &= offsets <= distance_to_end.unsqueeze(1)
        return valid

    @staticmethod
    def _cumulative_xyz_loss(
        predicted_actions: Tensor,
        target_actions: Tensor,
        valid: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Prefix cumulative XYZ error with one horizon-scale normalization.

        Prefixes retain equal weight in the raw trajectory objective. The raw
        per-sample mean is divided once by ``(valid_steps + 1) / 2`` so its
        expected scale matches stepwise MSE for independent delta errors,
        without applying distinct 1/t weights to individual prefixes.
        """
        if predicted_actions.shape[-1] < 3 or target_actions.shape[-1] < 3:
            raise ValueError("cumulative XYZ loss requires at least three action dimensions.")
        sample_valid = valid.any(dim=1)
        if not bool(sample_valid.any()):
            raise ValueError("cumulative XYZ loss received a batch with no valid action steps.")
        valid_float = valid.float()
        delta_error = (
            predicted_actions[..., :3].float() - target_actions[..., :3].float()
        ) * valid_float.unsqueeze(-1)
        prefix_error = delta_error.cumsum(dim=1)
        prefix_mse = prefix_error.square().mean(dim=-1)
        valid_count = valid.sum(dim=1).clamp(min=1).to(prefix_mse.dtype)
        raw_per_sample = (prefix_mse * valid_float).sum(dim=1) / valid_count
        horizon_normalizer = (valid_count + 1.0) / 2.0
        normalized_per_sample = raw_per_sample / horizon_normalizer
        selected = sample_valid.to(prefix_mse.dtype)
        raw_loss = (raw_per_sample * selected).sum() / selected.sum().clamp(min=1.0)
        normalized_loss = (
            (normalized_per_sample * selected).sum()
            / selected.sum().clamp(min=1.0)
        )
        return normalized_loss, raw_loss, normalized_per_sample, raw_per_sample

    @staticmethod
    def _masked_action_mse(
        squared_error: Tensor,
        valid: Tensor,
        *,
        sample_mask: Tensor | None = None,
        step_slice: slice | None = None,
        dim_slice: slice | None = None,
    ) -> Tensor:
        """Average selected action errors without letting padding change the scale."""
        values = squared_error
        selected_valid = valid
        if step_slice is not None:
            values = values[:, step_slice]
            selected_valid = selected_valid[:, step_slice]
        if dim_slice is not None:
            values = values[..., dim_slice]
        if sample_mask is not None:
            selected_valid = selected_valid & sample_mask[:, None]
        denominator = selected_valid.sum() * values.shape[-1]
        numerator = (
            values * selected_valid.to(values.dtype).unsqueeze(-1)
        ).sum()
        denominator = denominator.to(values.dtype)
        return torch.where(
            denominator > 0,
            numerator / denominator.clamp_min(1),
            torch.full_like(numerator, float("nan")),
        )

    @classmethod
    def _action_diagnostic_losses(
        cls,
        squared_error: Tensor,
        valid: Tensor,
        flow_time: Tensor | None,
    ) -> dict[str, float]:
        """Architecture-neutral diagnostics for Stage-1 ablation comparisons."""
        tensor_metrics: dict[str, Tensor] = {}
        if flow_time is not None:
            time = flow_time.detach().float().reshape(-1)
            if time.shape[0] != squared_error.shape[0]:
                raise ValueError(
                    "Flow timestep batch size does not match action residual batch size."
                )
            bins = (
                ("t_0_025", 0.0, 0.25),
                ("t_025_050", 0.25, 0.5),
                ("t_050_075", 0.5, 0.75),
                ("t_075_100", 0.75, float("inf")),
            )
            for name, lower, upper in bins:
                value = cls._masked_action_mse(
                    squared_error,
                    valid,
                    sample_mask=(time >= lower) & (time < upper),
                )
                tensor_metrics[f"flow_timestep/{name}_loss"] = value

        if squared_error.shape[-1] == 7:
            for name, dims in (
                ("translation", slice(0, 3)),
                ("rotation", slice(3, 6)),
                ("gripper", slice(6, 7)),
            ):
                value = cls._masked_action_mse(
                    squared_error, valid, dim_slice=dims
                )
                tensor_metrics[f"action_component/{name}_loss"] = value

        horizon = squared_error.shape[1]
        boundaries = (0, round(horizon / 3), round(2 * horizon / 3), horizon)
        for name, start, end in zip(
            ("early", "middle", "late"), boundaries[:-1], boundaries[1:], strict=True
        ):
            if start == end:
                continue
            value = cls._masked_action_mse(
                squared_error, valid, step_slice=slice(start, end)
            )
            tensor_metrics[f"action_horizon/{name}_loss"] = value
        if not tensor_metrics:
            return {}
        # A single transfer keeps these diagnostics from introducing one GPU
        # synchronization per metric on every optimizer step.
        values = torch.stack(tuple(tensor_metrics.values())).detach().float().cpu().tolist()
        return dict(zip(tensor_metrics, values, strict=True))

    def _skill_flow_training_target(
        self, batch: dict
    ) -> tuple[Tensor, Tensor]:
        """Return the configured auxiliary trajectory and its padding mask."""
        if self.config.skill_flow_target in {"canonical", "residual_window"}:
            if SKILL_CANONICAL_ACTIONS not in batch:
                raise KeyError(
                    "*_skill requires batch['skill_canonical_actions']; "
                    "construct training data with SkillVLADataset."
                )
            if SKILL_CANONICAL_ACTION_IS_PAD not in batch:
                raise KeyError(
                    "*_skill requires batch['skill_canonical_action_is_pad']."
                )
            actions = pad_vector(
                batch[SKILL_CANONICAL_ACTIONS], self.config.max_action_dim
            )
            is_pad = batch[SKILL_CANONICAL_ACTION_IS_PAD].to(
                actions.device
            ).bool()
            return actions, is_pad
        if self.config.skill_flow_target == "extended_chunk":
            horizon = int(self.config.skill_flow_max_length)
            if batch[ACTION].shape[1] < horizon:
                raise ValueError(
                    "Extended skill-flow target is shorter than its configured "
                    f"horizon: {batch[ACTION].shape[1]} < {horizon}."
                )
            actions = pad_vector(
                batch[ACTION][:, :horizon], self.config.max_action_dim
            )
            return actions, ~self._valid_action_steps(actions, batch)
        raise RuntimeError(
            f"Unsupported skill_flow_target={self.config.skill_flow_target!r}."
        )

    def _skill_flow_noise(self, actions: Tensor, main_noise: Tensor) -> Tensor:
        """Build auxiliary noise while preserving the existing sharing contract."""
        if self.config.skill_flow_target == "canonical":
            return self.model.sample_noise(actions.shape, actions.device).to(actions.dtype)
        if (
            main_noise.shape[0] != actions.shape[0]
            or main_noise.shape[2] != actions.shape[2]
            or main_noise.shape[1] > actions.shape[1]
        ):
            raise ValueError(
                "Main and extended skill-flow noise shapes are incompatible: "
                f"main={tuple(main_noise.shape)}, extended={tuple(actions.shape)}."
            )
        tail_length = actions.shape[1] - main_noise.shape[1]
        tail_noise = self.model.sample_noise(
            (actions.shape[0], tail_length, actions.shape[2]), actions.device
        )
        return torch.cat(
            (main_noise.to(actions.dtype), tail_noise.to(actions.dtype)), dim=1
        )

    @staticmethod
    def _repeat_top_k(tensor: Tensor | None, top_k: int) -> Tensor | None:
        """Repeat B entries as [b0*k, b1*k, ...] without changing order."""
        if tensor is None or top_k == 1:
            return tensor
        return tensor[:, None].expand(-1, top_k, *tensor.shape[1:]).reshape(
            tensor.shape[0] * top_k, *tensor.shape[1:]
        )

    @staticmethod
    def _masked_flow_per_sample(
        residual: Tensor, valid: Tensor, real_dim: int
    ) -> Tensor:
        squared = residual[..., :real_dim].square()
        valid_float = valid.to(squared.dtype).unsqueeze(-1)
        valid_count = valid.sum(dim=1).to(squared.dtype)
        if bool((valid_count == 0).any()):
            raise ValueError("Flow batch contains an empty trajectory.")
        return (squared * valid_float).sum(dim=(1, 2)) / (valid_count * real_dim)

    def _finish_mode_latent_assignment(
        self,
        candidates: Tensor,
        scores: Tensor,
        *,
        ranking_route: str,
    ) -> tuple[Tensor, dict[str, float]]:
        """Select the best candidates and expose route-agnostic diagnostics."""
        top_k = int(self.config.skill_flow_latent_top_k)
        selected_indices = scores.topk(top_k, dim=1, largest=False).indices
        selected = candidates.gather(
            1,
            selected_indices[..., None].expand(
                -1, -1, int(self.config.skill_flow_latent_dim)
            ),
        )
        if candidates.shape[1] > 1:
            two_best = scores.topk(2, dim=1, largest=False).values
            margin = two_best[:, 1] - two_best[:, 0]
        else:
            margin = torch.zeros_like(scores[:, 0])
        flat_selected = selected.reshape(-1, selected.shape[-1]).float()
        stats = {
            "mode_latent/candidate_loss_mean": float(scores.mean().item()),
            "mode_latent/selected_loss_mean": float(
                scores.gather(1, selected_indices).mean().item()
            ),
            "mode_latent/best_margin_mean": float(margin.mean().item()),
            "mode_latent/selected_x_mean": float(flat_selected[:, 0].mean().item()),
            "mode_latent/selected_x_std": float(
                flat_selected[:, 0].std(unbiased=False).item()
            ),
            "mode_latent/selected_y_mean": float(flat_selected[:, 1].mean().item()),
            "mode_latent/selected_y_std": float(
                flat_selected[:, 1].std(unbiased=False).item()
            ),
            "mode_latent/selected_radius_mean": float(
                flat_selected.square().sum(dim=1).sqrt().mean().item()
            ),
            "mode_latent/candidates": float(candidates.shape[1]),
            "mode_latent/top_k": float(top_k),
            "mode_latent/assignment_timesteps": float(
                self.config.skill_flow_latent_assignment_timesteps
            ),
            "mode_latent/ranking_main": float(ranking_route == "main"),
        }
        return selected, stats

    @torch.no_grad()
    def _select_skill_flow_mode_latents(
        self,
        actions: Tensor,
        skill_code: Tensor,
        action_is_pad: Tensor,
        noise: Tensor,
        main_time: Tensor,
        state: Tensor | None,
        end_pose: Tensor | None,
        real_dim: int,
    ) -> tuple[Tensor, dict[str, float]]:
        """Select per-sample z candidates using M-timestep skill-only FM loss."""
        candidates_n = int(self.config.skill_flow_latent_candidates)
        timesteps_n = int(self.config.skill_flow_latent_assignment_timesteps)
        batch_size = actions.shape[0]
        candidates = self.model.sample_mode_latent(
            (batch_size, candidates_n), actions.device
        )
        assignment_times = [main_time]
        assignment_times.extend(
            self.model.sample_time(batch_size, actions.device)
            for _ in range(timesteps_n - 1)
        )
        valid = ~action_is_pad
        scores = torch.zeros(
            batch_size, candidates_n, dtype=torch.float32, device=actions.device
        )
        kwargs = {"noise": noise}
        if getattr(self.config, "skill_flow_state_conditioned", False):
            kwargs["state"] = state
        if end_pose is not None:
            kwargs["end_pose"] = end_pose
        # Looping over candidates keeps peak memory at the ordinary batch size;
        # these assignment passes intentionally build no backward graph.
        for time in assignment_times:
            for candidate_index in range(candidates_n):
                residual = self.model.skill_only_flow_residual(
                    actions,
                    skill_code,
                    action_is_pad,
                    time=time,
                    mode_latent=candidates[:, candidate_index],
                    **kwargs,
                )
                scores[:, candidate_index] += self._masked_flow_per_sample(
                    residual, valid, real_dim
                ).float()
        scores /= float(timesteps_n)
        return self._finish_mode_latent_assignment(
            candidates, scores, ranking_route="skill_only"
        )

    @torch.no_grad()
    def _select_main_flow_mode_latents(
        self,
        actions: Tensor,
        images: list[Tensor],
        state: Tensor | None,
        skill_code: Tensor,
        valid: Tensor,
        noise: Tensor,
        main_time: Tensor,
        real_dim: int,
        focus_uv: Tensor | None = None,
        end_pose: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Select z by the deployed vision/state/skill action-chunk FM loss."""
        candidates_n = int(self.config.skill_flow_latent_candidates)
        timesteps_n = int(self.config.skill_flow_latent_assignment_timesteps)
        batch_size = actions.shape[0]
        candidates = self.model.sample_mode_latent(
            (batch_size, candidates_n), actions.device
        )
        assignment_times = [main_time]
        assignment_times.extend(
            self.model.sample_time(batch_size, actions.device)
            for _ in range(timesteps_n - 1)
        )
        scores = torch.zeros(
            batch_size, candidates_n, dtype=torch.float32, device=actions.device
        )

        # Candidate assignment is graph-free. Encode the images once and reuse
        # that memory for all N x M post-vision passes; otherwise main-route
        # ranking would redundantly run DINO for every candidate.
        previous_debug = bool(getattr(self.model, "_vsa_debug_active", False))
        previous_checkpointing = bool(
            getattr(self.model, "_gradient_checkpointing", False)
        )
        self.model._vsa_debug_active = False
        self.model._gradient_checkpointing = False
        try:
            condition_tokens = self.model._condition_tokens(
                images, batch_size=batch_size, skill_code=skill_code
            )
            source = noise.to(actions.dtype)
            target_velocity = source - actions
            for time in assignment_times:
                x_t = (
                    time[:, None, None] * source
                    + (1.0 - time[:, None, None]) * actions
                )
                for candidate_index in range(candidates_n):
                    predicted_velocity = self.model._predict_velocity_from_condition(
                        condition_tokens,
                        x_t,
                        state,
                        skill_code,
                        time,
                        candidates[:, candidate_index],
                        focus_uv,
                        end_pose,
                    )
                    residual = target_velocity - predicted_velocity
                    scores[:, candidate_index] += self._masked_flow_per_sample(
                        residual, valid, real_dim
                    ).float()
        finally:
            self.model._vsa_debug_active = previous_debug
            self.model._gradient_checkpointing = previous_checkpointing

        scores /= float(timesteps_n)
        return self._finish_mode_latent_assignment(
            candidates, scores, ranking_route="main"
        )

    def _joint_batch_with_end_xyz(self, batch: dict, end_xyz: Tensor) -> dict:
        if SKILL_END_STATE not in batch:
            raise KeyError("NewTask Joint requires batch['skill_end_state'].")
        state = batch[SKILL_END_STATE]
        if state.ndim != 2 or state.shape[0] != end_xyz.shape[0] or state.shape[1] < 3:
            raise ValueError(
                "NewTask Joint skill_end_state/end XYZ batch shapes are incompatible: "
                f"{tuple(state.shape)} vs {tuple(end_xyz.shape)}."
            )
        output = dict(batch)
        state = state.clone()
        state[:, :3] = end_xyz.to(device=state.device, dtype=state.dtype)
        output[SKILL_END_STATE] = state
        return output

    def _joint_route_end_pose(self, batch: dict, end_xyz: Tensor) -> Tensor | None:
        """Pack predicted XYZ exactly as the active VSA skill-only route expects."""
        joint_batch = self._joint_batch_with_end_xyz(batch, end_xyz)
        label = self.config.architecture_label
        if label.startswith(SKILL_START_CONDITIONED_ARCH_PREFIXES) or label in LIT_START_END_GOAL_ARCH_LABELS:
            return self._skill_delta_goal(joint_batch, require_valid=True)
        if label in LIT_END_ONLY_GOAL_ARCH_LABELS or label.startswith(
            EXPERT_END_POSE_XYZ_COND_UV_ARCH_PREFIXES
        ):
            return self._xyz_cond_end_pose(joint_batch, require_valid=True)
        if label.startswith(
            ("arch9_1", "arch9_2", "arch10_1", "arch10_2", "arch11_1", "arch11_2", "arch12_1", "arch12_2", "wristonly_1", "wristonly_2", "both_1", "both_2")
        ):
            return joint_batch[SKILL_END_STATE][:, :3].float()
        return None

    def _joint_local_skill_candidates(
        self, center_code: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """GT code plus every valid one-axis FSQ neighbor."""
        center = center_code.reshape(-1).long()
        levels = self.model._fsq_levels.to(center.device)  # noqa: SLF001
        strides = self.model._fsq_strides.to(center.device)  # noqa: SLF001
        level_ids = (center[:, None] // strides[None]) % levels[None]
        candidates = center[:, None].expand(-1, 1 + 2 * levels.numel()).clone()
        valid = torch.zeros_like(candidates, dtype=torch.bool)
        valid[:, 0] = True
        slot = 1
        for dimension in range(levels.numel()):
            for delta in (-1, 1):
                allowed = (
                    level_ids[:, dimension] > 0
                    if delta < 0
                    else level_ids[:, dimension] < levels[dimension] - 1
                )
                candidates[:, slot] = torch.where(
                    allowed,
                    center + delta * strides[dimension],
                    center,
                )
                valid[:, slot] = allowed
                slot += 1
        coordinates = self.model._code_to_zq(candidates.reshape(-1)).reshape(  # noqa: SLF001
            candidates.shape[0], candidates.shape[1], -1
        )
        return candidates, coordinates, valid

    @staticmethod
    def _joint_masked_route_error(
        residual: Tensor, action_is_pad: Tensor, real_dim: int
    ) -> Tensor:
        valid = ~action_is_pad
        selected = residual[..., :real_dim].float().square()
        numerator = (selected * valid[..., None].to(selected.dtype)).sum(dim=(1, 2))
        denominator = valid.sum(dim=1).clamp_min(1).to(selected.dtype) * real_dim
        return numerator / denominator

    def _joint_predictor_outputs(
        self, batch: dict
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        predictor = self.model.skill_predictor
        if predictor is None:
            raise RuntimeError("NewTask Joint has no Predictor module.")
        device = next(self.parameters()).device
        start_state = self._predictor_start_proprio(batch)
        if start_state is None:
            raise RuntimeError("NewTask Joint requires normalized start proprioception.")
        start_state = start_state.to(device)
        memory, key_ignore = predictor.reader_memory(
            self._predictor_start_images(batch),
            batch[OBS_LANGUAGE_TOKENS].to(device),
            batch[OBS_LANGUAGE_ATTENTION_MASK].to(device),
        )
        skill_hidden = self._predictor_skill_hidden(batch, memory, key_ignore, start_state)
        coordinates = predictor.head.predict_continuous(skill_hidden)
        code, hard_coordinates, ste_coordinates = predictor.head.quantize_coordinates(
            coordinates
        )
        xyz_skill = (
            ste_coordinates
            if self.config.newtask_joint_xyz_to_skill
            else ste_coordinates.detach()
        )
        end_xyz = predictor.predict_end_state_from_memory(
            memory, key_ignore, xyz_skill, start_state
        ).float()
        return coordinates, code, hard_coordinates, ste_coordinates, end_xyz

    def _joint_route_losses(
        self,
        batch: dict,
        *,
        gt_skill: Tensor,
        predicted_coordinates: Tensor,
        ste_coordinates: Tensor,
        predicted_xyz: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        actions, action_is_pad = self._skill_flow_training_target(batch)
        real_dim = self.config.output_features[ACTION].shape[0]
        noise = self.model.sample_noise(actions.shape, actions.device).to(actions.dtype)
        times = [
            self.model.sample_time(actions.shape[0], actions.device)
            for _ in range(int(self.config.newtask_joint_route_timesteps))
        ]
        candidates, candidate_coordinates, candidate_valid = (
            self._joint_local_skill_candidates(gt_skill)
        )
        fixed_end_pose = self._joint_route_end_pose(
            batch, predicted_xyz.detach()
        )
        route_kwargs = {}
        if self.config.skill_flow_state_conditioned:
            route_kwargs["state"] = pad_vector(batch[OBS_STATE], self.config.max_state_dim)
        scores = []
        with torch.no_grad():
            for slot in range(candidates.shape[1]):
                score = torch.zeros(actions.shape[0], device=actions.device)
                for time in times:
                    residual = self.model.skill_only_flow_residual(
                        actions,
                        candidates[:, slot],
                        action_is_pad,
                        time=time,
                        noise=noise,
                        end_pose=fixed_end_pose,
                        **route_kwargs,
                    )
                    score += self._joint_masked_route_error(
                        residual, action_is_pad, real_dim
                    )
                scores.append(score / len(times))
        score_tensor = torch.stack(scores, dim=1).masked_fill(
            ~candidate_valid, torch.inf
        )
        best_slot = score_tensor.argmin(dim=1)
        target_coordinates = candidate_coordinates.gather(
            1,
            best_slot[:, None, None].expand(-1, 1, candidate_coordinates.shape[-1]),
        ).squeeze(1)
        hard_per_sample = (
            predicted_coordinates.float() - target_coordinates.detach().float()
        ).square().mean(dim=1)

        ste_per_sample = torch.zeros_like(hard_per_sample)
        if self.config.newtask_joint_route_ste_weight > 0.0:
            end_pose = self._joint_route_end_pose(batch, predicted_xyz)
            for time in times:
                residual = self.model.skill_only_flow_residual(
                    actions,
                    ste_coordinates,
                    action_is_pad,
                    time=time,
                    noise=noise,
                    end_pose=end_pose,
                    **route_kwargs,
                )
                ste_per_sample = ste_per_sample + self._joint_masked_route_error(
                    residual, action_is_pad, real_dim
                )
            ste_per_sample = ste_per_sample / len(times)

        selected_code = candidates.gather(1, best_slot[:, None]).squeeze(1)
        top_two = torch.topk(score_tensor, k=2, largest=False, dim=1).values
        return hard_per_sample, ste_per_sample, {
            "skill_predictor/route_target_vs_gt_accuracy": float(
                selected_code.eq(gt_skill).float().mean().detach()
            ),
            "skill_predictor/route_best_margin": float(
                (top_two[:, 1] - top_two[:, 0]).mean().detach()
            ),
            "skill_predictor/route_candidates_mean": float(
                candidate_valid.sum(dim=1).float().mean()
            ),
        }

    @torch.no_grad()
    def _joint_terminator_predictor_outputs(
        self, batch: dict
    ) -> tuple[Tensor, Tensor]:
        """Predict the Terminator inputs from its own unjittered/current-skill view.

        This is intentionally a second, detached Predictor pass.  Reusing the
        main Joint pass would couple the Terminator to the VSA transition-jitter
        draw, while allowing autograd here would let its loss update Predictor.
        """
        predictor = self.model.skill_predictor
        if predictor is None:
            raise RuntimeError("Joint Terminator requires the Predictor module.")
        required = (
            TERMINATOR_PREDICTOR_START_IMAGE,
            TERMINATOR_PREDICTOR_START_WRIST_IMAGE,
            TERMINATOR_PREDICTOR_LANGUAGE_TOKENS,
            TERMINATOR_PREDICTOR_LANGUAGE_ATTENTION_MASK,
            TERMINATOR_START_STATE_NORMALIZED,
        )
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(
                f"Joint Terminator Predictor batch is missing {missing}."
            )
        device = next(self.parameters()).device
        images = []
        for key in (
            TERMINATOR_PREDICTOR_START_IMAGE,
            TERMINATOR_PREDICTOR_START_WRIST_IMAGE,
        ):
            image = batch[key].to(device=device).float()
            if image.ndim == 4 and image.shape[1] != 3 and image.shape[-1] == 3:
                image = image.permute(0, 3, 1, 2)
            images.append(image)
        start_state = batch[TERMINATOR_START_STATE_NORMALIZED].to(device)
        history_kwargs = self._predictor_history_kwargs({
            "skill_previous_code": batch.get("terminator_previous_skill_code"),
        })

        return self._joint_terminator_anchor_outputs(
            images,
            batch[TERMINATOR_PREDICTOR_LANGUAGE_TOKENS].to(device),
            batch[TERMINATOR_PREDICTOR_LANGUAGE_ATTENTION_MASK].to(device),
            start_state,
            **history_kwargs,
        )

    @torch.no_grad()
    def _joint_terminator_anchor_outputs(
        self, images, tokens, attention_mask, start_state, *, previous_skill_code=None
    ):
        """One detached Predictor pass for current or past Terminator anchors."""
        predictor = self.model.skill_predictor

        was_training = predictor.training
        predictor.eval()
        try:
            memory, key_ignore = predictor.reader_memory(
                images,
                tokens,
                attention_mask,
            )
            skill_hidden = self._predictor_skill_hidden(
                {"skill_previous_code": previous_skill_code}, memory, key_ignore, start_state
            )
            coordinates = predictor.head.predict_continuous(skill_hidden)
            code, hard_coordinates, _ = predictor.head.quantize_coordinates(coordinates)
            end_xyz = predictor.predict_end_state_from_memory(
                memory, key_ignore, hard_coordinates, start_state
            ).float()
        finally:
            predictor.train(was_training)
        return code.detach(), end_xyz.detach()

    @torch.no_grad()
    def _joint_post_end_predictor_outputs(self, batch, rows, slots):
        from lerobot.policies.skillVLA.newterm_supervision import (
            POST_END_START_STATE_NORMALIZED, POST_END_PREDICTOR_START_IMAGE,
            POST_END_PREDICTOR_START_WRIST_IMAGE, POST_END_PREDICTOR_LANGUAGE_TOKENS,
            POST_END_PREDICTOR_LANGUAGE_ATTENTION_MASK,
        )
        device = next(self.parameters()).device
        states = batch[POST_END_START_STATE_NORMALIZED].to(device)
        b, k, _ = states.shape
        images = [self._joint_as_channels_first(batch[key].to(device)[rows, slots])
                  for key in (POST_END_PREDICTOR_START_IMAGE, POST_END_PREDICTOR_START_WRIST_IMAGE)]
        previous_codes = batch.get("terminator_post_end_previous_codes")
        history_kwargs = self._predictor_history_kwargs({
            "skill_previous_code": (
                previous_codes.to(device)[rows, slots] if previous_codes is not None else None
            ),
        })
        return self._joint_terminator_anchor_outputs(
            images,
            batch[POST_END_PREDICTOR_LANGUAGE_TOKENS].to(device).reshape(b, k, -1)[rows, slots],
            batch[POST_END_PREDICTOR_LANGUAGE_ATTENTION_MASK].to(device).reshape(b, k, -1)[rows, slots],
            states[rows, slots],
            **history_kwargs,
        )

    @staticmethod
    def _joint_as_channels_first(image: Tensor) -> Tensor:
        image = image.float()
        if image.ndim == 4 and image.shape[1] != 3 and image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2)
        return image

    def _joint_terminator_loss(
        self,
        batch: dict,
        *,
        predicted_code: Tensor,
        predicted_xyz: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        """Return a per-sample Terminator loss on a graph disjoint from Joint VSA."""
        terminator = getattr(self.model, "fsq_term_train", None)
        if terminator is None:
            raise RuntimeError("Joint Terminator is enabled but its module is unavailable.")
        required = ["skill_de"]
        context_mode = str(getattr(terminator, "context_mode", "proprio"))
        camera_mode = str(getattr(terminator, "camera_mode", "both"))
        if context_mode == "prev_action":
            required.extend((SKILL_PREVIOUS_ACTION, SKILL_PREVIOUS_ACTION_BOS))
        elif context_mode == "proprio":
            required.append("skill_decoder_state")
        if camera_mode in {"both", "top"}:
            required.append("observation.images.image")
        if camera_mode in {"both", "wrist"}:
            required.append("observation.images.wrist_image")
        if self.config.terminator_start_proprio:
            required.append(TERMINATOR_START_STATE)
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"Joint Terminator batch is missing {missing}.")

        device = next(terminator.parameters()).device
        dtype = next(terminator.parameters()).dtype
        if context_mode == "prev_action":
            action = batch[SKILL_PREVIOUS_ACTION].to(device=device, dtype=dtype)
            if action.ndim == 3 and action.shape[1] == 1:
                action = action[:, 0]
            state_dim = int(terminator.state_dim)
            if action.ndim != 2 or action.shape[-1] < state_dim:
                raise ValueError(
                    "Joint Terminator previous action must be [B,A] with "
                    f"A>={state_dim}, got {tuple(action.shape)}."
                )
            context = terminator.normalize_previous_action(action[..., :state_dim])
            bos = batch[SKILL_PREVIOUS_ACTION_BOS].to(
                device=device, dtype=torch.bool
            ).view(-1)
            context = context.clone()
            context[bos] = 0.0
        elif context_mode == "proprio":
            context = batch["skill_decoder_state"].to(device=device, dtype=dtype)[
                ..., : int(terminator.state_dim)
            ]
            if context.ndim == 3 and not bool(
                getattr(terminator, "proprio_history", False)
            ):
                context = context[:, -1]
        else:
            context = None

        start_state = None
        if self.config.terminator_start_proprio:
            start_state = batch[TERMINATOR_START_STATE].to(
                device=device, dtype=dtype
            )[..., : int(terminator.state_dim)]
            if start_state.ndim == 3:
                start_state = start_state[:, -1]

        top = batch.get("observation.images.image")
        wrist = batch.get("observation.images.wrist_image")
        top_input = (
            None
            if top is None
            else self._joint_as_channels_first(top).to(device=device, dtype=dtype)
        )
        wrist_input = (
            None
            if wrist is None
            else self._joint_as_channels_first(wrist).to(device=device, dtype=dtype)
        )
        z_q = self.model._code_to_zq(  # noqa: SLF001
            predicted_code.detach().to(self.model._fsq_strides.device)  # noqa: SLF001
        ).to(device=device, dtype=dtype)
        forward_kwargs = {}
        if bool(getattr(terminator, "goal_xyz", False)):
            goal = predicted_xyz.detach().to(device=device, dtype=dtype)
            noise_max = float(getattr(self.config, "terminator_goal_noise_max_m", 0.0))
            if self.training and noise_max > 0.0:
                goal = goal + (torch.rand_like(goal) * 2.0 - 1.0) * noise_max
            forward_kwargs["goal_xyz"] = goal
        if self.config.terminator_start_proprio:
            forward_kwargs["start_state"] = start_state
        post_end_steps = int(getattr(self.config, "terminator_post_end_steps", 0))
        if post_end_steps:
            image_tokens = terminator._prepare_image_tokens(top_input, wrist_input)
            _, termination_logits = terminator._forward_from_image_tokens(
                z_q, context, image_tokens, **forward_kwargs
            )
        else:
            _, termination_logits = terminator(
                z_q, context, top_input, wrist_input, **forward_kwargs
            )

        distance_to_end = batch["skill_de"].float().view(-1).to(device)
        sigma = float(self.config.terminator_end_target_sigma)
        target = (
            torch.exp(-(distance_to_end.square()) / (2.0 * sigma**2))
            if sigma > 0.0
            else (distance_to_end == 0).float()
        ).to(termination_logits.dtype)
        logits = termination_logits.reshape(target.shape[0], -1)
        if logits.shape[1] != 1:
            raise ValueError(
                "Termination-only Joint Terminator must emit one logit per sample, "
                f"got {tuple(termination_logits.shape)}."
            )
        logits = logits[:, 0]
        per_sample = F.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=torch.tensor(
                self.config.terminator_end_pos_weight,
                device=device,
                dtype=logits.dtype,
            ),
            reduction="none",
        )
        with torch.no_grad():
            predicted_end = logits.sigmoid() >= 0.5
            target_end = target >= 0.5
            metrics = {
                "terminator/loss": float(per_sample.mean()),
                "terminator/end_accuracy": float(
                    predicted_end.eq(target_end).float().mean()
                ),
                "terminator/positive_fraction": float(target_end.float().mean()),
                "terminator/predicted_positive_fraction": float(
                    predicted_end.float().mean()
                ),
            }
            if SKILL_CODE_TRUE in batch:
                true_code = batch[SKILL_CODE_TRUE].to(device).view(-1).long()
                metrics["terminator/input_skill_accuracy"] = float(
                    predicted_code.to(device).view(-1).eq(true_code).float().mean()
                )
        if post_end_steps:
            from lerobot.policies.skillVLA.newterm_supervision import (
                POST_END_VALID, POST_END_START_STATE, TERMINAL_FRAME,
            )
            valid = batch[POST_END_VALID].to(device=device, dtype=torch.bool)
            if valid.shape != (target.shape[0], post_end_steps):
                raise ValueError("Joint Newterm post-end mask must have shape [B,k].")
            current_per_sample = per_sample
            # Preserve the VSA/Predictor sampling distribution. For Terminator
            # only, weight the episode endpoint like k extra terminal samples;
            # their past-skill positives are NOT duplicated.
            endpoint = batch[TERMINAL_FRAME].to(device).view(-1).bool()
            per_sample = per_sample * (1 + post_end_steps * endpoint.to(per_sample.dtype))
            extra = torch.zeros_like(per_sample)
            rows, slots = valid.nonzero(as_tuple=True)
            if rows.numel():
                past_code, past_xyz = self._joint_post_end_predictor_outputs(batch, rows, slots)
                # Do not supervise conflicting same-code conditions.
                selected = past_code.view(-1).ne(predicted_code.detach().view(-1)[rows])
                rows, slots = rows[selected], slots[selected]
                past_code, past_xyz = past_code[selected], past_xyz[selected]
                if rows.numel():
                    past_kwargs = {}
                    if self.config.terminator_start_proprio:
                        past_kwargs["start_state"] = batch[POST_END_START_STATE].to(
                            device=device, dtype=dtype
                        )[rows, slots, : int(terminator.state_dim)]
                    if bool(getattr(terminator, "goal_xyz", False)):
                        goal = past_xyz.detach().to(device=device, dtype=dtype)
                        noise_max = float(self.config.terminator_goal_noise_max_m)
                        if self.training and noise_max > 0:
                            goal = goal + (torch.rand_like(goal) * 2 - 1) * noise_max
                        past_kwargs["goal_xyz"] = goal
                    past_z = self.model._code_to_zq(past_code.detach()).to(device=device, dtype=dtype)
                    _, past_logits = terminator._forward_from_image_tokens(
                        past_z, None if context is None else context[rows], image_tokens[rows], **past_kwargs,
                    )
                    past_logits = past_logits.reshape(-1)
                    losses = F.binary_cross_entropy_with_logits(
                        past_logits, torch.ones_like(past_logits), reduction="none",
                        pos_weight=past_logits.new_tensor(self.config.terminator_end_pos_weight),
                    )
                    extra = extra.index_add(0, rows, losses)
                    metrics["terminator/post_end_probability_mean"] = float(past_logits.detach().sigmoid().mean())
            per_sample = per_sample + extra
            metrics.update({
                "terminator/current_termination_loss": float(current_per_sample.detach().mean()),
                "terminator/post_end_loss": float(extra.detach().mean()),
                "terminator/post_end_conditions_per_frame": rows.numel() / target.shape[0],
                "terminator/terminal_frame_fraction": float(endpoint.float().mean()),
                "terminator/loss": float(per_sample.detach().mean()),
            })
        return per_sample, metrics

    def _joint_forward(self, batch: dict, reduction: str = "mean"):
        if reduction not in {"mean", "none"}:
            raise ValueError(f"Unsupported reduction={reduction!r}.")
        (
            coordinates,
            predicted_code,
            _hard_coordinates,
            ste_coordinates,
            predicted_xyz,
        ) = self._joint_predictor_outputs(batch)
        gt_skill = self._skill_code(batch).to(coordinates.device)
        skill_target = self.model.skill_predictor.head._code_to_norm_z(gt_skill).to(  # noqa: SLF001
            coordinates.dtype
        )
        skill_error = (coordinates - skill_target).square()
        margin = self.model.skill_predictor.head._deadzone_margin.to(  # noqa: SLF001
            coordinates.dtype
        )
        if self.model.skill_predictor.head.deadzone_frac > 0.0:
            skill_error = torch.where(
                (coordinates - skill_target).abs() < margin,
                torch.zeros_like(skill_error),
                skill_error,
            )
        skill_per_sample = skill_error.mean(dim=1)

        xyz_target = batch[SKILL_END_STATE][:, :3].to(
            device=predicted_xyz.device, dtype=predicted_xyz.dtype
        )
        xyz_valid = batch[SKILL_END_STATE_VALID].to(predicted_xyz.device).reshape(-1).bool()
        xyz_valid = xyz_valid & torch.isfinite(xyz_target).all(dim=1)
        safe_xyz = torch.where(xyz_valid[:, None], xyz_target, predicted_xyz.detach())
        xyz_per_sample = F.smooth_l1_loss(
            predicted_xyz, safe_xyz, reduction="none"
        ).mean(dim=1)
        xyz_scale = xyz_valid.numel() / xyz_valid.sum().clamp_min(1)
        xyz_per_sample = xyz_per_sample * xyz_valid.to(xyz_per_sample.dtype) * xyz_scale

        main_skill = (
            ste_coordinates
            if self.config.newtask_joint_action_to_predictor
            else predicted_code.detach()
        )
        main_xyz = (
            predicted_xyz
            if self.config.newtask_joint_action_to_predictor
            else predicted_xyz.detach()
        )
        action_per_sample, action_metrics = self._vsa_forward(
            batch,
            reduction="none",
            skill_code_override=main_skill,
            end_xyz_override=main_xyz,
            action_only=True,
        )
        hard_per_sample, ste_per_sample, route_metrics = self._joint_route_losses(
            batch,
            gt_skill=gt_skill,
            predicted_coordinates=coordinates,
            ste_coordinates=ste_coordinates,
            predicted_xyz=predicted_xyz,
        )
        total_per_sample = (
            action_per_sample
            + self.config.newtask_joint_gt_skill_weight * skill_per_sample
            + self.config.newtask_joint_gt_xyz_weight * xyz_per_sample
            + self.config.newtask_joint_route_hard_weight * hard_per_sample
            + self.config.newtask_joint_route_ste_weight * ste_per_sample
        )
        metrics = dict(action_metrics)
        metrics.update(route_metrics)
        if self.config.newtask_joint_terminator_enabled:
            terminator_code, terminator_xyz = (
                self._joint_terminator_predictor_outputs(batch)
            )
            terminator_per_sample, terminator_metrics = self._joint_terminator_loss(
                batch,
                predicted_code=terminator_code,
                predicted_xyz=terminator_xyz,
            )
            total_per_sample = total_per_sample + (
                self.config.newtask_joint_terminator_weight
                * terminator_per_sample.to(total_per_sample.dtype)
            )
            metrics.update(terminator_metrics)
        metrics.update(
            {
                "joint/total_loss": float(total_per_sample.mean().detach()),
                "skill_predictor/gt_skill_loss": float(
                    skill_per_sample.mean().detach()
                ),
                "skill_predictor/gt_xyz_loss": float(
                    xyz_per_sample.mean().detach()
                ),
                "skill_predictor/route_hard_loss": float(
                    hard_per_sample.mean().detach()
                ),
                "skill_predictor/route_ste_loss": float(
                    ste_per_sample.mean().detach()
                ),
                "skill_predictor/skill_accuracy": float(
                    predicted_code.eq(gt_skill).float().mean().detach()
                ),
                "skill_predictor/xyz_mae": float(
                    ((predicted_xyz.detach() - safe_xyz).abs().mean(dim=1)
                     * xyz_valid.to(predicted_xyz.dtype)).sum()
                    / xyz_valid.sum().clamp_min(1)
                ),
                "skill_predictor/action_to_predictor": float(
                    self.config.newtask_joint_action_to_predictor
                ),
                "skill_predictor/xyz_to_skill": float(
                    self.config.newtask_joint_xyz_to_skill
                ),
            }
        )
        if self.config.newtask_joint_action_to_predictor:
            # The same action objective remains in ``train/action_loss`` for
            # VSA comparability, and is duplicated here because it also trains
            # Predictor when this gradient route is enabled.
            metrics["skill_predictor/action_loss"] = float(
                action_metrics["action_loss"]
            )
        return (total_per_sample, metrics) if reduction == "none" else (
            total_per_sample.mean(), metrics
        )

    @reuse_training_targets()
    def forward(self, batch: dict, reduction: str = "mean"):
        if self.config.termination_only_training:
            return self._termination_only_forward(batch, reduction)
        if self.config.newtask_joint_enabled:
            return self._joint_forward(batch, reduction)
        return self._vsa_forward(batch, reduction)

    def _termination_only_forward(self, batch: dict, reduction: str = "mean"):
        """Use exactly the deployed Term prefix/objective; no Action Expert pass."""
        from .vsa_top_crop import prepare_top_crop
        from .vlm_termination import vlm_termination_loss

        if reduction not in {"mean", "none"}:
            raise ValueError(f"Unsupported loss reduction: {reduction}")
        batch, self._vsa_top_crop = prepare_top_crop(batch, self.config, training=self.training)
        state = pad_vector(batch[OBS_STATE], self.config.max_state_dim)
        with torch.no_grad():
            code = self._training_skill_code(batch)
            goal = self._skill_delta_goal(batch, require_valid=True)
            memory = self.model._condition_tokens(self._collect_images(batch)).detach()
        self._prepare_termination_start(batch)
        start_kwargs = ({"start_state": self.model._termination_start_state}
                        if self.config.vlm_termination_start_proprio else {})
        logits = self.model.vlm_termination_from_image_tokens(memory, state, code, goal, **start_kwargs)
        self.model._last_vlm_termination_logits = logits
        self.model._vlm_termination_image_tokens = memory
        loss, metrics = vlm_termination_loss(self.model, self.config, batch, state)
        loss = self.config.vlm_termination_loss_weight * loss
        metrics["vlm_termination/weight"] = self.config.vlm_termination_loss_weight
        return (loss if reduction == "none" else loss.mean()), metrics

    def _vsa_forward(
        self,
        batch: dict,
        reduction: str = "mean",
        *,
        skill_code_override: Tensor | None = None,
        end_xyz_override: Tensor | None = None,
        action_only: bool = False,
    ):
        from .vsa_top_crop import prepare_top_crop

        batch, self._vsa_top_crop = prepare_top_crop(batch, self.config, training=self.training)
        self._prepare_termination_start(batch)
        if end_xyz_override is not None:
            if SKILL_END_STATE not in batch:
                raise KeyError("Predicted XYZ conditioning requires skill_end_state metadata.")
            target = batch[SKILL_END_STATE]
            if end_xyz_override.shape != (target.shape[0], 3):
                raise ValueError(
                    "Predicted skill-end XYZ must have shape [B,3], got "
                    f"{tuple(end_xyz_override.shape)}."
                )
            batch = dict(batch)
            end_state = target.clone()
            end_state[:, :3] = end_xyz_override.to(
                device=end_state.device, dtype=end_state.dtype
            )
            batch[SKILL_END_STATE] = end_state
        visual_aux_enabled = not action_only and (
            not getattr(self.config, "newtask_ft_enabled", False)
            or bool(getattr(self.config, "newtask_ft_visual_aux_loss", True))
        )
        if batch[ACTION].shape[1] < self.config.chunk_size:
            raise ValueError(
                "Training action horizon is shorter than chunk_size: "
                f"{batch[ACTION].shape[1]} < {self.config.chunk_size}."
            )
        # *_skill_chunk asks the dataset for a longer auxiliary horizon. The
        # rollout/main flow contract remains exactly chunk_size steps.
        base_actions = pad_vector(
            batch[ACTION][:, : self.config.chunk_size],
            self.config.max_action_dim,
        )
        real_dim = self.config.output_features[ACTION].shape[0]
        base_state = pad_vector(batch[OBS_STATE], self.config.max_state_dim)
        base_skill_code = (
            self._training_skill_code(batch)
            if skill_code_override is None
            else skill_code_override
        )
        base_images = self._collect_images(batch)
        is_arch8 = self.config.architecture_label.startswith(("arch8_1", "arch8_2"))
        is_arch13 = self.config.architecture_label.startswith(XYZ_COND_UV_ARCH_PREFIXES)
        base_focus_uv = batch.get(SKILL_FOCUS_UV) if is_arch8 else None
        if is_arch8 and base_focus_uv is None:
            raise KeyError("Arch8 training requires batch['skill_focus_uv'].")
        is_arch9_1 = self.config.architecture_label.startswith(
            ("arch9_1", "arch9_2", "arch10_1", "arch10_2", "arch11_1", "arch11_2", "arch12_1", "arch12_2", "wristonly_1", "wristonly_2", "both_1", "both_2")
        )
        base_end_pose = None
        # Skill-start conditioned first: Arch19 is also in the Arch13 family.
        if (
            self.config.architecture_label.startswith(SKILL_START_CONDITIONED_ARCH_PREFIXES)
            or self.config.architecture_label in LIT_START_END_GOAL_ARCH_LABELS
        ):
            base_end_pose = self._skill_delta_goal(batch, require_valid=True)
            if base_end_pose.shape[0] != base_actions.shape[0]:
                raise ValueError("Arch16--Arch19 goal batch size does not match the actions.")
        elif self.config.architecture_label in LIT_END_ONLY_GOAL_ARCH_LABELS:
            base_end_pose = self._xyz_cond_end_pose(batch, require_valid=True)
            if base_end_pose.shape[0] != base_actions.shape[0]:
                raise ValueError("LIT_3 skill-end XYZ batch size does not match the actions.")
        elif is_arch13:
            base_end_pose = self._xyz_cond_end_pose(batch, require_valid=True)
            if base_end_pose.shape[0] != base_actions.shape[0]:
                raise ValueError("Arch13/Arch14 skill-end pose batch size does not match the actions.")
        elif is_arch9_1:
            if SKILL_END_STATE not in batch or SKILL_END_STATE_VALID not in batch:
                raise KeyError("Arch9--Arch12 require skill_end_state and skill_end_state_valid in the training batch.")
            pose_dim = 3 if self.config.skill_end_pose_mode == "xyz" else 6
            end_state = batch[SKILL_END_STATE]
            end_valid = batch[SKILL_END_STATE_VALID].reshape(-1).bool()
            if end_state.ndim != 2 or end_state.shape[0] != base_actions.shape[0] or end_state.shape[1] < pose_dim:
                raise ValueError(f"Arch9--Arch12 skill_end_state must have shape [batch, >={pose_dim}].")
            base_end_pose = end_state[:, :pose_dim].float()
            if not bool(end_valid.all()) or not bool(torch.isfinite(base_end_pose).all()):
                raise ValueError("Arch9--Arch12 require finite skill-end pose targets for every training sample.")
        self._prepare_preskill_memory(batch)
        self._prepare_start_vision(batch, base_skill_code, base_end_pose)
        start_xyz_result = None
        if visual_aux_enabled and getattr(self.config, "uses_start_xyz_auxiliary", False):
            start_xyz_result = self._start_xyz_auxiliary_loss(batch, base_skill_code, base_end_pose)
        start_patch_result = None
        if (visual_aux_enabled and bool(getattr(self.config, "uses_symmetric_start_vision", False))
                and not getattr(self.config, "uses_current_bspline_vision", False)):
            # Consume the start forward's patch features before the main
            # current-camera forward replaces them. No third encoding pass.
            start_patch_result = self._skill_start_patch_alignment_loss(batch)
        independent_flow_loss = self._prepare_independent_skill_plan(
            batch, base_skill_code, base_end_pose,
            supervise=not action_only and not self._newtask_ft_skips_skill_flow(),
        )
        base_valid = self._valid_action_steps(base_actions, batch)
        latent_best_of_n = bool(
            getattr(self.config, "skill_flow_latent_best_of_n_enabled", False)
        )
        mode_latent_stats: dict[str, float] = {}
        selected_mode_latent = None
        skill_flow_actions = None
        skill_flow_is_pad = None
        skill_flow_noise = None
        top_k = 1
        end_pose = base_end_pose
        if latent_best_of_n:
            if base_skill_code is None:
                raise RuntimeError("latent Best-of-N requires skill conditioning.")
            skill_flow_actions, skill_flow_is_pad = self._skill_flow_training_target(
                batch
            )
            main_time = self.model.sample_time(base_actions.shape[0], base_actions.device)
            main_noise = self.model.sample_noise(base_actions.shape, base_actions.device).to(
                base_actions.dtype
            )
            skill_flow_noise = self._skill_flow_noise(skill_flow_actions, main_noise)
            ranking_route = str(
                getattr(
                    self.config,
                    "skill_flow_latent_ranking_route",
                    "skill_only",
                )
            )
            if ranking_route == "main":
                selected_mode_latent, mode_latent_stats = (
                    self._select_main_flow_mode_latents(
                        base_actions,
                        base_images,
                        base_state,
                        base_skill_code,
                        base_valid,
                        main_noise,
                        main_time,
                        real_dim,
                        base_focus_uv,
                        base_end_pose,
                    )
                )
            else:
                selected_mode_latent, mode_latent_stats = (
                    self._select_skill_flow_mode_latents(
                        skill_flow_actions,
                        base_skill_code,
                        skill_flow_is_pad,
                        skill_flow_noise,
                        main_time,
                        base_state,
                        base_end_pose,
                        real_dim,
                    )
                )
            top_k = int(self.config.skill_flow_latent_top_k)
            mode_latent = selected_mode_latent.reshape(
                base_actions.shape[0] * top_k,
                int(self.config.skill_flow_latent_dim),
            )
            actions = self._repeat_top_k(base_actions, top_k)
            valid = self._repeat_top_k(base_valid, top_k)
            state = self._repeat_top_k(base_state, top_k)
            skill_code = self._repeat_top_k(base_skill_code, top_k)
            images = [self._repeat_top_k(image, top_k) for image in base_images]
            focus_uv = self._repeat_top_k(base_focus_uv, top_k) if is_arch8 else None
            end_pose = (
                self._repeat_top_k(base_end_pose, top_k)
                if base_end_pose is not None else None
            )
            residual = self.model(
                images,
                state,
                skill_code,
                actions,
                noise=self._repeat_top_k(main_noise, top_k),
                time=self._repeat_top_k(main_time, top_k),
                mode_latent=mode_latent,
                focus_uv=focus_uv,
                end_pose=end_pose,
            )[..., :real_dim]
        else:
            actions = base_actions
            valid = base_valid
            state = base_state
            skill_code = base_skill_code
            images = base_images
            residual_kwargs = {}
            if self.config.uses_dual_bottleneck:
                residual_kwargs["fullskill_target"] = independent_flow_loss
            if self.config.uses_motion_window:
                skill_flow_actions, skill_flow_is_pad = self._skill_flow_training_target(batch)
                residual_kwargs["window_actions"] = skill_flow_actions
            residual = self.model(
                images, state, skill_code, actions,
                focus_uv=base_focus_uv, end_pose=base_end_pose,
                **residual_kwargs,
            )[..., :real_dim]
            if self.config.uses_dual_bottleneck:
                independent_flow_loss = self.model.take_fullskill_flow_loss()
        vlm_term_per_sample, vlm_term_metrics = None, {}
        if self.config.vlm_termination_enabled:
            if not action_only and self.config.vlm_termination_loss_weight > 0:
                from .vlm_termination import vlm_termination_loss
                vlm_term_per_sample, vlm_term_metrics = vlm_termination_loss(
                    self.model, self.config, batch, base_state,
                )
            else:
                self.model.take_vlm_termination_outputs()
                vlm_term_metrics["vlm_termination/weight"] = self.config.vlm_termination_loss_weight
        chunk_end_state_loss = None
        chunk_end_state_per_sample = None
        chunk_end_state_mae = None
        chunk_end_state_valid_fraction = None
        if not action_only and self.config.trains_chunk_end_state_prediction:
            if SKILL_CHUNK_END_STATE not in batch or SKILL_CHUNK_END_STATE_VALID not in batch:
                raise KeyError(
                    f"{self.config.architecture_label} requires {SKILL_CHUNK_END_STATE} and "
                    f"{SKILL_CHUNK_END_STATE_VALID} in the training batch."
                )
            predicted = self.model.predict_training_chunk_end_state().float()
            target = batch[SKILL_CHUNK_END_STATE].to(
                device=predicted.device, dtype=torch.float32
            )
            target_valid = batch[SKILL_CHUNK_END_STATE_VALID].to(
                device=predicted.device, dtype=torch.bool
            ).reshape(-1)
            dim = int(self.config.chunk_end_state_dim)
            if target.shape != (base_actions.shape[0], dim):
                raise ValueError(
                    f"LIT chunk-end state must have shape [batch, {dim}], got "
                    f"{tuple(target.shape)}."
                )
            if target_valid.shape != (base_actions.shape[0],):
                raise ValueError(
                    "LIT chunk-end valid mask must have shape [batch], got "
                    f"{tuple(target_valid.shape)}."
                )
            q01 = target.new_tensor(self.config.chunk_end_state_q01)
            q99 = target.new_tensor(self.config.chunk_end_state_q99)
            target = 2.0 * (target - q01) / (q99 - q01) - 1.0
            if top_k > 1:
                target = self._repeat_top_k(target, top_k)
                target_valid = self._repeat_top_k(target_valid, top_k)
            safe_target = torch.where(target_valid[:, None], target, predicted.detach())
            per_selected_mse = (predicted - safe_target).square().mean(dim=-1)
            per_selected_mae = (predicted - safe_target).abs().mean(dim=-1)
            valid_float_target = target_valid.float()
            valid_count = valid_float_target.sum().clamp(min=1)
            chunk_end_state_loss = (per_selected_mse * valid_float_target).sum() / valid_count
            chunk_end_state_mae = (per_selected_mae * valid_float_target).sum() / valid_count
            chunk_end_state_valid_fraction = valid_float_target.mean()
            chunk_end_state_per_sample = (
                (per_selected_mse * valid_float_target)
                .reshape(base_actions.shape[0], top_k)
                .mean(dim=1)
                * (base_actions.shape[0] * top_k / valid_count)
            )
        spatial_loss = None
        spatial_per_sample = None
        spatial_mae = None
        spatial_valid_fraction = None
        spatial_metric_prefix = None
        spatial_weight = None
        if visual_aux_enabled and self.config.architecture_label.startswith(("arch5", "arch6", "arch7", "arch8_1", "arch8_2", *XYZ_COND_UV_ARCH_PREFIXES)):
            is_xyz = self.config.architecture_label.startswith(("arch7", "arch8_1", "arch8_2"))
            target_key, valid_key = (
                (SKILL_END_XYZ, SKILL_END_XYZ_VALID)
                if is_xyz else (SKILL_FOCUS_UV, SKILL_FOCUS_VALID)
            )
            if target_key not in batch or valid_key not in batch:
                raise KeyError(
                    f"{self.config.architecture_label} requires {target_key} and {valid_key} "
                    "in the training batch."
                )
            predicted = (
                self.model.predict_training_end_xyz()
                if is_xyz else self.model.predict_training_focus_uv()
            )
            target = batch[target_key].to(device=predicted.device, dtype=torch.float32)
            target_valid = batch[valid_key].to(device=predicted.device, dtype=torch.bool).reshape(-1)
            expected_dim = 3 if is_xyz else 2
            if target.shape != (base_actions.shape[0], expected_dim) or target_valid.shape != (base_actions.shape[0],):
                raise ValueError(
                    f"{self.config.architecture_label} spatial target/mask must have shapes "
                    f"[batch, {expected_dim}]/[batch], got {tuple(target.shape)}/{tuple(target_valid.shape)}."
                )
            if top_k > 1:
                target = self._repeat_top_k(target, top_k)
                target_valid = self._repeat_top_k(target_valid, top_k)
            safe_target = torch.where(target_valid[:, None], target, predicted.detach())
            per_selected_error = F.smooth_l1_loss(predicted, safe_target, reduction="none").mean(dim=-1)
            per_selected_mae = (predicted - safe_target).abs().mean(dim=-1)
            per_selected_loss = per_selected_error * target_valid.float()
            valid_count = target_valid.float().sum().clamp(min=1)
            spatial_per_sample = (
                per_selected_loss.reshape(base_actions.shape[0], top_k).mean(dim=1)
                * (base_actions.shape[0] * top_k / valid_count)
            )
            spatial_loss = per_selected_loss.sum() / valid_count
            spatial_mae = (per_selected_mae * target_valid.float()).sum() / valid_count
            spatial_valid_fraction = target_valid.float().mean()
            spatial_metric_prefix = "skill_end_xyz" if is_xyz else "focus_uv"
            spatial_weight = float(
                self.config.cond_end_xyz_loss_weight if is_xyz
                else self.config.cond_focus_uv_loss_weight
            )
        termination_loss = None
        termination_per_sample = None
        termination_metrics = {}
        if not action_only and self.config.architecture_label.startswith(("arch8_2", "arch9_2", "arch10_2", "arch11_2", "arch12_2")):
            if SKILL_EFFECTIVE_DE not in batch:
                raise KeyError(f"{self.config.architecture_label} requires batch['skill_effective_de'] for termination supervision.")
            logits = self.model.predict_training_termination_logits()
            distances = batch[SKILL_EFFECTIVE_DE].to(device=logits.device, dtype=torch.float32).reshape(-1)
            if distances.shape != (base_actions.shape[0],):
                raise ValueError(f"{self.config.architecture_label} skill_effective_de must have shape [batch].")
            if top_k > 1:
                distances = self._repeat_top_k(distances, top_k)
            sigma = float(self.config.bottleneck_termination_target_sigma)
            target = (
                torch.exp(-distances.square() / (2.0 * sigma * sigma))
                if sigma > 0 else (distances == 0).float()
            )
            selected_losses = F.binary_cross_entropy_with_logits(
                logits.float(), target,
                pos_weight=logits.new_tensor(self.config.bottleneck_termination_positive_weight),
                reduction="none",
            )
            termination_per_sample = selected_losses.reshape(base_actions.shape[0], top_k).mean(dim=1)
            termination_loss = termination_per_sample.mean()
            with torch.no_grad():
                predicted_positive = logits.sigmoid() >= 0.5
                target_positive = target >= 0.5
                tp = (predicted_positive & target_positive).sum().float()
                fp = (predicted_positive & ~target_positive).sum().float()
                fn = (~predicted_positive & target_positive).sum().float()
                termination_metrics = {
                    "bottleneck_termination/accuracy": (predicted_positive == target_positive).float().mean().item(),
                    "bottleneck_termination/precision": (tp / (tp + fp).clamp(min=1)).item(),
                    "bottleneck_termination/recall": (tp / (tp + fn).clamp(min=1)).item(),
                    "bottleneck_termination/target_positive_fraction": target_positive.float().mean().item(),
                    "bottleneck_termination/predicted_probability_mean": logits.sigmoid().mean().item(),
                }
        patch_align_loss = None
        patch_align_metrics: dict[str, float] = {}
        if visual_aux_enabled and self.config.trains_wrist_patch_alignment:
            patch_align_loss, patch_align_metrics = self._visual_auxiliary_loss(
                batch, top_k=top_k, start_patch_result=start_patch_result, start_xyz_result=start_xyz_result,
            )
        squared_error = residual.square()
        valid_float = valid.to(squared_error.dtype).unsqueeze(-1)
        valid_per_sample = valid.sum(dim=1).clamp(min=1).to(squared_error.dtype)
        main_per_selected = (squared_error * valid_float).sum(dim=(1, 2)) / (
            valid_per_sample * real_dim
        )
        per_sample = (
            main_per_selected.reshape(base_actions.shape[0], top_k).mean(dim=1)
            if top_k > 1
            else main_per_selected
        )
        valid_steps = valid.sum().clamp(min=1).to(squared_error.dtype)
        action_loss = (squared_error * valid_float).sum() / (valid_steps * real_dim)
        cumulative_xyz_loss = None
        cumulative_xyz_raw_loss = None
        action_objective = action_loss
        objective_per_sample = per_sample
        dsbc_loss = None
        dsbc_mae = None
        dsbc_prediction_rms = None
        dsbc_target_rms = None
        if (
            (not action_only or self.config.newtask_joint_enabled)
            and bool(getattr(self.config, "newtask_ft_dsbc_enabled", False))
        ):
            dsbc_prediction, dsbc_target = self._newtask_dsbc_training_pair(
                base_images,
                base_state,
                base_skill_code,
                base_actions,
                focus_uv=base_focus_uv,
                end_pose=base_end_pose,
            )
            dsbc_error = dsbc_prediction.float() - dsbc_target.float()
            dsbc_valid = base_valid.to(dsbc_error.dtype).unsqueeze(-1)
            dsbc_valid_per_sample = base_valid.sum(dim=1).clamp(min=1).to(
                dsbc_error.dtype
            )
            dsbc_per_sample = (
                (dsbc_error.square() * dsbc_valid).sum(dim=(1, 2))
                / (dsbc_valid_per_sample * real_dim)
            )
            dsbc_loss = dsbc_per_sample.mean()
            dsbc_mae = (
                (dsbc_error.abs() * dsbc_valid).sum()
                / (base_valid.sum().clamp(min=1).to(dsbc_error.dtype) * real_dim)
            )
            dsbc_prediction_rms = dsbc_prediction.float().square().mean().sqrt()
            dsbc_target_rms = dsbc_target.float().square().mean().sqrt()
            # Unit weight is intentional. The two graphs are parameter-disjoint,
            # and gradient clipping also isolates the DSBC head below.
            action_objective = action_objective + dsbc_loss
            objective_per_sample = objective_per_sample + dsbc_per_sample
        if not action_only and getattr(self.config, "cumulative_xyz_loss_enabled", False):
            predicted_actions = self.model._last_predicted_actions
            if predicted_actions is None:
                raise RuntimeError(
                    "cumulative XYZ loss did not receive reconstructed predicted actions."
                )
            (
                cumulative_xyz_loss,
                cumulative_xyz_raw_loss,
                cumulative_xyz_per_sample,
                _cumulative_xyz_raw_per_sample,
            ) = self._cumulative_xyz_loss(
                predicted_actions[..., :real_dim],
                actions[..., :real_dim],
                valid,
            )
            cumulative_weight = getattr(
                self.config, "cumulative_xyz_loss_weight", 0.5
            )
            if top_k > 1:
                cumulative_xyz_per_sample = cumulative_xyz_per_sample.reshape(
                    base_actions.shape[0], top_k
                ).mean(dim=1)
            action_objective = action_objective + cumulative_weight * cumulative_xyz_loss
            objective_per_sample = (
                objective_per_sample + cumulative_weight * cumulative_xyz_per_sample
            )
        if (
            not action_only
            and chunk_end_state_loss is not None
            and chunk_end_state_per_sample is not None
        ):
            chunk_weight = float(self.config.chunk_end_state_loss_weight)
            action_objective = action_objective + chunk_weight * chunk_end_state_loss
            objective_per_sample = (
                objective_per_sample + chunk_weight * chunk_end_state_per_sample
            )
        bspline_metrics = {}
        if self.config.uses_bspline_plan:
            auxiliary_flow_only = (
                self.config.uses_independent_skill_planner and not self.config.reads_bspline_plan
            )
            prediction = None if auxiliary_flow_only else self.model.take_bspline_prediction()
            if not action_only and not self._newtask_ft_skips_skill_flow():
                target = None
                if prediction is not None:
                    if SKILL_BSPLINE_STATES not in batch:
                        raise ValueError("Fullskill Bspline requires the full-skill proprio target from SkillVLADataset.")
                    target = batch[SKILL_BSPLINE_STATES].to(device=prediction.device, dtype=torch.float32)
                    if target.shape != prediction.shape or not bool(torch.isfinite(target).all()):
                        raise ValueError(f"Invalid Bspline proprio target: {tuple(target.shape)} vs {tuple(prediction.shape)}.")
                    low, high = self.config.bspline_plan_quantiles
                    q01 = constant_tensor(low, device=prediction.device, dtype=torch.get_default_dtype())
                    q99 = constant_tensor(high, device=prediction.device, dtype=torch.get_default_dtype())
                    target = 2 * (target - q01) / (q99 - q01).clamp_min(1e-6) - 1
                if getattr(self.config, "skill_planner_mode", "") == "denoising":
                    if independent_flow_loss is None:
                        raise RuntimeError("Independent planner flow supervision is missing.")
                    plan_per_sample = independent_flow_loss
                else:
                    plan_per_sample = (prediction.float() - target).square().mean(dim=(1, 2))
                plan_loss = plan_per_sample.mean()
                weight = float(self.config.bspline_loss_weight)
                action_objective = action_objective + weight * plan_loss
                objective_per_sample = objective_per_sample + weight * plan_per_sample
                bspline_metrics = {
                    "bspline/loss": scalar_metric(plan_loss.detach()),
                    "bspline/weighted": scalar_metric((weight * plan_loss).detach()),
                    "bspline/read_gate": (
                        0.0 if not self.config.reads_bspline_plan
                        else scalar_metric(self.model.bspline_read_gate.detach().tanh())
                    ),
                    "bspline/read_enabled": float(self.config.reads_bspline_plan),
                }
                if prediction is not None:
                    bspline_metrics["bspline/mae_normalized"] = scalar_metric((prediction.detach() - target).abs().mean())
                if self.config.uses_independent_skill_planner:
                    bspline_metrics["planner/flow_loss" if self.config.skill_planner_mode == "denoising"
                                    else "planner/regression_loss"] = scalar_metric(plan_loss.detach())
                if self.config.uses_bspline_preskill_memory:
                    bspline_metrics["bspline/preskill_valid_fraction"] = scalar_metric(
                        batch["preskill_valid"].detach().float().mean())
        skill_flow_loss = None
        skill_flow_per_sample = None
        # Skill supervision is opt-in during FT. Frozen Expert weights do not
        # block gradients to a trainable skill-side visual bridge/Cond encoder.
        if (
            not action_only
            and getattr(self.config, "skill_flow_enabled", False)
            and not self._newtask_ft_skips_skill_flow()
        ):
            if skill_flow_actions is None or skill_flow_is_pad is None:
                skill_flow_actions, skill_flow_is_pad = (
                    self._skill_flow_training_target(batch)
                )
            shared_time = getattr(self.model, "_last_flow_time", None)
            if shared_time is None:
                raise RuntimeError("Main action flow did not expose its sampled timestep.")
            skill_flow_kwargs = {"time": shared_time}
            if end_pose is not None:
                skill_flow_kwargs["end_pose"] = end_pose
            if latent_best_of_n:
                if skill_flow_noise is None or selected_mode_latent is None:
                    raise RuntimeError("latent Best-of-N assignment state is missing.")
                skill_flow_actions = self._repeat_top_k(skill_flow_actions, top_k)
                skill_flow_is_pad = self._repeat_top_k(skill_flow_is_pad, top_k)
                skill_flow_kwargs["noise"] = self._repeat_top_k(
                    skill_flow_noise, top_k
                )
                skill_flow_kwargs["mode_latent"] = selected_mode_latent.reshape(
                    base_actions.shape[0] * top_k,
                    int(self.config.skill_flow_latent_dim),
                )
            elif self.config.skill_flow_target == "extended_chunk":
                main_noise = getattr(self.model, "_last_flow_noise", None)
                if main_noise is None:
                    raise RuntimeError(
                        "Main action flow did not expose its sampled noise."
                    )
                skill_flow_kwargs["noise"] = self._skill_flow_noise(
                    skill_flow_actions, main_noise
                )
            if getattr(self.config, "skill_flow_state_conditioned", False):
                skill_flow_kwargs["state"] = state
            if self.config.uses_motion_window:
                skill_residual = self.model.take_skill_window_residual()[..., :real_dim]
            else:
                skill_residual = self.model.skill_only_flow_residual(
                    skill_flow_actions, skill_code, skill_flow_is_pad, **skill_flow_kwargs,
                )[..., :real_dim]
            skill_squared_error = skill_residual.square()
            skill_valid = ~skill_flow_is_pad
            skill_valid_float = skill_valid.to(skill_squared_error.dtype).unsqueeze(-1)
            skill_valid_per_sample = skill_valid.sum(dim=1).to(
                skill_squared_error.dtype
            )
            if not self.config.uses_motion_window and bool((skill_valid_per_sample == 0).any()):
                raise ValueError("Skill-flow batch contains an empty trajectory.")
            # First average timesteps within each trajectory, then average the
            # batch. Long skills therefore do not receive a larger coefficient.
            skill_flow_per_sample = (
                (skill_squared_error * skill_valid_float).sum(dim=(1, 2))
                / (skill_valid_per_sample * real_dim).clamp_min(1)
            )
            if top_k > 1:
                skill_flow_per_sample = skill_flow_per_sample.reshape(
                    base_actions.shape[0], top_k
                ).mean(dim=1)
            skill_flow_loss = skill_flow_per_sample.mean()
            skill_flow_weight = float(self.config.skill_flow_weight)
            action_objective = action_objective + skill_flow_weight * skill_flow_loss
            objective_per_sample = (
                objective_per_sample + skill_flow_weight * skill_flow_per_sample
            )
        if not action_only and spatial_loss is not None and spatial_per_sample is not None:
            action_objective = action_objective + spatial_weight * spatial_loss
            objective_per_sample = objective_per_sample + spatial_weight * spatial_per_sample
        if not action_only and termination_loss is not None and termination_per_sample is not None:
            termination_weight = float(self.config.bottleneck_termination_loss_weight)
            action_objective = action_objective + termination_weight * termination_loss
            objective_per_sample = objective_per_sample + termination_weight * termination_per_sample
        if vlm_term_per_sample is not None:
            weighted = self.config.vlm_termination_loss_weight * vlm_term_per_sample
            action_objective = action_objective + weighted.mean()
            objective_per_sample = objective_per_sample + weighted
            vlm_term_metrics["vlm_termination/weighted"] = scalar_metric(weighted.detach().mean())
            vlm_term_metrics["vlm_termination/weight"] = self.config.vlm_termination_loss_weight
        if not action_only and patch_align_loss is not None:
            action_objective = action_objective + (
                float(getattr(self.config, "patch_alignment_objective_weight", self.config.wrist_patch_align_loss_weight)) * patch_align_loss
            )
        vision_xyz_metrics = {}
        if visual_aux_enabled and getattr(self.config, "uses_separate_vision_tower_xyz", False):
            if start_xyz_result is None:
                raise RuntimeError("Independent Vision tower XYZ loss requires the start observation.")
            xyz_loss, xyz_metrics = start_xyz_result
            weight = float(self.config.vision_tower_xyz_loss_weight)
            # Outside visual aux and outside start/current patch averaging.
            action_objective = action_objective + weight * xyz_loss
            vision_xyz_metrics = {
                "vision_tower_xyz_start/loss": scalar_metric(xyz_loss.detach()),
                "vision_tower_xyz_start/weighted": scalar_metric(weight * xyz_loss.detach()),
                "vision_tower_xyz_start/weight": weight,
                **{f"vision_tower_xyz_start/{k.removeprefix('agent_end_state/')}": v
                   for k, v in xyz_metrics.items()},
            }
        loss_dict = {
            **vlm_term_metrics,
            **bspline_metrics,
            **vision_xyz_metrics,
            "action_loss": scalar_metric(action_loss.detach()),
            "visual_aux/enabled": float(visual_aux_enabled),
            "conditioning/skill_source_predictor": float(
                getattr(self.config, "training_skill_source", "gt") == "predictor"
            ),
            "regime/transition_jitter_fraction": (
                scalar_metric(self._last_transition_jitter_fraction.detach())
            ),
        }
        if "skill_start_frame" in batch and "skill_start_requested_frame" in batch:
            loss_dict["regime/start_observation_future_clipped_fraction"] = scalar_metric((
                batch["skill_start_requested_frame"].clamp_min(0) > batch["skill_start_frame"]
            ).float().mean())
        if dsbc_loss is not None:
            loss_dict.update(
                {
                    "dsbc/loss": scalar_metric(dsbc_loss.detach()),
                    "dsbc/mae": scalar_metric(dsbc_mae.detach()),
                    "dsbc/prediction_rms": scalar_metric(dsbc_prediction_rms.detach()),
                    "dsbc/target_rms": scalar_metric(dsbc_target_rms.detach()),
                    "dsbc/frs_steps": 10.0,
                    "dsbc/output_bound": 5.0,
                }
            )
        if latent_best_of_n:
            loss_dict.update(mode_latent_stats)
            loss_dict["mode_latent/gain"] = float(
                scalar_metric(self.model.mode_latent_gain.detach().float())
            )
        if spatial_loss is not None:
            loss_dict.update({
                f"{spatial_metric_prefix}/loss": scalar_metric(spatial_loss.detach()),
                f"{spatial_metric_prefix}/weighted": scalar_metric((spatial_weight * spatial_loss).detach()),
                f"{spatial_metric_prefix}/mae": scalar_metric(spatial_mae.detach()),
                f"{spatial_metric_prefix}/valid_fraction": scalar_metric(spatial_valid_fraction.detach()),
                f"{spatial_metric_prefix}/weight": spatial_weight,
            })
        if chunk_end_state_loss is not None:
            chunk_weight = float(self.config.chunk_end_state_loss_weight)
            loss_dict.update({
                "chunk_end_state/loss": scalar_metric(chunk_end_state_loss.detach()),
                "chunk_end_state/weighted": scalar_metric((
                    chunk_weight * chunk_end_state_loss
                ).detach()),
                "chunk_end_state/mae_normalized": scalar_metric(chunk_end_state_mae.detach()),
                "chunk_end_state/valid_fraction": (
                    scalar_metric(chunk_end_state_valid_fraction.detach())
                ),
                "chunk_end_state/weight": chunk_weight,
            })
        if patch_align_loss is not None:
            weight = float(getattr(self.config, "patch_alignment_objective_weight", self.config.wrist_patch_align_loss_weight))
            loss_dict.update(patch_align_metrics)
            total_prefix = (
                "patch_alignment"
                if self.config.trains_agent_patch_alignment or self.config.trains_agent_end_state_prediction
                else "wrist_patch"
            )
            loss_dict[f"{total_prefix}/loss"] = scalar_metric(patch_align_loss.detach())
            loss_dict[f"{total_prefix}/weighted"] = scalar_metric((
                weight * patch_align_loss
            ).detach())
            loss_dict[f"{total_prefix}/weight"] = weight
        if termination_loss is not None:
            loss_dict.update(termination_metrics)
            loss_dict["bottleneck_termination/loss"] = scalar_metric(termination_loss.detach())
            loss_dict["bottleneck_termination/weighted"] = scalar_metric((
                self.config.bottleneck_termination_loss_weight * termination_loss
            ).detach())
        if getattr(self.config, "mask_actions_after_skill_end", False):
            # Report the physical dataset batch once; top-K replication is an
            # optimization detail and must not change masking statistics.
            unpadded = torch.ones_like(base_valid)
            if "action_is_pad" in batch:
                unpadded &= ~batch["action_is_pad"].to(base_valid.device).bool()[
                    :, : base_valid.shape[1]
                ]
            unpadded_count = unpadded.sum().clamp(min=1)
            boundary_masked = unpadded & ~base_valid
            loss_dict.update(
                {
                    "loss_mask/skill_end_masked_fraction": scalar_metric((
                        boundary_masked.sum().float() / unpadded_count
                    ).detach()),
                    "loss_mask/valid_action_steps_mean": scalar_metric(base_valid.sum(dim=1)
                    .float()
                    .mean()
                    .detach()),
                }
            )
            if "skill_effective_de" in batch and "skill_de" in batch:
                effective_de = batch["skill_effective_de"].to(base_valid.device).float()
                original_de = batch["skill_de"].to(base_valid.device).float()
                loss_dict.update(
                    {
                        "loss_mask/effective_boundary_changed_fraction": scalar_metric((
                            effective_de != original_de
                        )
                        .float()
                        .mean()
                        .detach()),
                        "loss_mask/effective_minus_original_de_mean": scalar_metric((
                            effective_de - original_de
                        )
                        .mean()
                        .detach()),
                    }
                )
        loss_dict.update(
            self._action_diagnostic_losses(
                squared_error,
                valid,
                getattr(self.model, "_last_flow_time", None),
            )
        )
        loss_dict.update(
            {
                f"vsa_debug/{name}": value
                for name, value in self.model._last_vsa_debug_stats.items()
            }
        )
        if self._last_predicted_skill_accuracy is not None:
            loss_dict["conditioning/predictor_acc_vs_jittered_gt"] = (
                scalar_metric(self._last_predicted_skill_accuracy.detach())
            )
            loss_dict["conditioning/unique_predicted_skills"] = float(
                self._last_unique_predicted_skills
            )
        if self._last_predicted_diff_from_current is not None:
            loss_dict["conditioning/predicted_diff_from_current_gt"] = (
                scalar_metric(self._last_predicted_diff_from_current.detach())
            )
        if cumulative_xyz_loss is not None and cumulative_xyz_raw_loss is not None:
            cumulative_weight = getattr(
                self.config, "cumulative_xyz_loss_weight", 0.5
            )
            weighted_cumulative = cumulative_weight * cumulative_xyz_loss
            loss_dict.update(
                {
                    "cumulative_xyz/raw": scalar_metric(cumulative_xyz_raw_loss.detach()),
                    "cumulative_xyz/normalized": scalar_metric(cumulative_xyz_loss.detach()),
                    "cumulative_xyz/weighted": scalar_metric(weighted_cumulative.detach()),
                    "cumulative_xyz/weight": float(cumulative_weight),
                    "cumulative_xyz/horizon_normalizer_mean": scalar_metric((
                        (valid.sum(dim=1).float() + 1.0) / 2.0
                    ).mean()),
                    "cumulative_xyz/to_flow_ratio": scalar_metric(weighted_cumulative.detach()
                        / action_loss.detach().clamp(min=torch.finfo(action_loss.dtype).eps)),
                    "action_objective": scalar_metric(action_objective.detach()),
                    "action_flow_weight": 1.0,
                    "action_cumulative_xyz_weight": float(cumulative_weight),
                }
            )
        if self.config.uses_motion_window:
            loss_dict.update(self.model.residual_diagnostics(base_valid, real_dim))
            if skill_flow_is_pad is not None:
                prefix = "direct" if self.config.uses_direct_action else "residual"
                loss_dict[f"{prefix}/base_valid_fraction"] = scalar_metric((~skill_flow_is_pad).float().mean())
            # FT/action-only callers do not consume the auxiliary graph.
            self.model._last_skill_window_residual = None
        if skill_flow_loss is not None and skill_flow_per_sample is not None:
            weighted_skill_flow = self.config.skill_flow_weight * skill_flow_loss
            if skill_flow_is_pad is None:
                raise RuntimeError("Skill-flow loss is missing its padding mask.")
            loss_dict.update(
                {
                    "skill_flow/loss": scalar_metric(skill_flow_loss.detach()),
                    "skill_flow/weighted": scalar_metric(weighted_skill_flow.detach()),
                    "skill_flow/weight": float(self.config.skill_flow_weight),
                    "skill_flow/valid_steps_mean": scalar_metric((~skill_flow_is_pad)
                    .sum(dim=1)
                    .float()
                    .mean()),
                    "skill_flow/extended_chunk": float(
                        self.config.skill_flow_target == "extended_chunk"
                    ),
                    "skill_flow/state_conditioned": float(
                        self.config.skill_flow_state_conditioned
                    ),
                    "skill_flow/to_main_flow_ratio": scalar_metric(weighted_skill_flow.detach()
                        / action_loss.detach().clamp(
                            min=torch.finfo(action_loss.dtype).eps
                        )),
                    "skill_flow/total_objective": scalar_metric(action_objective.detach()),
                }
            )
        if reduction == "none":
            return objective_per_sample, loss_dict
        return action_objective, loss_dict

    @torch.no_grad()
    def select_hindsight_mode_latent(
        self,
        batch: dict,
        target_actions: Tensor,
        target_valid: Tensor,
        *,
        grid_size: int = 3,
        timesteps: int = 2,
        aggregate_windows: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Choose the Stage-1 mode z with minimum GT action-flow residual.

        This evaluation-only oracle mirrors main-route latent assignment used
        during Stage-1 training.  All z candidates share one Gaussian source
        noise and fixed FM scoring times.  The selected z and that exact source
        noise are then consumed together by the next action-chunk rollout.
        Candidate zero is the ordinary sampled per-skill latent, so the oracle
        cannot score worse than that baseline under this scoring objective.
        When ``aggregate_windows`` is true, every batch row is a different
        window from one skill. One common z is selected by averaging its
        residual over all valid actions in all of those windows.
        """
        if not getattr(
            self.config, "skill_flow_latent_best_of_n_enabled", False
        ):
            raise ValueError(
                "Hindsight latent selection requires a latent-enabled Stage-1 "
                "checkpoint."
            )
        if int(self.config.skill_flow_latent_dim) != 2:
            raise ValueError(
                "The grid hindsight oracle currently requires a 2-D mode latent."
            )
        grid_size = int(grid_size)
        timesteps = int(timesteps)
        if grid_size < 2:
            raise ValueError("Hindsight latent grid_size must be at least 2.")
        if timesteps <= 0:
            raise ValueError("Hindsight latent timesteps must be positive.")

        self.eval()
        device = next(self.parameters()).device
        state = pad_vector(batch[OBS_STATE], self.config.max_state_dim)
        skill_code = self._skill_code(batch)
        images = self._collect_images(batch)
        focus_uv = batch.get(SKILL_FOCUS_UV)
        is_arch8 = str(getattr(self.config, "architecture_label", "")).startswith(("arch8_1", "arch8_2"))
        is_arch13 = str(getattr(self.config, "architecture_label", "")).startswith(XYZ_COND_UV_ARCH_PREFIXES)
        if is_arch8 and focus_uv is None:
            raise KeyError("Arch8 oracle latent scoring requires batch['skill_focus_uv'].")
        is_arch9_1 = str(getattr(self.config, "architecture_label", "")).startswith(
            ("arch9_1", "arch9_2", "arch10_1", "arch10_2", "arch11_1", "arch11_2", "arch12_1", "arch12_2", "wristonly_1", "wristonly_2", "both_1", "both_2")
        )
        oracle_label = str(getattr(self.config, "architecture_label", ""))
        is_skill_delta = (
            oracle_label.startswith(SKILL_START_CONDITIONED_ARCH_PREFIXES)
            or oracle_label in LIT_START_END_GOAL_ARCH_LABELS
        )
        end_pose = (
            self._skill_delta_goal(batch) if is_skill_delta
            else self._xyz_cond_end_pose(batch) if is_arch13
            else batch.get(SKILL_END_STATE) if is_arch9_1 else None
        )
        if is_arch9_1 and end_pose is None:
            raise KeyError("Arch9--Arch12 oracle latent scoring requires batch['skill_end_state'].")
        if end_pose is not None and is_arch9_1:
            end_pose = end_pose[:, : (3 if self.config.skill_end_pose_mode == "xyz" else 6)]
        batch_size = int(skill_code.shape[0])
        real_action_dim = int(self.config.output_features[ACTION].shape[0])
        expected = (batch_size, int(self.config.chunk_size), real_action_dim)
        target_actions = target_actions.to(device=device, dtype=torch.float32)
        target_valid = target_valid.to(device=device, dtype=torch.bool)
        if tuple(target_actions.shape) != expected:
            raise ValueError(
                f"Hindsight target_actions must have shape {expected}, got "
                f"{tuple(target_actions.shape)}."
            )
        if tuple(target_valid.shape) != expected[:2]:
            raise ValueError(
                f"Hindsight target_valid must have shape {expected[:2]}, got "
                f"{tuple(target_valid.shape)}."
            )
        if bool((target_valid.sum(dim=1) == 0).any()):
            raise ValueError("Every hindsight sample needs at least one valid action.")

        aggregate_windows = bool(aggregate_windows)
        if aggregate_windows and not bool(
            (skill_code == skill_code[:1]).all()
        ):
            raise ValueError(
                "Aggregated hindsight windows must all use the same skill code."
            )
        baseline_skill = skill_code[:1] if aggregate_windows else skill_code
        baseline = self._inference_mode_latent(baseline_skill)
        if baseline is None:
            raise RuntimeError("Stage-1 mode-latent sampler returned no latent.")
        axis = torch.linspace(-1.0, 1.0, grid_size, device=device)
        xx, yy = torch.meshgrid(axis, axis, indexing="ij")
        grid = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)
        candidate_batch_size = 1 if aggregate_windows else batch_size
        grid = grid.unsqueeze(0).expand(candidate_batch_size, -1, -1)
        candidates = torch.cat((baseline[:, None].float(), grid), dim=1)

        actions = pad_vector(target_actions, self.config.max_action_dim).float()
        source = self.model.sample_noise(actions.shape, device).float()
        self._last_hindsight_mode_noise = (
            source[:1] if aggregate_windows else source
        ).detach().clone()
        condition_tokens = self.model._condition_tokens(
            images, batch_size=batch_size, skill_code=skill_code
        )
        target_velocity = source - actions
        time_values = torch.arange(
            1, timesteps + 1, device=device, dtype=torch.float32
        ) / float(timesteps + 1)
        denominator = target_valid.sum(dim=1).float() * float(real_action_dim)
        scores = torch.zeros(
            candidate_batch_size,
            candidates.shape[1],
            device=device,
            dtype=torch.float32,
        )

        previous_debug = bool(getattr(self.model, "_vsa_debug_active", False))
        previous_checkpointing = bool(
            getattr(self.model, "_gradient_checkpointing", False)
        )
        self.model._vsa_debug_active = False
        self.model._gradient_checkpointing = False
        try:
            for candidate_index in range(candidates.shape[1]):
                candidate_latent = candidates[:, candidate_index]
                mode_latent = (
                    candidate_latent.expand(batch_size, -1)
                    if aggregate_windows
                    else candidate_latent
                )
                candidate_score = torch.zeros(
                    batch_size, device=device, dtype=torch.float32
                )
                for time_value in time_values:
                    time = torch.full(
                        (batch_size,),
                        float(time_value.item()),
                        device=device,
                        dtype=torch.float32,
                    )
                    x_t = (
                        time[:, None, None] * source
                        + (1.0 - time[:, None, None]) * actions
                    )
                    velocity_args = (
                        condition_tokens, x_t, state, skill_code, time, mode_latent
                    )
                    spatial_kwargs = {}
                    if is_arch8:
                        spatial_kwargs["focus_uv"] = focus_uv
                    if is_arch9_1:
                        spatial_kwargs["end_pose"] = end_pose
                    if is_arch13:
                        spatial_kwargs["end_pose"] = end_pose
                    predicted_velocity = self.model._predict_velocity_from_condition(
                        *velocity_args, **spatial_kwargs
                    ).float()
                    residual = (
                        target_velocity[..., :real_action_dim]
                        - predicted_velocity[..., :real_action_dim]
                    )
                    candidate_score += (
                        residual.square()
                        * target_valid.to(residual.dtype).unsqueeze(-1)
                    ).sum(dim=(1, 2)) / denominator
                candidate_score = candidate_score / float(timesteps)
                if aggregate_windows:
                    # Weight by the number of valid scalar targets rather than
                    # giving a short final window the same weight as a full one.
                    scores[0, candidate_index] = (
                        candidate_score * denominator
                    ).sum() / denominator.sum()
                else:
                    scores[:, candidate_index] = candidate_score
        finally:
            self.model._vsa_debug_active = previous_debug
            self.model._gradient_checkpointing = previous_checkpointing

        best_indices = scores.argmin(dim=1)
        selected = candidates.gather(
            1,
            best_indices[:, None, None].expand(-1, 1, candidates.shape[-1]),
        ).squeeze(1)
        self._last_eval_baseline_mode_latent = baseline.detach().clone()
        return selected, scores

    @torch.no_grad()
    def predict_independent_plan_for_visualization(
        self, batch: dict, *, batch_indices: list[int] | None = None,
    ) -> Tensor:
        """Sample rendered slots only, reusing observation features and Action caches."""
        from .vsa_top_crop import prepare_top_crop

        batch, _ = prepare_top_crop(batch, self.config, training=False, crop=self._vsa_top_crop)
        if not getattr(self.config, "uses_independent_skill_planner", False):
            raise RuntimeError("This checkpoint has no independent skill planner.")
        if getattr(self.config, "skill_planner_mode", "") != "denoising":
            raise RuntimeError("Visualization-only sampling requires a denoising planner.")
        skill_code = self._skill_code(batch)
        end_pose = self._skill_delta_goal(batch)
        start_latent = (
            self.model._last_lower_latent if self.config.uses_dual_bottleneck else
            self.model._required_start_latent()
            if getattr(self.config, "uses_skill_prefix_vision", False)
            else None
        )
        if batch_indices is not None:
            skill_code = skill_code[batch_indices]
            end_pose = None if end_pose is None else end_pose[batch_indices]
            start_latent = None if start_latent is None else start_latent[batch_indices]
        return self.model.generate_visualization_plan(
            skill_code, end_pose, start_latent=start_latent,
            **({"batch_indices": batch_indices} if self.config.uses_dual_bottleneck else {}),
        )

    def _prepare_termination_start(self, batch: dict):
        """A private reader input; never add this state to the shared VLM prefix."""
        self.model._termination_start_state = None
        if not getattr(self.config, "vlm_termination_start_proprio", False):
            return
        start = batch.get(SKILL_START_STATE_NORMALIZED)
        if start is None:
            raise KeyError("Termination needs skill_start_state_normalized at the active skill's causal start")
        if start.ndim != 2 or start.shape[-1] != 8 or not bool(torch.isfinite(start).all()):
            raise ValueError("Termination skill-start proprio must be finite [B,8]")
        self.model._termination_start_state = start.detach()

    @torch.no_grad()
    def predict_termination_probability(self, batch: dict) -> Tensor:
        """Evaluate the integrated head on current observations, without action denoising."""
        from .vsa_top_crop import prepare_top_crop

        batch, _ = prepare_top_crop(batch, self.config, training=False)
        if not self.config.vlm_termination_enabled:
            raise RuntimeError("This checkpoint has no integrated VLM termination head.")
        self.eval()
        state = pad_vector(batch[OBS_STATE], self.config.max_state_dim)
        code = self._skill_code(batch)
        goal = self._skill_delta_goal(batch)
        memory = self.model._condition_tokens(self._collect_images(batch))
        self._prepare_termination_start(batch)
        start_kwargs = ({"start_state": self.model._termination_start_state}
                        if self.config.vlm_termination_start_proprio else {})
        return self.model.vlm_termination_from_image_tokens(memory, state, code, goal, **start_kwargs).sigmoid()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict, **kwargs) -> Tensor:
        self.eval()
        from .vsa_top_crop import prepare_top_crop

        batch, self._vsa_top_crop = prepare_top_crop(batch, self.config, training=False)
        self._prepare_termination_start(batch)
        state = pad_vector(batch[OBS_STATE], self.config.max_state_dim)
        skill_code = self._skill_code(batch)
        images = self._collect_images(batch)
        if self.config.architecture_label.startswith(("arch8_1", "arch8_2")):
            if SKILL_FOCUS_UV not in batch:
                raise KeyError("Arch8 inference requires batch['skill_focus_uv'].")
            kwargs["focus_uv"] = batch[SKILL_FOCUS_UV]
        if getattr(self.config, "uses_start_predicted_expert_xyz", False):
            # diffaux3/4 are trained with GT Expert XYZ but normally deploy
            # their own start-image XYZ readout. Evaluation may explicitly
            # inject aligned GT XYZ to isolate the downstream VSA/action
            # policy from that auxiliary prediction error.
            expert_xyz = batch.get(SKILL_EXPERT_XYZ_OVERRIDE)
            if expert_xyz is None:
                kwargs["end_pose"] = self._inference_start_xyz_goal(batch, skill_code)
            else:
                expert_xyz = expert_xyz.to(device=state.device, dtype=torch.float32)
                expected = (int(state.shape[0]), 3)
                if tuple(expert_xyz.shape) != expected or not bool(
                    torch.isfinite(expert_xyz).all()
                ):
                    raise ValueError(
                        "GT Expert XYZ override must contain finite values with "
                        f"shape {expected}, got {tuple(expert_xyz.shape)}."
                    )
                kwargs["end_pose"] = torch.cat(
                    (self._uv_goal_with_start_xyz(batch), expert_xyz), dim=-1
                )
        elif (
            self.config.architecture_label.startswith(SKILL_START_CONDITIONED_ARCH_PREFIXES)
            or self.config.architecture_label in LIT_START_END_GOAL_ARCH_LABELS
        ):
            kwargs["end_pose"] = self._skill_delta_goal(batch)
        elif self.config.architecture_label in LIT_END_ONLY_GOAL_ARCH_LABELS:
            kwargs["end_pose"] = self._xyz_cond_end_pose(batch)
        elif self.config.architecture_label.startswith(XYZ_COND_UV_ARCH_PREFIXES):
            kwargs["end_pose"] = self._xyz_cond_end_pose(batch)
        if self.config.architecture_label.startswith(("arch9_1", "arch9_2", "arch10_1", "arch10_2", "arch11_1", "arch11_2", "arch12_1", "arch12_2", "wristonly_1", "wristonly_2", "both_1", "both_2")):
            if SKILL_END_STATE not in batch:
                raise KeyError("Arch9--Arch12 inference requires batch['skill_end_state'].")
            pose_dim = 3 if self.config.skill_end_pose_mode == "xyz" else 6
            end_pose = batch[SKILL_END_STATE]
            if end_pose.ndim != 2 or end_pose.shape[1] < pose_dim:
                raise ValueError(f"Arch9--Arch12 skill_end_state must have shape [batch, >={pose_dim}].")
            kwargs["end_pose"] = end_pose[:, :pose_dim]
        mode_latent = kwargs.get("mode_latent")
        if (
            skill_code is not None
            and mode_latent is None
            and getattr(self.config, "skill_flow_latent_best_of_n_enabled", False)
        ):
            mode_latent = self._inference_mode_latent(skill_code)
            kwargs["mode_latent"] = mode_latent
        self._last_eval_baseline_mode_latent = (
            None if mode_latent is None else mode_latent.detach().clone()
        )
        latent_override = batch.get(SKILL_FLOW_MODE_LATENT_OVERRIDE)
        if latent_override is not None:
            if mode_latent is None:
                raise ValueError(
                    "A mode-latent override was provided to a latent-disabled policy."
                )
            latent_override = latent_override.to(
                device=mode_latent.device, dtype=mode_latent.dtype
            )
            if tuple(latent_override.shape) != tuple(mode_latent.shape):
                raise ValueError(
                    "Mode-latent override shape mismatch: "
                    f"expected {tuple(mode_latent.shape)}, got "
                    f"{tuple(latent_override.shape)}."
                )
            use_override = torch.isfinite(latent_override).all(
                dim=-1, keepdim=True
            )
            mode_latent = torch.where(use_override, latent_override, mode_latent)
            kwargs["mode_latent"] = mode_latent
        self._last_eval_mode_latent = (
            None if mode_latent is None else mode_latent.detach().clone()
        )

        noise_override = batch.get(SKILL_FLOW_NOISE_OVERRIDE)
        if noise_override is not None:
            batch_size = (
                int(state.shape[0]) if state is not None else int(skill_code.shape[0])
            )
            expected_noise_shape = (
                batch_size,
                int(self.config.chunk_size),
                int(self.config.max_action_dim),
            )
            noise_override = noise_override.to(device=next(self.parameters()).device)
            if tuple(noise_override.shape) != expected_noise_shape:
                raise ValueError(
                    "Flow-noise override shape mismatch: "
                    f"expected {expected_noise_shape}, got "
                    f"{tuple(noise_override.shape)}."
                )
            fallback_noise = self.model.sample_noise(
                expected_noise_shape, noise_override.device
            )
            use_override = torch.isfinite(noise_override).all(
                dim=(1, 2), keepdim=True
            )
            kwargs["noise"] = torch.where(
                use_override, noise_override, fallback_noise
            )
        elif (
            bool(getattr(self.config, "newtask_ft_dsbc_enabled", False))
            and kwargs.get("noise") is None
        ):
            with torch.no_grad():
                condition_tokens = self.model._condition_tokens(
                    images, batch_size=state.shape[0], skill_code=skill_code
                )
            predicted_noise = self._newtask_dsbc_prediction(
                condition_tokens,
                state,
                skill_code,
                focus_uv=kwargs.get("focus_uv"),
                end_pose=kwargs.get("end_pose"),
            )
            initial_noise = self.model.sample_noise(
                (
                    int(state.shape[0]),
                    int(self.config.chunk_size),
                    int(self.config.max_action_dim),
                ),
                state.device,
            )
            real_dim = int(self.config.output_features[ACTION].shape[0])
            initial_noise[..., :real_dim] = predicted_noise
            kwargs["noise"] = initial_noise
        self._prepare_preskill_memory(batch, inference=True)
        self._prepare_start_vision(batch, skill_code, kwargs.get("end_pose"), inference=True)
        self._prepare_independent_skill_plan(batch, skill_code, kwargs.get("end_pose"), inference=True)
        actions = self.model.sample_actions(images, state, skill_code, **kwargs)
        real_dim = self.config.output_features[ACTION].shape[0]
        return actions[..., :real_dim]

    @torch.no_grad()
    def predict_skill_only_action_chunk(
        self,
        batch: dict,
        *,
        horizon: int | None = None,
        **kwargs,
    ) -> Tensor:
        """Generate actions through the auxiliary skill-only training route."""
        self.eval()
        if self.config.architecture not in {
            COND_GEMMA_ARCHITECTURE,
            FIXED_VISUAL_BOTTLENECK_ARCHITECTURE,
            LAYERWISE_COND_BOTTLENECK_ARCHITECTURE,
        }:
            raise RuntimeError(
                "Skill-only rollout is unavailable for this architecture."
            )
        if not getattr(self.config, "skill_flow_enabled", False):
            raise RuntimeError(
                "Checkpoint has no trained skill-only flow path; use a *_skill "
                "or *_skill_chunk architecture."
            )
        skill_code = self._skill_code(batch)
        state = None
        if getattr(self.config, "skill_flow_state_conditioned", False):
            state = pad_vector(batch[OBS_STATE], self.config.max_state_dim)
        if (
            "mode_latent" not in kwargs
            and getattr(self.config, "skill_flow_latent_best_of_n_enabled", False)
        ):
            kwargs["mode_latent"] = self._inference_mode_latent(skill_code)
        if "end_pose" not in kwargs and (
            self.config.architecture_label.startswith(SKILL_START_CONDITIONED_ARCH_PREFIXES)
            or self.config.architecture_label in LIT_START_END_GOAL_ARCH_LABELS
        ):
            kwargs["end_pose"] = self._skill_delta_goal(batch)
        if "end_pose" not in kwargs and self.config.architecture_label in LIT_END_ONLY_GOAL_ARCH_LABELS:
            kwargs["end_pose"] = self._xyz_cond_end_pose(batch)
        if "end_pose" not in kwargs and self.config.architecture_label.startswith(EXPERT_END_POSE_XYZ_COND_UV_ARCH_PREFIXES):
            # Arch14's skill-only route is goal-conditioned; sample it with the trained condition.
            kwargs["end_pose"] = self._xyz_cond_end_pose(batch)
        self._prepare_start_vision(batch, skill_code, kwargs.get("end_pose"), inference=True)
        actions = self.model.sample_skill_only_actions(
            skill_code=skill_code,
            state=state,
            horizon=horizon,
            **kwargs,
        )
        real_dim = self.config.output_features[ACTION].shape[0]
        return actions[..., :real_dim]

    @torch.no_grad()
    def select_action(self, batch: dict, **kwargs) -> Tensor:
        self.eval()
        if not self._action_queue:
            actions = self.predict_action_chunk(batch, **kwargs)
            self._action_queue.extend(
                actions[:, : self.config.n_action_steps].transpose(0, 1)
            )
        return self._action_queue.popleft()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path,
        *,
        config=None,
        strict: bool = False,
        **kwargs,
    ):
        """Load an exact retained Stage-1 checkpoint or initialize from pi0.5."""
        local_config = Path(pretrained_name_or_path) / "config.json"
        raw_config = json.loads(local_config.read_text()) if local_config.is_file() else {}
        if raw_config.get("skillvla_backbone", getattr(config, "skillvla_backbone", "pi05")).startswith("groot_"):
            from lerobot.policies.skill_groot.policy import GrootSkillExpertPolicy
            return GrootSkillExpertPolicy.from_pretrained(pretrained_name_or_path, config=config, strict=True, **kwargs)
        saved_architecture = raw_config.get("architecture")
        if saved_architecture is None and "conditioning_route" in raw_config:
            # skillVLA_real checkpoints predate the explicit architecture field.
            saved_architecture = COND_GEMMA_ARCHITECTURE
        if raw_config.get("type") == "skill_expert":
            requested_architecture = (
                getattr(config, "architecture", None)
                if config is not None
                else saved_architecture
            )
            if saved_architecture != requested_architecture:
                raise ValueError(
                    "Stage-1 checkpoint architecture mismatch: "
                    f"checkpoint={saved_architecture!r}, "
                    f"requested={requested_architecture!r}."
                )
            saved_label = str(raw_config.get("architecture_label", ""))
            default_revision = _default_architecture_revision(saved_label, saved_architecture)
            saved_revision = str(
                raw_config.get("architecture_revision", default_revision)
            )
            requested_revision = str(
                getattr(config, "architecture_revision", saved_revision)
                if config is not None
                else saved_revision
            )
            if saved_revision != requested_revision:
                raise ValueError(
                    "cond_gemma checkpoint architecture_revision mismatch: "
                    f"checkpoint={saved_revision!r}, "
                    f"requested={requested_revision!r}."
                )
            saved_route = normalize_conditioning_route(
                raw_config.get("conditioning_route", "state_cond")
            )
            requested_route = normalize_conditioning_route(
                getattr(config, "conditioning_route", saved_route)
                if config is not None
                else saved_route
            )
            if saved_route != requested_route:
                raise ValueError(
                    "cond_gemma checkpoint conditioning_route mismatch: "
                    f"checkpoint={saved_route!r}, requested={requested_route!r}."
                )
        if config is None:
            config = PreTrainedConfig.from_pretrained(pretrained_name_or_path, **kwargs)
            config.architecture = str(
                raw_config.get("architecture", COND_GEMMA_ARCHITECTURE)
            )
            loaded_label = str(raw_config.get("architecture_label", ""))
            default_revision = _default_architecture_revision(loaded_label, config.architecture)
            config.architecture_revision = str(
                raw_config.get("architecture_revision", default_revision)
            )
        adapter_state = None
        weights_source = pretrained_name_or_path
        if raw_config.get("termination_base_checkpoint"):
            from .termination_adapter import load_adapter
            weights_source, adapter_state = load_adapter(Path(pretrained_name_or_path), raw_config, config)
        elif config.termination_base_checkpoint:
            from .termination_adapter import verify_base
            base, digest = verify_base(config.termination_base_checkpoint, config.termination_base_sha256)
            if base.resolve() != Path(pretrained_name_or_path).resolve():
                raise ValueError("The initial Term retrofit must load its exact fixed VSA.")
            config.termination_base_sha256 = digest
        policy = cls(config, **kwargs)
        loaded = _load_pretrained_state_dict(
            weights_source,
            kwargs,
            architecture=config.architecture,
            vision_conditioning_mode=getattr(
                config,
                "vision_conditioning_mode",
                INTERLEAVED_CROSS_ATTENTION,
            ),
            include_predictor_vlm=config.uses_skill_predictor,
            include_condition_vlm=config.uses_pi05_vlm_vision,
        )
        if loaded is None:
            raise FileNotFoundError(f"Could not load Stage-1 initialization: {pretrained_name_or_path}")
        if adapter_state is not None:
            base_state, is_base_pi05 = loaded
            if is_base_pi05:
                raise ValueError("A Term adapter requires a full SkillVLA VSA base.")
            loaded = ({**base_state, **adapter_state}, False)

        state_dict, is_pi05 = loaded
        expert_prefix = "model.gemma_expert."
        if is_pi05 and not any(key.startswith(expert_prefix) for key in state_dict):
            raise RuntimeError("The pi0.5 checkpoint contains no compatible action-expert weights.")
        if is_pi05:
            state_dict, routed = route_plain_to_base(
                state_dict, set(policy.state_dict())
            )
            if routed:
                log.info(
                    "Stage-1 pi0.5 initialization routed %d predictor VLM tensors "
                    "into LoRA base projections.",
                    routed,
                )
        if is_pi05 and config.uses_skill_predictor:
            expected_vlm = {
                f"model.skill_predictor.vlm.{key}"
                for key in policy.model.skill_predictor.vlm.state_dict()
                if ".adapters." not in key
            }
            missing_vlm = expected_vlm - set(state_dict)
            if missing_vlm:
                raise RuntimeError(
                    "The pi0.5 checkpoint is incomplete for the frozen predictor VLM; "
                    f"missing={sorted(missing_vlm)[:20]}"
                )
        if is_pi05 and config.uses_pi05_vlm_vision:
            expected_vlm = {f"model.cond_encoder.vlm.{key}" for key in policy.model.cond_encoder.vlm.state_dict()}
            missing_vlm = expected_vlm - set(state_dict)
            if missing_vlm:
                raise RuntimeError(f"The pi0.5 condition VLM is incomplete: missing={sorted(missing_vlm)[:20]}")
        # Most Stage-1 tensors follow the configured model dtype. Optional
        # FP32 islands (currently the mode-latent projection/gain) instead use
        # their destination dtype so save/load does not silently requantize
        # them through BF16.
        target_state = policy.state_dict()
        state_dict = {
            key: value.to(
                target_state[key].dtype if key in target_state else policy._torch_dtype()
            )
            for key, value in state_dict.items()
        }
        missing, unexpected = policy.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(
                "Stage-1 initialization produced unexpected tensors: "
                f"{sorted(unexpected)}"
            )
        if not is_pi05 and missing:
            disallowed_missing = sorted(
                key
                for key in missing
                if not (
                    config.newtask_joint_enabled
                    and key.startswith("model.skill_predictor.")
                )
                and not (
                    config.newtask_joint_enabled
                    and config.newtask_joint_terminator_enabled
                    and key.startswith("model.fsq_term_train.")
                )
                and not (
                    config.newtask_ft_dsbc_enabled
                    and not raw_config.get("newtask_ft_dsbc_enabled", False)
                    and key.startswith("newtask_dsbc_head.")
                )
                and not (
                    config.termination_only_training
                    and not raw_config.get("vlm_termination_enabled", False)
                    and not raw_config.get("termination_only_training", False)
                    and key.startswith("model.vlm_termination_bottleneck.")
                )
            )
            if disallowed_missing:
                raise RuntimeError(
                    "Stage-1 checkpoint mismatch: "
                    f"missing={disallowed_missing}, unexpected={sorted(unexpected)}"
                )
        if is_pi05:
            disallowed_missing = sorted(
                key
                for key in missing
                if not _allowed_pi05_missing_key(key, config)
            )
            if disallowed_missing:
                raise RuntimeError(
                    "The pi0.5 warm-start is incomplete outside the explicit "
                    "Stage-1 new-parameter allowlist: "
                    f"missing={disallowed_missing}"
                )
        if is_pi05 and config.training_skill_source == "predictor":
            policy._initialize_frozen_skill_predictor(
                config.skill_predictor_checkpoint_path
            )
        # Only the initial VSA warm-start lacks Predictor tensors. A saved
        # Joint checkpoint already contains the jointly trained Predictor and
        # must never be overwritten by its original source on resume/eval.
        if config.newtask_joint_enabled and not raw_config.get(
            "newtask_joint_enabled", False
        ):
            policy._initialize_joint_skill_predictor(
                config.skill_predictor_checkpoint_path
            )
        # As with Predictor, only the initial VSA warm-start lacks the selected
        # Terminator tensors.  A saved Joint checkpoint must retain its own
        # co-trained Terminator on resume/evaluation.
        if (
            config.newtask_joint_enabled
            and config.newtask_joint_terminator_enabled
            and not raw_config.get("newtask_joint_terminator_enabled", False)
        ):
            policy.load_external_terminator(config.terminator_checkpoint_path)
        source = "explicit pi0.5 initialization" if is_pi05 else "exact Stage-1 checkpoint"
        log.info(
            "Stage 1 <- %s: loaded=%d, fresh=%d, unexpected=%d.",
            source,
            len(state_dict),
            len(missing),
            len(unexpected),
        )
        return policy
