"""Configuration for the Stage-1 vision-state-action prior."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig, MuonConfig
from lerobot.optim.schedulers import (
    CosineDecayWithWarmupSchedulerConfig,
    LRSchedulerConfig,
    WarmupConstantSchedulerConfig,
)
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.configs.skill_predictor_modes import migrate_predictor_config, normalize_predictor_mode, validate_predictor_mode
from lerobot.configs.uv_fullskill import (
    DUAL_BOTTLENECK_NAMES,
    DUAL_BOTTLENECK_NOPROPRIO_LABEL,
    DUAL_BOTTLENECK_NOPROPRIO_LAST_LABEL,
    DUAL_BOTTLENECK_NOPROPRIO_WOVIS_LABEL,
    DUAL_BOTTLENECK_TERM_DETACH_LABEL,
    VANILA_LABELS,
    VANILA_REVISIONS,
    VANILA_LEGACY_REVISIONS,
    VANILA_PI05_VLM_UNIFORM_LABELS,
    UV_BSPLINE_DIFFAUX3_LABELS,
    UV_BSPLINE_DIFFAUX4_LABELS,
    UV_BSPLINE_DIFFAUX4_START_XYZ_BASE_LABELS,
    UV_BSPLINE_DUAL_XYZ_LABELS,
    UV_BSPLINE_EXPERT_UV_XYZ_LABELS,
    UV_BSPLINE_GT_XYZ_LABELS,
    UV_BSPLINE_DIFFAUX_LABELS,
    UV_BSPLINE_JOINT_SELF_ATTENTION_LABEL,
    UV_BSPLINE_PREDICTED_XYZ_LABELS,
    UV_BSPLINE_REVISIONS,
    UV_BSPLINE_SKILL_LABELS,
    UV_BSPLINE_SKILL_UV_LABELS,
    UV_BSPLINE_SKILL_COND_UV_LABELS,
    UV_BSPLINE_SKILL_NOUV_BASE_LABELS,
    UV_BSPLINE_SKILL_WOVIS_LABELS,
    PI05_VLM_LABELS,
    PI05_VLM_WOVIS_LEGACY_REVISIONS,
    vanila_base_label,
    vanila_bridge_layers,
    bspline_base_label,
)


COND_GEMMA_ARCHITECTURE = "cond_gemma"
COND_GEMMA_ARCHITECTURE_REVISION = "skillvla_real_v1"
RESIDUAL_PATCH_DGD_ARCH_LABELS = tuple(f"residual_patch_{i}_dGD" for i in range(1, 7))
RESIDUAL_PATCH_ARCH_LABELS = tuple(f"residual_patch_{i}" for i in range(1, 7)) + RESIDUAL_PATCH_DGD_ARCH_LABELS
RESIDUAL_PATCH_REVISION = "layerwise_cond_bottleneck_residual_patch_v1"
DIRECT_PATCH_DGD_ARCH_LABELS = tuple(f"direct_patch_{i}_dGD" for i in range(1, 7))
DIRECT_PATCH_ARCH_LABELS = tuple(f"direct_patch_{i}" for i in range(1, 7)) + DIRECT_PATCH_DGD_ARCH_LABELS
DIRECT_PATCH_REVISION = "layerwise_cond_bottleneck_direct_patch_v1"
WINDOW_PATCH_ARCH_LABELS = RESIDUAL_PATCH_ARCH_LABELS + DIRECT_PATCH_ARCH_LABELS
FIXED_VISUAL_BOTTLENECK_ARCHITECTURE = "fixed_visual_bottleneck"
FIXED_VISUAL_BOTTLENECK_REVISION = "fixed_visual_bottleneck_v1"
LATE_VISUAL_BOTTLENECK_REVISION = "late_visual_bottleneck_v1"
LAYERWISE_COND_BOTTLENECK_ARCHITECTURE = "layerwise_cond_bottleneck"
LAYERWISE_COND_BOTTLENECK_REVISION = "layerwise_cond_bottleneck_v1"
LAYERWISE_COND_BOTTLENECK_CORE_EXIT_REVISION = "layerwise_cond_bottleneck_core_exit_v1"
LAYERWISE_COND_BOTTLENECK_UV_REVISION = "layerwise_cond_bottleneck_core_exit_uv_v1"
LAYERWISE_COND_BOTTLENECK_LATENT_UV_REVISION = "layerwise_cond_bottleneck_core_exit_latent_uv_v1"
LAYERWISE_COND_BOTTLENECK_LATENT_XYZ_REVISION = "layerwise_cond_bottleneck_core_exit_latent_xyz_v1"
LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_REVISION = "layerwise_cond_bottleneck_uv_cond_xyz_v1"
LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_REVISION = "layerwise_cond_bottleneck_xyz_cond_uv_v1"
LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_EXPERT_END_POSE_REVISION = "layerwise_cond_bottleneck_xyz_cond_uv_expert_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_END_POSE_REVISION = "layerwise_cond_bottleneck_xyz_skill_cond_uv_expert_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_delta_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_delta_bridge_proprio_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_start_end_bridge_proprio_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_ALIGN_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_delta_align_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_ALIGN_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_delta_bridge_proprio_align_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_start_end_bridge_proprio_align_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_ALIGN_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_wrist_patch_align_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_ALIGN_REVISION = "layerwise_cond_bottleneck_both_cond_skill_end_pose_expert_skill_dual_patch_align_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_wrist_patch_dedicated_align_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION = "layerwise_cond_bottleneck_both_cond_skill_end_pose_expert_skill_dual_patch_dedicated_align_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION = "layerwise_cond_bottleneck_both_cond_skill_end_pose_expert_skill_start_end_bridge_proprio_dual_patch_dedicated_align_v1"
FULLSKILL_1_REVISION = "layerwise_cond_bottleneck_fullskill_1_chunk_end_dual_patch_v1"
FULLSKILL_2_REVISION = "layerwise_cond_bottleneck_fullskill_2_no_visual_aux_v1"
FULLSKILL_VIS_1_REVISION = "layerwise_cond_bottleneck_fullskill_vis_1_lit7_start_l1_current_l18_v1"
# Keep the original label/revision readable for already-saved checkpoints.
FULLSKILL_VIS_LEGACY_REVISIONS = {
    "fullskill_vis_1": FULLSKILL_VIS_1_REVISION,
    "fullskill_vis_1_firstlayer": FULLSKILL_VIS_1_REVISION,
    "fullskill_vis_1_lastlayer": "layerwise_cond_bottleneck_fullskill_vis_1_lit7_start_l17_current_l18_v1",
    "fullskill_vis_2_firstlayer": "layerwise_cond_bottleneck_fullskill_vis_2_both3_start_l1_current_l18_v1",
    "fullskill_vis_2_lastlayer": "layerwise_cond_bottleneck_fullskill_vis_2_both3_start_l17_current_l18_v1",
}
FULLSKILL_VIS_REVISIONS = {
    label: revision if label == "fullskill_vis_1"
    else revision.removesuffix("_v1") + "_symmetric_start_patch_v2"
    for label, revision in FULLSKILL_VIS_LEGACY_REVISIONS.items()
}
FULLSKILL_VIS_FINAL_CURRENT_LABELS = (
    "fullskill_vis_2_lastlayer_lastvis",
    "fullskill_vis_2_lastlayer_lastvis_last",
    "fullskill_vis_2_lastlayer_lastvis_first",
)
FULLSKILL_VIS_REVISIONS.update({
    label: f"layerwise_cond_bottleneck_{label}_split_v1"
    for label in FULLSKILL_VIS_FINAL_CURRENT_LABELS
})
# Keep old 17+1 checkpoint identities intact; other splits have a new contract.
FULLSKILL_VIS_SPLIT_REVISIONS = {
    label: f"layerwise_cond_bottleneck_{label}_split_v3"
    for label in FULLSKILL_VIS_LEGACY_REVISIONS
}
FULLSKILL_VIS_ARCH_LABELS = tuple(FULLSKILL_VIS_REVISIONS)
BSPLINE_LEGACY_REVISIONS = {
    f"fullskill_bspline_{i}_firstlayer": f"fullskill_bspline_{i}_plan30_l9_read_l10_v1"
    for i in (2, 3, 4)
}
BSPLINE_REVISIONS = {
    f"fullskill_bspline_{i}_firstlayer": f"fullskill_bspline_{i}_plan_split_bridge_v2"
    for i in (2, 3, 4)
}
BSPLINE_REVISIONS.update({
    f"fullskill_bspline_{i}_lastlayer": f"fullskill_bspline_{i}_plan_split_start_lastprefix_v3"
    for i in (2, 3, 4)
})
BSPLINE_REVISIONS.update({
    "fullskill_bspline_5_firstlayer": "fullskill_bspline_5_plan_split_start_first_cond_no_xyz_v1",
    "fullskill_bspline_5_lastlayer": "fullskill_bspline_5_plan_split_start_lastprefix_cond_no_xyz_v1",
    "fullskill_bspline_6_firstlayer": "fullskill_bspline_6_plan_split_start_first_cond_no_xyz_proprio_v1",
    "fullskill_bspline_6_lastlayer": "fullskill_bspline_6_plan_split_start_lastprefix_cond_no_xyz_proprio_v1",
})
BSPLINE_REVISIONS.update({
    f"fullskill_bspline_3_{position}_{route}": (
        f"fullskill_bspline_3_plan_split_start_{'first' if position == 'firstlayer' else 'lastprefix'}_{route}_v1"
    )
    for position in ("firstlayer", "lastlayer")
    for route in ("lastvis", "lastvis_first", "lastvis_last")
})
BSPLINE_REVISIONS["fullskill_bspline_3_lastlayer_lastvis_current"] = (
    "fullskill_bspline_3_plan_split_lastvis_shared_current_v1"
)
BSPLINE_REVISIONS["fullskill_bspline_3_lastlayer_lastvis_current_preskill"] = (
    "fullskill_bspline_3_plan_split_shared_current_detached_preskill_tau1_v1"
)
BSPLINE_REVISIONS["fullskill_bspline_3_lastlayer_lastvis_current_none"] = (
    "fullskill_bspline_3_plan_split_shared_current_no_plan_read_v1"
)
BSPLINE_REVISIONS.update(UV_BSPLINE_REVISIONS)
BSPLINE_ARCH_LABELS = tuple(BSPLINE_REVISIONS)
START_VISION_ARCH_LABELS = FULLSKILL_VIS_ARCH_LABELS + BSPLINE_ARCH_LABELS + VANILA_LABELS
LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION = "layerwise_cond_bottleneck_both_cond_skill_end_pose_expert_skill_start_end_bridge_proprio_dual_patch_align_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_GOAL_FREE_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION = "layerwise_cond_bottleneck_both_cond_skill_expert_skill_start_end_bridge_proprio_dual_patch_dedicated_align_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_LIT_1_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_expert_skill_start_end_bridge_proprio_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_LIT_1_REVISION = "layerwise_cond_bottleneck_both_cond_skill_expert_skill_start_end_bridge_proprio_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_LIT_2_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_expert_skill_start_end_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_LIT_2_REVISION = "layerwise_cond_bottleneck_both_cond_skill_expert_skill_start_end_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_LIT_3_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_expert_skill_end_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_LIT_3_REVISION = "layerwise_cond_bottleneck_both_cond_skill_expert_skill_end_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_LIT_4_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_start_end_bridge_proprio_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_REVISION = "layerwise_cond_bottleneck_both_cond_skill_end_pose_expert_skill_start_end_bridge_proprio_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_LIT_5_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_start_end_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_LIT_5_REVISION = "layerwise_cond_bottleneck_both_cond_skill_end_pose_expert_skill_start_end_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_LIT_6_REVISION = "layerwise_cond_bottleneck_both_cond_proprio_expert_skill_start_end_chunk_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_LIT_7_REVISION = "layerwise_cond_bottleneck_both_cond_skill_end_pose_expert_skill_start_end_dual_patch_dedicated_align_v1"
LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_DEDICATED_REVISION = "layerwise_cond_bottleneck_both_cond_skill_end_pose_expert_skill_start_end_bridge_proprio_dedicated_chunk_end_pose_v1"
LIT_CHUNK_END_POSE_ARCH_LABELS = (
    "wristonly_lit_1", "wristonly_lit_2", "wristonly_lit_3", "wristonly_lit_4", "wristonly_lit_5",
    "both_lit_1", "both_lit_2", "both_lit_3", "both_lit_4", "both_lit_5", "both_lit_6", "both_lit_4_dedicated",
)
LIT_START_END_GOAL_ARCH_LABELS = (
    *START_VISION_ARCH_LABELS,
    "wristonly_lit_1", "wristonly_lit_2", "wristonly_lit_4", "wristonly_lit_5",
    "both_lit_1", "both_lit_2", "both_lit_4", "both_lit_5", "both_lit_6", "both_lit_7", "both_lit_4_dedicated",
)
LIT_END_ONLY_GOAL_ARCH_LABELS = ("wristonly_lit_3", "both_lit_3")
LIT_COND_END_GOAL_ARCH_LABELS = (
    *START_VISION_ARCH_LABELS,
    "wristonly_lit_4", "both_lit_4", "wristonly_lit_5", "both_lit_5", "both_lit_7", "both_lit_4_dedicated",
)
# Arch16--Arch18 plus a TRAINING-ONLY head that must name the wrist patch holding the skill-end
# EEF, to keep the vision encoder spatially grounded. Deployment is identical to the base label,
# but the checkpoint carries the extra head, hence its own revision. Every label -> revision or
# label -> model-class chain must test these prefixes BEFORE the bare "arch16"/"arch17"/"arch18".
WRIST_PATCH_ALIGN_ARCH_PREFIXES = (
    *START_VISION_ARCH_LABELS,
    "arch16_align", "arch17_align", "arch18_align",
    "wristonly_1", "wristonly_2", "both_1", "both_2", "both_3", "both_4", "both_5", "both_lit_7", "fullskill_1",
) + WINDOW_PATCH_ARCH_LABELS
DUAL_PATCH_ALIGN_ARCH_PREFIXES = ("both_1", "both_2", "both_3", "both_4", "both_5", "both_lit_7", "fullskill_1") + START_VISION_ARCH_LABELS + WINDOW_PATCH_ARCH_LABELS
SKILL_ONLY_PATCH_ALIGN_ARCH_PREFIXES = ("wristonly_1", "wristonly_2", "both_1", "both_2")
LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_NORM_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_start_end_bridge_proprio_align_norm_v1"
# Arch18_align whose goal xyz is quantile-normalized with observation.state's own q01/q99, so the
# skill-start and skill-end xyz the Expert reads share the proprio scale instead of being raw
# metres. Same parameters as arch18_align -- only the input scaling differs, which is exactly why
# it needs its own revision, and why these prefixes must be tested BEFORE "arch18_align".
WRIST_GOAL_NORMALIZED_ARCH_PREFIXES = ("arch18_align_norm",)
LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_SKILL_DELTA_REVISION = "layerwise_cond_bottleneck_xyz_skill_cond_uv_expert_skill_delta_v1"
LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_REVISION = "layerwise_cond_bottleneck_xyz_skill_cond_uv_v1"
# Labels whose Cond-Gemma takes the skill-end EEF pose and whose final bottleneck predicts
# focus UV from the ORIGINAL agent view. Arch14 additionally feeds that pose to the Action
# Expert AdaRMS (Arch11-style), so it reaches both the deployed and the skill-only route.
# Arch15 = Arch14 plus the skill itself in the Cond-Gemma AdaRMS (Arch9/Arch11-style).
# Arch19 = Arch15 whose Expert goal is the skill displacement (Arch16-style); Cond keeps the
# absolute skill-end xyz. Arch20 = Arch15 without any Expert goal (= Arch13 + skill in Cond).
XYZ_COND_UV_ARCH_PREFIXES = ("arch13", "arch14", "arch15", "arch19", "arch20")
# Subset whose Action Expert AdaRMS also receives a goal: the skill-end pose (Arch14/Arch15,
# xyz|pose selectable) or the skill displacement (Arch19, xyz).
EXPERT_END_POSE_XYZ_COND_UV_ARCH_PREFIXES = ("arch14", "arch15", "arch19")
# Subset whose Cond-Gemma AdaRMS also receives the skill.
SKILL_COND_XYZ_COND_UV_ARCH_PREFIXES = ("arch15", "arch19", "arch20")
# Every label whose VSA consumes ONLY the wrist camera.
WRIST_ONLY_ARCH_PREFIXES = (
    "arch9_1", "arch9_2", "arch10_1", "arch10_2", "arch11_1", "arch11_2", "arch12_1", "arch12_2", "arch16", "arch17", "arch18", "wristonly_1", "wristonly_2", "wristonly_lit_1", "wristonly_lit_2", "wristonly_lit_3", "wristonly_lit_4", "wristonly_lit_5",
)
# Arch16 = Arch11_1 whose Action Expert goal is the skill displacement (skill-end xyz minus the
# xyz at which the skill started) instead of the absolute skill-end xyz. Cond-Gemma still gets the
# absolute goal next to its proprio. Arch17 = Arch16 plus current proprio in the AdaRMS of the
# terminal bridge Expert layer(s) only, which the skill-only route never executes. Arch19 applies
# the same displacement goal to Arch15 (agent view + bottleneck UV head instead of wrist-only).
SKILL_DELTA_GOAL_ARCH_PREFIXES = ("arch16", "arch17", "arch19")
# Arch18 = Arch17 whose Expert receives the skill-start xyz and the skill-end xyz as two separate
# absolute inputs instead of their difference, so the bridge-layer proprio can interact with both.
SKILL_START_END_GOAL_ARCH_PREFIXES = ("arch18", "both_3", "both_4", "both_5", "fullskill_1", "fullskill_2") + WINDOW_PATCH_ARCH_LABELS
# Every label whose Expert goal needs the latched skill-start state.
SKILL_START_CONDITIONED_ARCH_PREFIXES = SKILL_DELTA_GOAL_ARCH_PREFIXES + SKILL_START_END_GOAL_ARCH_PREFIXES
LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_TERMINATION_REVISION = "layerwise_cond_bottleneck_uv_cond_xyz_termination_v1"
LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_COND_TERMINATION_REVISION = "layerwise_cond_bottleneck_uv_cond_xyz_cond_termination_v2"
LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_REVISION = "layerwise_cond_bottleneck_wrist_skill_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_TERMINATION_REVISION = "layerwise_cond_bottleneck_wrist_skill_end_pose_termination_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_COND_TERMINATION_REVISION = "layerwise_cond_bottleneck_wrist_skill_end_pose_cond_termination_v2"
LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_REVISION = "layerwise_cond_bottleneck_wrist_proprio_expert_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_COND_TERMINATION_REVISION = "layerwise_cond_bottleneck_wrist_proprio_expert_end_pose_cond_termination_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_end_pose_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_TERMINATION_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_end_pose_cond_termination_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_v1"
LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_TERMINATION_REVISION = "layerwise_cond_bottleneck_wrist_cond_skill_end_pose_expert_skill_cond_termination_v1"
SUPPORTED_ARCHITECTURE_LABELS = frozenset(
    {
        *VANILA_LABELS,
        *BSPLINE_ARCH_LABELS,
        "arch0",
        "arch0_skill",
        "arch0_skill_chunk",
        "arch1",
        "arch1_skill",
        "arch1_skill_chunk",
        "arch2",
        "arch2_skill",
        "arch2_skill_chunk",
        "arch3",
        "arch3_skill",
        "arch3_skill_chunk",
        "arch4",
        "arch4_skill",
        "arch4_skill_chunk",
        "arch5",
        "arch5_skill",
        "arch5_skill_chunk",
        "arch6",
        "arch6_skill",
        "arch6_skill_chunk",
        "arch7",
        "arch7_skill",
        "arch7_skill_chunk",
        "arch8_1",
        "arch8_1_skill",
        "arch8_1_skill_chunk",
        "arch8_2",
        "arch8_2_skill",
        "arch8_2_skill_chunk",
        "arch9_1",
        "arch9_1_skill",
        "arch9_1_skill_chunk",
        "arch9_2",
        "arch9_2_skill",
        "arch9_2_skill_chunk",
        "arch10_1",
        "arch10_1_skill",
        "arch10_1_skill_chunk",
        "arch10_2",
        "arch10_2_skill",
        "arch10_2_skill_chunk",
        "arch11_1",
        "arch11_1_skill",
        "arch11_1_skill_chunk",
        "arch11_2",
        "arch11_2_skill",
        "arch11_2_skill_chunk",
        "arch12_1",
        "arch12_1_skill",
        "arch12_1_skill_chunk",
        "arch12_2",
        "arch12_2_skill",
        "arch12_2_skill_chunk",
        "arch13",
        "arch13_skill",
        "arch13_skill_chunk",
        "arch14",
        "arch14_skill",
        "arch14_skill_chunk",
        "arch15",
        "arch15_skill",
        "arch15_skill_chunk",
        "arch16",
        "arch16_skill",
        "arch16_skill_chunk",
        "arch16_align",
        "arch16_align_skill",
        "arch16_align_skill_chunk",
        "arch17",
        "arch17_skill",
        "arch17_skill_chunk",
        "arch17_align",
        "arch17_align_skill",
        "arch17_align_skill_chunk",
        "arch18",
        "arch18_skill",
        "arch18_skill_chunk",
        "arch18_align",
        "arch18_align_skill",
        "arch18_align_skill_chunk",
        "arch18_align_norm",
        "arch18_align_norm_skill",
        "arch18_align_norm_skill_chunk",
        "arch19",
        "arch19_skill",
        "arch19_skill_chunk",
        "arch20",
        "arch20_skill",
        "arch20_skill_chunk",
        "wristonly_1",
        "wristonly_2",
        "both_1",
        "both_2",
        "both_3",
        "fullskill_1",
        "fullskill_2",
        *FULLSKILL_VIS_ARCH_LABELS,
        "both_4",
        "both_5",
        "wristonly_lit_1",
        "wristonly_lit_2",
        "wristonly_lit_3",
        "wristonly_lit_4",
        "wristonly_lit_5",
        "both_lit_1",
        "both_lit_2",
        "both_lit_3",
        "both_lit_4",
        "both_lit_5",
        "both_lit_6",
        "both_lit_7",
        "both_lit_4_dedicated",
        *RESIDUAL_PATCH_ARCH_LABELS,
        *DIRECT_PATCH_ARCH_LABELS,
    }
)
INTERLEAVED_CROSS_ATTENTION = "interleaved_cross_attention"
FIXED_BOTTLENECK_CROSS_ATTENTION = "fixed_bottleneck_cross_attention"
LAYERWISE_COND_BOTTLENECK_CROSS_ATTENTION = (
    "layerwise_cond_bottleneck_cross_attention"
)
# These legacy route groups remain exported because Stage 2 imports them while
# loading historical metadata. New Stage-1 configs never select one.
STATELESS_CONDITIONING_ROUTES = frozenset({"skillonly_cond", "visiononly_cond"})
SKILLLESS_CONDITIONING_ROUTES = frozenset({"stateonly_cond", "visiononly_cond"})
VISIONLESS_CONDITIONING_ROUTES = frozenset({"state_skill_only_cond"})


def is_arch2_label(label: str) -> bool:
    """Arch2 and its *_skill modes; a bare ``startswith("arch2")`` would also match Arch20."""
    return label == "arch2" or label.startswith("arch2_")


def normalize_conditioning_route(route: str) -> str:
    return str(route).strip().lower()


@PreTrainedConfig.register_subclass("skill_expert")
@dataclass
class SkillExpertConfig(PreTrainedConfig):
    """Configuration shared by the retained Stage-1 modes."""

    model_type: str = "skill_expert"
    skillvla_backbone: str = "pi05"
    groot_base_path: str = ""
    groot_optimizer_grouping: str = "legacy"  # old checkpoints keep their optimizer layout
    # Native N1.7 mixed precision: FP32 parameters, BF16 autocast for compute.
    # Default False preserves the precision of historical SkillVLA checkpoints.
    groot_use_bf16: bool = False
    # Saved contract, not a YAML tuning option. Old GR00T checkpoints omitted
    # full-skill slot positions; preserve that behavior when loading them.
    groot_fullskill_position_encoding: str = "native_v1"
    # Internal checkpoint contract: normalized VLM memories, cropped wrist
    # targets and 256-bin UV text. Not a recipe tuning option.
    groot_vsa_adapter_revision: str = "memorynorm_crop_uv256_v2"
    # Checkpoint-owned contract for the custom SkillVLA banks/readout.
    # Old runs used hardcoded 8-head banks and SiLU before the plan output.
    groot_bottleneck_readout_revision: str = "pi05_v1"
    # Keep pretrained cross-attention for existing checkpoints. The gated
    # experiment replaces only native cross slots, with independent 97/3 reads.
    groot_bottleneck_bridge: str = "native"  # native | gated
    groot_bridge_heads: int = 8
    groot_bridge_gate_init: float = 0.01
    # Optional extra UV-only modulation of early action/fullskill FFN inputs.
    # Historical checkpoints and baseline runs keep native attention-only UV.
    groot_uv_conditioning: str = "attention"
    # Missing metadata migrates to legacy; never silently change saved weights.
    groot_training_revision: str = "pi05_aligned_v1"
    groot_native_settings: dict = field(default_factory=dict)
    dtype: str = "float32"

    architecture: str = COND_GEMMA_ARCHITECTURE
    architecture_label: str = "arch0"
    architecture_revision: str = COND_GEMMA_ARCHITECTURE_REVISION
    vision_conditioning_mode: str = INTERLEAVED_CROSS_ATTENTION
    include_state_in_visual_crossattn: bool = True
    include_skill_in_visual_crossattn: bool = True
    action_expert_variant: str = "gemma_300m"
    cond_encoder_variant: str = "gemma_300m"
    # New runs select one backend for both layerwise Cond and Expert streams.
    # None preserves pre-unification checkpoints (including Cond-only SDPA).
    attention_backend: str | None = None
    # Compatibility field for Cond-only checkpoints; not a second YAML knob.
    cond_attention_backend: str = "eager"
    conditioning_route: str = "state_cond"
    chunk_size: int = 10
    n_action_steps: int = 5
    max_state_dim: int = 32
    max_action_dim: int = 32
    # Ordered image interface consumed by the VSA.  The historical two-camera
    # LIBERO contract remains the default; ABC opts into top/left/right.
    skill_image_keys: list[str] = field(default_factory=lambda: [
        "observation.images.image",
        "observation.images.wrist_image",
    ])
    # Dimensionality of the full-skill proprio plan.  This is 8 for LIBERO and
    # 14 absolute joint values for the bimanual ABC robot.
    skill_plan_state_dim: int = 8
    # ABC-only spatial supervision: two top-view goals, one goal in each wrist,
    # and the two 3-D EEF endpoints from a fused three-camera representation.
    bimanual_spatial_auxiliary: bool = False
    bimanual_goal_xyz_q01: list[float] | None = None
    bimanual_goal_xyz_q99: list[float] | None = None
    # Logical FSQ taxonomy identity. Dataset variants such as ``_relabeled``
    # may have a different physical folder while preserving the same code
    # meanings. Empty keeps historical checkpoints backward compatible.
    skill_code_space_id: str = ""
    # Dataset/runtime proprio coordinate contract. Historical checkpoints use
    # world-frame EEF xyz (none); new grounded datasets subtract episode-start xyz.
    proprio_grounding: str = "none"

    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0
    # Kept in serialized configs for checkpoint compatibility. Stage1 fixes it
    # to flow; the only selectable trajectory auxiliary is cumulative XYZ.
    action_loss_mode: str = "flow"
    # When enabled, supervise only action offsets that still belong to the
    # effective (possibly transition-jittered) skill assignment.
    mask_actions_after_skill_end: bool = False
    # The _align labels only: weight of the training-only wrist patch objective (the runs reuse
    # architecture.spatial_loss_weight for it), and the width in cells of its Gaussian label
    # smoothing.  The loss is divided by ln(patches), so 1.0 is a chance-level head.
    wrist_patch_align_loss_weight: float = 0.1
    wrist_patch_align_target_sigma: float = 0.7
    # LIT-style training-only readout. The final recurrent latent set alone predicts the
    # normalized grounded state reached after the last supervised action in the main chunk.
    chunk_end_state_loss_weight: float = 0.3
    chunk_end_state_dim: int = 8
    chunk_end_state_q01: list[float] | None = None
    chunk_end_state_q99: list[float] | None = None
    # The _align_norm labels only: observation.state's own q01/q99 for the xyz axes, so the goal
    # can be put on the proprio scale INSIDE the policy.  They live here rather than in a
    # preprocessing step because the evaluator injects the goal after preprocessing has run, so a
    # step would silently never see it; this way training and every eval path share one conversion.
    goal_xyz_q01: list[float] | None = None
    goal_xyz_q99: list[float] | None = None
    # Optional prefix-trajectory auxiliary: flow + weight * normalized
    # cumulative clean-action XYZ error. Flow always retains coefficient 1.
    cumulative_xyz_loss_enabled: bool = False
    cumulative_xyz_loss_weight: float = 0.5
    # Training-only skill flow objective. Arch0_skill predicts the selected
    # code's complete canonical trajectory. The *_skill_chunk probes instead
    # predict an extended current-frame action chunk. All variants reuse the
    # exact Action Expert and are absent at inference.
    skill_flow_enabled: bool = False
    skill_flow_weight: float = 1.0
    skill_flow_max_length: int = 0
    skill_flow_target: str = "canonical"
    # Fullskill interface size. Legacy Bspline uses output queries; the
    # independent planner label selects learned inputs or a proprio flow.
    bspline_tokens: int = 30
    bspline_loss_weight: float = 1.0
    # Replace the full-plan's two finger qpos with one raw gripper action.
    # Observation inputs and spatial auxiliary state statistics stay 8-D.
    bspline_gripper_action: bool = False
    # Empty preserves historical dataset contracts. DROID can select its
    # measured joint trajectory independently of the EEF spatial auxiliaries.
    bspline_trajectory: str = ""
    bspline_proprio_q01: list[float] = field(default_factory=list)
    bspline_proprio_q99: list[float] = field(default_factory=list)
    bspline_gripper_action_range: list[float] = field(default_factory=lambda: [-1.0, 1.0])
    skill_flow_state_conditioned: bool = False
    skill_flow_chunk_multiplier: int = 1
    # Optional IMLE-style mode assignment for the skill-flow architectures.
    # N mode latents are sampled from the fixed 2D square U[-1, 1]^2 and scored
    # at M shared timesteps. New runs rank on the deployed main action route;
    # ``skill_only`` preserves the original auxiliary-route assignment. The
    # best K latents condition both routes through the Action Expert AdaRMS
    # input. Disabled checkpoints allocate no modules.
    skill_flow_latent_best_of_n_enabled: bool = False
    skill_flow_latent_candidates: int = 5
    skill_flow_latent_top_k: int = 1
    skill_flow_latent_assignment_timesteps: int = 2
    # Keep the dataclass default backward-compatible with checkpoints written
    # before this field existed. The Stage-1 YAML resolver explicitly exports
    # ``main`` for new experiments.
    skill_flow_latent_ranking_route: str = "skill_only"
    skill_flow_latent_dim: int = 2
    skill_flow_latent_distribution: str = "uniform_square"
    skill_flow_latent_gain_init: float = 0.1
    # Keep the small mode-latent projection and its scalar gain in FP32 even
    # when the rest of Stage 1 uses BF16 parameters. This avoids sub-ULP AdamW
    # updates being rounded away; historical checkpoints default to BF16.
    skill_flow_latent_fp32: bool = False

    vision_backbone: str = "dino"
    dino_model_path: str = "models/dinov3-vitl16"
    dino_image_size: int = 224
    vsa_top_crop_enabled: bool = False
    vsa_top_crop_zoom: float = 1.1
    dino_lr_scale: float = 0.1
    freeze_vision_encoder: bool = False
    dino_lr: float | None = None
    # Optional endpoint-focused top-view preprocessing. The coordinates are
    # materialized per canonical skill in ``skill_focus_uv.npz`` and selected
    # with the same k -> k' transition jitter as the skill code. Color and
    # input-blur draws are shared by top and wrist cameras; crop jitter and the
    # focused transform apply only to the top view. ``partial_fov`` retains the
    # historical full-frame blur mask; ``crop`` makes a resized local view with
    # a smaller box/blur focus cue inside it.
    foveated_vision_enabled: bool = False
    foveation_randomization_enabled: bool = False
    foveation_mode: str = "partial_fov"
    foveation_crop_size: int = 128
    foveation_output_size: int = 224
    foveation_inner_box_enabled: bool = True
    foveation_inner_box_mode: str = "blur"
    foveation_inner_box_size: int = 32
    foveation_inner_box_line_width: int = 3
    foveation_shape: str = "square"
    foveation_sharp_size: int = 96
    foveation_feather: int = 20
    foveation_peripheral_mode: str = "blur"
    foveation_peripheral_blur_radius: float = 8.0
    foveation_color_enabled: bool = False
    foveation_brightness_min: float = 0.8
    foveation_brightness_max: float = 1.2
    foveation_contrast_min: float = 0.8
    foveation_contrast_max: float = 1.2
    foveation_saturation_min: float = 0.8
    foveation_saturation_max: float = 1.2
    foveation_hue_min: float = -0.15
    foveation_hue_max: float = 0.15
    foveation_crop_enabled: bool = False
    foveation_crop_offset_min_px: int = -24
    foveation_crop_offset_max_px: int = 24
    foveation_inner_box_offset_min_px: int = -4
    foveation_inner_box_offset_max_px: int = 4
    foveation_input_blur_enabled: bool = False
    foveation_input_blur_min_radius: float = 0.0
    foveation_input_blur_max_radius: float = 4.0
    # Phase-batch sampling was removed from Stage 1, but 286 of the existing
    # checkpoints saved these fields into config.json. draccus rejects unknown
    # fields, so dropping them outright made every one of those checkpoints
    # impossible to evaluate. They are retained purely so historical configs stay
    # loadable: nothing reads them and they are deliberately left unvalidated.
    phase_batch_sampling_enabled: bool = False
    phase_batch_focused_fraction: float = 0.75
    phase_batch_early_fraction: float = 0.5
    phase_batch_early_threshold: float = 0.25
    phase_batch_late_threshold: float = 0.75
    num_visual_latents_per_camera: int = 32
    visual_perceiver_width: int = 1024
    # Arch1/Arch2's fixed DINO interface and Arch3/4/5's recurrent Cond-Gemma
    # interface. Arch1/2 split tokens evenly across top/wrist; Arch3/4/5 read the
    # combined Cond stream. The legacy default keeps old configs loadable.
    visual_bottleneck_tokens: int = 4
    visual_bottleneck_width: int = 256
    visual_bottleneck_heads: int = 4
    visual_bridge_heads: int = 8
    visual_bridge_gate_init: float = 0.01
    # Arch5/6: auxiliary endpoint UV alignment from final Cond/bottleneck tokens.
    # The readout is never fed back into the action policy.
    cond_focus_uv_loss_weight: float = 1.0
    # Arch7: unnormalized, episode-grounded skill-end EEF XYZ in dataset units.
    cond_end_xyz_loss_weight: float = 1.0
    bottleneck_termination_loss_weight: float = 1.0
    bottleneck_termination_target_sigma: float = 2.0
    bottleneck_termination_positive_weight: float = 2.0
    # Optional shared-VLM termination readout; start state stays in its private reader.
    vlm_termination_enabled: bool = False
    vlm_termination_loss_weight: float = 1.0
    vlm_termination_target_sigma: float = 1.0
    vlm_termination_positive_weight: float = 2.0
    vlm_termination_post_end_steps: int = 10
    vlm_termination_proprio_conditioning: str = "none"
    vlm_termination_start_proprio: bool = False
    # Retrofit a private Term branch onto an exact frozen legacy VSA. Kept in
    # saved config so ordinary evaluation reconstructs the added branch too.
    termination_only_training: bool = False
    # Compact Term checkpoints reference the one immutable legacy VSA instead
    # of serializing its frozen tensors again. Relative to the project root.
    termination_base_checkpoint: str = ""
    termination_base_sha256: str = ""
    dual_bottleneck_layerwise: bool = False
    # Auxiliary full-skill flow shares L1..9 (middle) or L1..18 (final).
    # The action route, 9+9 conditions and two bottleneck bridges stay fixed.
    dual_fullskill_readout: str = "middle"
    # Arch9--Arch12 take the canonical skill-end EEF state (never gripper) as
    # a Cond and/or Action-Expert AdaRMS input: XYZ or XYZ + axis-angle.
    skill_end_pose_mode: str = "xyz"
    # Arch2/Arch3/Arch4/Arch5 expose their bottleneck only to this many terminal
    # Action-Expert layers. Arch1 ignores this field and retains visual access
    # at every layer.
    visual_bridge_last_n_layers: int = 1
    skill_vocab_size: int = 27
    skill_fsq_levels: list[int] = field(default_factory=lambda: [3, 3, 3])
    # Aggregate maximum retained for ISS sizing and legacy checkpoints.
    transition_jitter_pmax: int = 0
    transition_jitter_pmax_percent: float = 0.0
    transition_jitter_preserve_gripper: bool = False
    transition_jitter_early_start_pmax: int = -1
    transition_jitter_late_start_pmax: int = -1
    transition_jitter_early_end_pmax: int = -1
    transition_jitter_late_end_pmax: int = -1
    transition_jitter_distribution: str = "half_normal"

    # Which skill code conditions the action path during offline training.  The
    # predictor route loads only the learned predictor from a previous Stage-1
    # checkpoint; its frozen pi0.5 VLM base is initialized by pretrained_path.
    training_skill_source: str = "gt"
    skill_predictor_checkpoint_path: str | None = None

    # Legacy checkpoint-schema fields. New Stage1 runs never set/train these;
    # they remain readable so historical checkpoints can expose their own
    # predictor during eval. A predictor selected as training_skill_source is
    # always frozen.
    train_skill_predictor: bool = False
    skill_predictor_weight: float = 0.5
    skill_predictor_lr_scale: float = 1.0
    # Auxiliary predictor checkpoints may either keep the pi0.5 VLM frozen
    # (optionally training a named LoRA) or co-train the complete VLM.  Stage 1
    # itself still treats an attached predictor as frozen.
    skill_predictor_freeze_vlm: bool = True
    skill_predictor_train_vision_encoder: bool = False
    skill_predictor_vlm_lr_scale: float = 1.0
    skill_predictor_all_layers: bool = False
    skill_predictor_detach_vlm: bool = True
    skill_predictor_lora: bool = False
    skill_predictor_lora_targets: str = "q,k,v,o"
    skill_predictor_lora_rank: int = 8
    skill_predictor_lora_alpha: float = 16.0
    skill_predictor_lora_dropout: float = 0.0
    skill_predictor_lora_lr_scale: float = 10.0
    skill_predictor_vlm_variant: str = "gemma_2b"
    skill_predictor_image_size: int = 224
    skill_predictor_uv_coordinate_frame: str = "native_corner"
    skill_predictor_reader_tokens: int = 4
    skill_predictor_reader_depth: int = 2
    skill_predictor_reader_heads: int = 8
    skill_predictor_deadzone_frac: float = 0.0
    skill_predictor_attend_image: bool = True
    skill_predictor_attend_language: bool = True
    skill_predictor_focus_uv_enabled: bool = False
    skill_predictor_focus_uv_loss_weight: float = 0.25
    skill_predictor_end_state_mode: str = "off"  # off | xyz | full_state
    skill_predictor_end_state_dim: int = 8
    skill_predictor_end_state_loss_weight: float = 1.0
    skill_predictor_mode: str = "mode1"
    skill_predictor_mode_schema: int = 2
    # Predictor/VSA co-training adds the skill-start proprioception as a
    # zero-initialized probe condition.  Separate skill/spatial projections
    # keep XYZ losses from leaking into the discrete-skill branch.
    skill_predictor_start_proprio: bool = False
    skill_predictor_start_proprio_dim: int = 8
    tokenizer_path: str | None = None
    tokenizer_max_length: int = 200

    # Legacy checkpoint-schema fields for historical own-terminator evaluation.
    # NewTask Joint may reconstruct and train the exact Stage-1 Terminator
    # contract, while keeping its graph isolated from Predictor/VSA.
    train_terminator: bool = False
    fsq_path: str | None = None
    terminator_checkpoint_path: str | None = None
    terminator_architecture_label: str = ""
    terminator_context: str = "proprio"
    terminator_cameras: str = "top"
    terminator_arch: str = "fusion"
    terminator_vision_backbone: str = "DINO"
    terminator_freeze_vision_encoder: bool | None = None
    terminator_dino_model_path: str | None = None
    """Saved external Terminator's DINO backbone path; absent in historical checkpoints."""
    terminator_lr_scale: float = 1.0
    terminator_end_target_sigma: float = 2.0
    terminator_end_pos_weight: float = 1.0
    terminator_post_end_steps: int = 0
    terminator_termination_only: bool = True
    terminator_progress_detach_backbone: bool = False
    terminator_goal_xyz: bool = False
    terminator_goal_noise_max_m: float = 0.0
    terminator_skill_skip: bool = False
    terminator_proprio_history: bool = False
    terminator_history_length: int = 20
    terminator_history_dim: int = 128
    terminator_history_layers: int = 2
    terminator_history_heads: int = 4
    terminator_start_proprio: bool = False
    terminator_current_proprio: bool = True
    terminator_proprio_conditioning: str = "tokens"
    terminator_proprio_noise_magnitude: float = 0.0
    terminator_proprio_noise_distribution: str = "uniform"
    terminator_proprio_noise_exclude_last_n: int = 2
    terminator_proprio_noise_clamp: bool = True
    terminator_start_randomization: bool = False
    terminator_start_randomization_early_frames: int = 0
    terminator_start_randomization_late_frames: int = 0
    terminator_start_randomization_distribution: str = "half_normal"
    terminator_start_randomization_probability: float = 1.0
    terminator_start_randomization_shift_current_observation: bool = False
    terminator_agent_patch_align_weight: float = 0.0
    terminator_wrist_patch_align_weight: float = 0.0
    terminator_patch_align_target_sigma: float = 0.7
    terminator_chunk_end_pose_mode: str = "off"
    terminator_chunk_end_state_loss_weight: float = 0.3
    terminator_chunk_end_state_dim: int = 8
    terminator_chunk_end_state_horizon: int = 10

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.QUANTILES,
        }
    )
    gradient_checkpointing: bool = False
    action_expert_checkpointing: bool | int | list[int] | None = None
    skill_planner_checkpointing: bool | int | list[int] | None = None
    vlm_checkpointing: bool | int | list[int] | None = None
    vision_checkpointing: bool | int | list[int] | None = None
    # Keep the main action/vision route uncheckpointed while dropping the
    # heaviest activations from only the final N layers of the training-only
    # full-skill route.  Full ``gradient_checkpointing`` still checkpoints all
    # layers and takes precedence over this narrow memory guard.
    skill_flow_checkpoint_layers: int = 2
    # ``vsa_debug_steps`` keeps the optional first-N smoke-test behavior.
    # The schedule is based on real optimizer steps and remains correct on resume.
    vsa_debug_steps: int = 0
    vsa_debug_schedule: tuple[int, ...] = ()
    compile_model: bool = False
    compile_mode: str = "max-autotune"

    optimizer_lr: float = 2.5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0
    # Muon probe: route 2D hidden matrices to Muon (match_rms_adamw scaling, so
    # the AdamW-tuned lr/weight_decay above are reused); everything else keeps
    # AdamW. False preserves the historical single-AdamW behavior exactly.
    use_muon: bool = False
    # NewTask FT (configs/train_skillVLA/FT/VSA): warm-start an exact
    # Arch4--Arch13 checkpoint and freeze every parameter of the skill-only
    # trajectory route (motion-core Expert layers, final Expert norm, action
    # I/O, time MLP, skill broadcast, Expert-side end-pose AdaRMS). Only the
    # Cond side, the recurrent bottleneck, the visual bridge, the terminal
    # bridge Expert layers, and the auxiliary heads adapt. Skill supervision
    # is selected separately; visual skill routes can backpropagate into Cond
    # and bridges even when all Expert weights stay frozen.
    newtask_ft_enabled: bool = False
    # Standalone FT ablation: also freeze the terminal Expert transformer layers.
    # All other modules retain the default frozen-core FT contract; gradients
    # through the frozen Expert still reach the trainable visual bridge/Cond.
    newtask_ft_freeze_expert: bool = False
    # Independent pi05 planner ablation: train only the prefix/fullskill
    # transformer layers and fullskill I/O/heads. Freeze the action suffix,
    # action head, final Expert norm and shared route input projections.
    newtask_ft_train_skill_prefix_only: bool = False
    # Train only transformer layers that actually read visual bottleneck tokens
    # and the action output projection. Other Expert inputs/norm stay frozen.
    newtask_ft_train_bridge_layers_and_head: bool = False
    # Independent-planner FT: freeze the prefix/fullskill heads, but train the
    # last prefix Expert layer when it receives start vision. Thus a 9+9 model
    # trains L9--L18 with vision, or L10--L18 for _wovis. Action-only I/O trains.
    newtask_ft_freeze_skill_core: bool = False
    # NewTask FT variant: additionally train the action head and the final Expert norm. Both are
    # shared with the skill-only route, so that route is no longer frozen and the skill-flow loss
    # is computed again; its gradient reaches only those two modules (the motion core stays frozen).
    newtask_ft_unfreeze_action_head: bool = False
    # External FT checkpoint tag for the existing trainable bridge-layer +
    # final norm/action-head recipe. Preserve it on load/save; the actual
    # freeze behavior is already selected by enabled + unfreeze_action_head.
    # It adds no modules and does not change inference or checkpoint weights.
    newtask_ft_train_bridge_layers_and_head: bool = False
    # Standalone simplified FT: additionally train every Expert transformer layer on the
    # skill-flow loss while leaving the route input projections frozen. This is coupled to
    # adaptation.skill_flow_loss by the resolver rather than exposed as another YAML choice.
    newtask_ft_unfreeze_skill_layers: bool = False
    # NewTask FT baseline: freeze nothing of the action model (ordinary full fine-tuning from the
    # Stage-1 checkpoint, all Stage-1 losses). Normalization is still inherited from the checkpoint,
    # so the three variants differ ONLY in which parameters may move.
    newtask_ft_full_unfreeze: bool = False
    # Skill auxiliary supervision during FT: full-trajectory flow for action
    # models, normalized proprio MSE for Bspline plans. With freeze_expert=True,
    # it trains upstream visual inputs/bridges without unfreezing Expert/head.
    # Independent _wovis planners have no such inputs, so frozen-Expert FT
    # automatically normalizes this switch to False for them.
    # The standalone resolver defaults this switch to False.
    newtask_ft_skill_flow_loss: bool = True
    # FT-only visual supervision probe. Keep architecture/input paths and the
    # inherited loss weights intact; false skips visual losses, not Action or
    # fullskill supervision. Default true keeps old checkpoints compatible.
    newtask_ft_visual_aux_loss: bool = True
    # Jointly train a detached flow-reversal noise predictor during NewTask FT. The VSA supplies
    # frozen-per-loss Expert features and online FRS targets, but receives no DSBC gradient.
    newtask_ft_dsbc_enabled: bool = False
    # NewTask Joint FT: the Predictor supplies the quantized skill and end XYZ
    # to the VSA.  The VSA learns only from the deployed action-flow loss; the
    # frozen skill-only route supplies local-hard and STE trajectory losses to
    # the Predictor.
    newtask_joint_enabled: bool = False
    newtask_joint_gt_skill_weight: float = 1.0
    newtask_joint_gt_xyz_weight: float = 1.0
    newtask_joint_route_hard_weight: float = 1.0
    newtask_joint_route_ste_weight: float = 0.1
    newtask_joint_route_timesteps: int = 2
    newtask_joint_action_to_predictor: bool = False
    newtask_joint_xyz_to_skill: bool = False
    newtask_joint_predictor_lr_scale: float = 1.0
    # Train the warm-started Terminator in the same job. Its forward consumes
    # detached Predictor outputs from an unjittered, Terminator-only view; its
    # loss and gradient clipping are isolated from Predictor/VSA.
    newtask_joint_terminator_enabled: bool = True
    newtask_joint_terminator_weight: float = 1.0
    newtask_joint_terminator_lr_scale: float = 1.0
    scheduler_warmup_steps: int = 1_000
    scheduler_mode: str = "cosine_decay"
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    @classmethod
    def _migrate_legacy_config(cls, config: dict) -> dict:
        config = migrate_predictor_config(config)
        if config.get("skillvla_backbone", "pi05").startswith("groot_"):
            config.setdefault("groot_training_revision", "legacy_v0")
            config.setdefault("groot_fullskill_position_encoding", "legacy_none")
            config.setdefault("groot_vsa_adapter_revision", "legacy_v0")
            config.setdefault("groot_bottleneck_readout_revision", "legacy_v0")
        return config

    def __post_init__(self) -> None:
        if self.groot_optimizer_grouping not in {"legacy", "native_n17"}:
            raise ValueError("groot_optimizer_grouping must be legacy|native_n17")
        if self.groot_fullskill_position_encoding not in {"native_v1", "legacy_none"}:
            raise ValueError("groot_fullskill_position_encoding must be native_v1|legacy_none")
        if self.groot_vsa_adapter_revision not in {"memorynorm_crop_uv256_v2", "memorynorm_crop_v1", "legacy_v0"}:
            raise ValueError("groot_vsa_adapter_revision must be memorynorm_crop_uv256_v2|memorynorm_crop_v1|legacy_v0")
        if self.groot_bottleneck_readout_revision not in {"pi05_v1", "legacy_v0"}:
            raise ValueError("groot_bottleneck_readout_revision must be pi05_v1|legacy_v0")
        if self.groot_bottleneck_bridge not in {"native", "gated"}:
            raise ValueError("groot_bottleneck_bridge must be native|gated")
        if self.groot_bridge_heads < 1 or not math.isfinite(self.groot_bridge_gate_init):
            raise ValueError("GR00T bridge requires positive heads and a finite gate initializer")
        if self.groot_bottleneck_bridge == "gated" and not self.skillvla_backbone.startswith("groot_"):
            raise ValueError("The gated 97/3 bridge requires a GR00T backbone")
        if self.groot_uv_conditioning not in {"attention", "attention_ffn"}:
            raise ValueError("groot_uv_conditioning must be attention|attention_ffn")
        if self.groot_training_revision not in {"pi05_aligned_v1", "legacy_v0"}:
            raise ValueError("Unknown GR00T training revision")
        if self.skillvla_backbone.startswith("groot_") and self.groot_training_revision == "pi05_aligned_v1":
            if self.vsa_top_crop_enabled:
                raise ValueError("GR00T uses checkpoint-native image cropping; disable the extra pi0.5 Top zoom")
        renamed = migrate_predictor_config({
            "skill_predictor_mode": self.skill_predictor_mode,
            "skill_predictor_mode_schema": self.skill_predictor_mode_schema,
            "train_skill_predictor": self.train_skill_predictor,
        })
        self.skill_predictor_mode = renamed["skill_predictor_mode"]
        self.skill_predictor_mode_schema = renamed["skill_predictor_mode_schema"]
        self.skill_predictor_mode = normalize_predictor_mode(self.skill_predictor_mode)
        if self.skill_predictor_uv_coordinate_frame not in {"native_corner", "letterbox_edge"}:
            raise ValueError("Unknown skill_predictor_uv_coordinate_frame.")
        # draccus parses CLI values as YAML, where a bare `off` becomes the boolean False ("False").
        if str(self.skill_predictor_end_state_mode).strip().lower() in {"off", "false"}:
            self.skill_predictor_end_state_mode = "off"
        if self.train_skill_predictor or self.training_skill_source == "predictor":
            validate_predictor_mode(
                self.skill_predictor_mode,
                "uv" if self.skill_predictor_focus_uv_enabled else self.skill_predictor_end_state_mode,
                self.skill_predictor_start_proprio,
            )
        if self.newtask_joint_enabled:
            raise ValueError("The retained crop-based Predictors support standalone PT/FT and external evaluation, not Joint co-training.")
        self.architecture_label = str(self.architecture_label).strip().lower()
        if self.attention_backend is not None:
            self.attention_backend = str(self.attention_backend).strip().lower()
            if self.attention_backend not in {"eager", "sdpa"}:
                raise ValueError("attention_backend must be eager|sdpa.")
            self.cond_attention_backend = self.attention_backend
        self.cond_attention_backend = str(self.cond_attention_backend).strip().lower()
        if self.cond_attention_backend not in {"eager", "sdpa"}:
            raise ValueError("cond_attention_backend must be eager|sdpa.")
        if (
            self.cond_attention_backend == "sdpa"
            and self.architecture != LAYERWISE_COND_BOTTLENECK_ARCHITECTURE
        ):
            raise ValueError("cond_attention_backend=sdpa requires layerwise_cond_bottleneck.")
        if self.architecture_label.endswith("_dgd"):
            self.architecture_label = self.architecture_label[:-4] + "_dGD"
        self.skill_flow_target = str(self.skill_flow_target).strip().lower()
        self.skill_flow_latent_distribution = str(
            self.skill_flow_latent_distribution
        ).strip().lower()
        if self.skill_flow_checkpoint_layers < 0:
            raise ValueError("skill_flow_checkpoint_layers must be non-negative.")
        from lerobot.utils.gradient_checkpointing import COMPONENTS, validate_selection
        for component in COMPONENTS:
            validate_selection(getattr(self, component + "_checkpointing"))
        self.skill_flow_latent_ranking_route = str(
            self.skill_flow_latent_ranking_route
        ).strip().lower().replace("-", "_")
        self.foveation_shape = str(self.foveation_shape).strip().lower()
        self.foveation_mode = str(self.foveation_mode).strip().lower()
        self.foveation_peripheral_mode = str(self.foveation_peripheral_mode).strip().lower()
        self.foveation_inner_box_mode = str(
            self.foveation_inner_box_mode
        ).strip().lower()
        self.proprio_grounding = (
            str(self.proprio_grounding or "none").strip().lower().replace("-", "_")
        )
        self.conditioning_route = normalize_conditioning_route(self.conditioning_route)
        self.vsa_debug_schedule = tuple(int(step) for step in self.vsa_debug_schedule)
        super().__post_init__()
        if self.dtype not in {"float32", "bfloat16"}:
            raise ValueError(f"dtype must be float32 or bfloat16, got {self.dtype!r}.")
        if self.proprio_grounding not in {"none", "episode_start_xyz"}:
            raise ValueError(
                "proprio_grounding must be none|episode_start_xyz, "
                f"got {self.proprio_grounding!r}."
            )
        if self.action_expert_variant != "gemma_300m":
            raise ValueError(
                "Stage 1 fixes the 18-layer expert to gemma_300m; got "
                f"action_expert_variant={self.action_expert_variant!r}."
            )
        if self.uses_pi05_vlm_vision:
            self.cond_encoder_variant = "gemma_2b"
            self.vision_backbone = "pi05vlm"
        if self.architecture_label not in SUPPORTED_ARCHITECTURE_LABELS:
            raise ValueError(
                "architecture_label must be arch0|arch0_skill|arch0_skill_chunk|"
                "arch1|arch1_skill|arch1_skill_chunk|"
                "arch2|arch2_skill|arch2_skill_chunk|"
                "arch3|arch3_skill|arch3_skill_chunk|"
                "arch4|arch4_skill|arch4_skill_chunk|"
                "arch5|arch5_skill|arch5_skill_chunk|"
                "arch6|arch6_skill|arch6_skill_chunk|"
                "arch7|arch7_skill|arch7_skill_chunk|"
                "arch8_1|arch8_1_skill|arch8_1_skill_chunk|"
                "arch8_2|arch8_2_skill|arch8_2_skill_chunk|"
                "arch9_1|arch9_1_skill|arch9_1_skill_chunk|"
                "arch9_2|arch9_2_skill|arch9_2_skill_chunk|"
                "arch10_1|arch10_1_skill|arch10_1_skill_chunk|"
                "arch10_2|arch10_2_skill|arch10_2_skill_chunk|"
                "arch11_1|arch11_1_skill|arch11_1_skill_chunk|"
                "arch11_2|arch11_2_skill|arch11_2_skill_chunk|"
                "arch12_1|arch12_1_skill|arch12_1_skill_chunk|"
                "arch12_2|arch12_2_skill|arch12_2_skill_chunk|"
                "arch13|arch13_skill|arch13_skill_chunk|"
                "arch14|arch14_skill|arch14_skill_chunk|"
                "arch15|arch15_skill|arch15_skill_chunk|"
                "arch16|arch16_skill|arch16_skill_chunk|"
                "arch16_align|arch16_align_skill|arch16_align_skill_chunk|"
                "arch17|arch17_skill|arch17_skill_chunk|"
                "arch17_align|arch17_align_skill|arch17_align_skill_chunk|"
                "arch18|arch18_skill|arch18_skill_chunk|"
                "arch18_align|arch18_align_skill|arch18_align_skill_chunk|"
                "arch18_align_norm|arch18_align_norm_skill|arch18_align_norm_skill_chunk|"
                "arch19|arch19_skill|arch19_skill_chunk|"
                "arch20|arch20_skill|arch20_skill_chunk|"
                "wristonly_1|wristonly_2|both_1|both_2|both_3|both_4|both_5|fullskill_1|fullskill_2|"
                "wristonly_lit_1|wristonly_lit_2|wristonly_lit_3|wristonly_lit_4|wristonly_lit_5|"
                "both_lit_1|both_lit_2|both_lit_3|both_lit_4|both_lit_4_dedicated|both_lit_5|both_lit_6|both_lit_7, "
                f"got {self.architecture_label!r}."
            )
        is_lit = self.architecture_label in LIT_CHUNK_END_POSE_ARCH_LABELS
        is_wristonly = self.architecture_label.startswith(("wristonly_",))
        is_both = self.architecture_label.startswith(("both_", "fullskill_")) or self.uses_top_uv_goal
        is_dedicated_align = self.architecture_label in {
            "wristonly_2", "both_2", "both_3", "both_4", "both_lit_7", "both_lit_4_dedicated", "fullskill_1", "fullskill_2", *START_VISION_ARCH_LABELS
        } or self.uses_motion_window
        is_skill_only_patch_align = self.architecture_label in {
            "wristonly_1", "wristonly_2", "both_1", "both_2"
        }
        is_arch1 = self.architecture_label == "arch1" or self.architecture_label.startswith("arch1_")
        is_arch2 = is_arch2_label(self.architecture_label)
        is_arch3 = self.architecture_label.startswith("arch3")
        is_arch4 = self.architecture_label.startswith("arch4")
        is_arch5 = self.architecture_label.startswith("arch5")
        is_arch6 = self.architecture_label.startswith("arch6")
        is_arch7 = self.architecture_label.startswith("arch7")
        is_arch8_1 = self.architecture_label.startswith("arch8_1")
        is_arch8_2 = self.architecture_label.startswith("arch8_2")
        is_arch9_1 = self.architecture_label.startswith("arch9_1")
        is_arch9_2 = self.architecture_label.startswith("arch9_2")
        is_arch10_1 = self.architecture_label.startswith("arch10_1")
        is_arch10_2 = self.architecture_label.startswith("arch10_2")
        is_arch11_1 = self.architecture_label.startswith("arch11_1")
        is_arch11_2 = self.architecture_label.startswith("arch11_2")
        is_arch12_1 = self.architecture_label.startswith("arch12_1")
        is_arch12_2 = self.architecture_label.startswith("arch12_2")
        is_arch18 = self.architecture_label.startswith("arch18")
        is_arch17 = self.architecture_label.startswith("arch17")
        is_arch16 = self.architecture_label.startswith("arch16")
        is_skill_delta = (
            self.architecture_label.startswith(SKILL_START_CONDITIONED_ARCH_PREFIXES)
            or self.architecture_label in LIT_START_END_GOAL_ARCH_LABELS
        )  # the skill-start conditioned family
        # An _align label IS its base architecture everywhere except the revision and the model
        # class, so it keeps is_arch16/17/18 True and only the two chains below branch on it.
        is_align = self.architecture_label.startswith(WRIST_PATCH_ALIGN_ARCH_PREFIXES)
        if self.architecture_label == "fullskill_2":
            # This is a loss ablation, not a shared-100-token architecture.
            self.wrist_patch_align_loss_weight = 0.0
        is_goal_norm = self.architecture_label.startswith(WRIST_GOAL_NORMALIZED_ARCH_PREFIXES)
        if is_goal_norm:
            bounds = {"goal_xyz_q01": self.goal_xyz_q01, "goal_xyz_q99": self.goal_xyz_q99}
            for name, value in bounds.items():
                if value is None or len(value) < 3:
                    raise ValueError(
                        f"{self.architecture_label} puts the goal on the proprio scale, so it "
                        f"needs observation.state's {name} for at least the three xyz axes; got "
                        f"{value!r}."
                    )
                if not all(math.isfinite(float(entry)) for entry in value[:3]):
                    raise ValueError(f"{name} must be finite, got {value[:3]!r}.")
            if any(
                float(q99) <= float(q01)
                for q01, q99 in zip(self.goal_xyz_q01[:3], self.goal_xyz_q99[:3])
            ):
                raise ValueError(
                    "goal_xyz_q99 must exceed goal_xyz_q01 on every xyz axis, got "
                    f"{self.goal_xyz_q01[:3]!r} / {self.goal_xyz_q99[:3]!r}."
                )
        if is_lit:
            if self.chunk_end_state_dim != 8:
                raise ValueError(
                    f"{self.architecture_label} fixes chunk_end_state_dim=8, got "
                    f"{self.chunk_end_state_dim}."
                )
            if (
                not math.isfinite(self.chunk_end_state_loss_weight)
                or self.chunk_end_state_loss_weight <= 0
            ):
                raise ValueError("chunk_end_state_loss_weight must be finite and positive.")
            bounds = {
                "chunk_end_state_q01": self.chunk_end_state_q01,
                "chunk_end_state_q99": self.chunk_end_state_q99,
            }
            for name, value in bounds.items():
                if value is None or len(value) != self.chunk_end_state_dim:
                    raise ValueError(
                        f"{self.architecture_label} requires {name} with exactly "
                        f"{self.chunk_end_state_dim} values; got {value!r}."
                    )
                if not all(math.isfinite(float(entry)) for entry in value):
                    raise ValueError(f"{name} must be finite, got {value!r}.")
            if any(
                float(q99) <= float(q01)
                for q01, q99 in zip(
                    self.chunk_end_state_q01, self.chunk_end_state_q99, strict=True
                )
            ):
                raise ValueError(
                    "chunk_end_state_q99 must exceed chunk_end_state_q01 on every axis."
                )
        is_arch20 = self.architecture_label.startswith("arch20")
        is_arch19 = self.architecture_label.startswith("arch19")
        is_arch15 = self.architecture_label.startswith("arch15")
        # "is_arch14" = the Expert-side goal family (Arch14 and its Arch15/Arch19 extensions).
        is_arch14 = self.architecture_label.startswith(EXPERT_END_POSE_XYZ_COND_UV_ARCH_PREFIXES)
        # Everything Arch13 requires (XYZ into Cond, bottleneck UV head, agent view) holds for Arch14.
        is_arch13 = self.architecture_label.startswith(XYZ_COND_UV_ARCH_PREFIXES)
        is_arch9 = is_arch9_1 or is_arch9_2
        is_arch10 = is_arch10_1 or is_arch10_2
        is_arch11 = is_arch11_1 or is_arch11_2
        is_arch12 = is_arch12_1 or is_arch12_2
        is_wrist_end_pose = (
            is_arch9 or is_arch10 or is_arch11 or is_arch12
            or is_skill_delta or is_skill_only_patch_align or is_lit
        )
        is_arch8 = is_arch8_1 or is_arch8_2
        is_layerwise = is_arch3 or is_arch4 or is_arch5 or is_arch6 or is_arch7 or is_arch8 or is_wrist_end_pose or is_arch13
        is_visual_bottleneck = is_arch1 or is_arch2
        if self.newtask_ft_train_skill_prefix_only:
            if (
                not self.newtask_ft_enabled or not self.uses_independent_skill_planner
                or self.skillvla_backbone != "pi05" or self.newtask_joint_enabled
                or self.newtask_ft_freeze_expert or self.newtask_ft_freeze_skill_core
                or self.newtask_ft_train_bridge_layers_and_head
                or self.newtask_ft_unfreeze_skill_layers or self.newtask_ft_full_unfreeze
                or self.newtask_ft_unfreeze_action_head
            ):
                raise ValueError("newtask_ft_train_skill_prefix_only requires standalone pi05 independent-planner FT with the action head frozen and no other Expert freezing modes.")
        if self.newtask_ft_train_bridge_layers_and_head:
            if (
                not self.newtask_ft_enabled or self.newtask_joint_enabled
                or self.newtask_ft_freeze_expert or self.newtask_ft_freeze_skill_core
                or self.newtask_ft_unfreeze_skill_layers or self.newtask_ft_full_unfreeze
            ):
                raise ValueError("newtask_ft_train_bridge_layers_and_head requires standalone FT without conflicting Expert freezing modes.")
            self.newtask_ft_unfreeze_action_head = True
            if self.newtask_ft_skill_flow_loss and self.architecture_label in UV_BSPLINE_SKILL_WOVIS_LABELS:
                logging.getLogger(__name__).warning(
                    "%s: fullskill loss disabled: visual-layer/head FT leaves the nonvisual fullskill route frozen.",
                    self.architecture_label,
                )
                self.newtask_ft_skill_flow_loss = False
        if self.newtask_ft_freeze_skill_core:
            if (
                not self.newtask_ft_enabled or not self.uses_independent_skill_planner
                or self.newtask_ft_freeze_expert or self.newtask_ft_unfreeze_skill_layers
                or self.newtask_ft_full_unfreeze or self.newtask_joint_enabled
            ):
                raise ValueError("newtask_ft_freeze_skill_core requires standalone independent-planner FT without other Expert unfreezing modes.")
            if not self.newtask_ft_unfreeze_action_head:
                raise ValueError("newtask_ft_freeze_skill_core requires newtask_ft_unfreeze_action_head.")
            if self.newtask_ft_skill_flow_loss and self.architecture_label in UV_BSPLINE_SKILL_WOVIS_LABELS:
                logging.getLogger(__name__).warning(
                    "%s: fullskill loss disabled: frozen skill core has no visual input.", self.architecture_label,
                )
                self.newtask_ft_skill_flow_loss = False
        if self.newtask_ft_freeze_expert:
            if not self.newtask_ft_enabled:
                raise ValueError("newtask_ft_freeze_expert requires newtask_ft_enabled.")
            if (
                self.newtask_ft_unfreeze_action_head
                or self.newtask_ft_unfreeze_skill_layers
                or self.newtask_ft_full_unfreeze
                or self.newtask_joint_enabled
            ):
                raise ValueError(
                    "newtask_ft_freeze_expert is standalone-only and cannot be combined "
                    "with Expert/head unfreezing or Joint FT."
                )
            if (
                self.newtask_ft_skill_flow_loss
                and self.architecture_label in UV_BSPLINE_SKILL_WOVIS_LABELS
            ):
                # Also normalize direct policy overrides and resumed configs,
                # not just runs created by the FT YAML resolver. Dataset and
                # policy loss-selection rules both read this effective value.
                logging.getLogger(__name__).warning(
                    "%s: newtask_ft_skill_flow_loss=true -> false automatically: "
                    "the fullskill route has no visual input or trainable "
                    "parameters with newtask_ft_freeze_expert=true.",
                    self.architecture_label,
                )
                self.newtask_ft_skill_flow_loss = False
        if self.newtask_ft_unfreeze_action_head and not self.newtask_ft_enabled:
            raise ValueError("newtask_ft_unfreeze_action_head requires newtask_ft_enabled.")
        if self.newtask_ft_unfreeze_skill_layers and not self.newtask_ft_enabled:
            raise ValueError("newtask_ft_unfreeze_skill_layers requires newtask_ft_enabled.")
        if self.newtask_ft_unfreeze_skill_layers and not self.newtask_ft_unfreeze_action_head:
            raise ValueError(
                "newtask_ft_unfreeze_skill_layers requires newtask_ft_unfreeze_action_head."
            )
        if self.newtask_ft_full_unfreeze and not self.newtask_ft_enabled:
            raise ValueError("newtask_ft_full_unfreeze requires newtask_ft_enabled.")
        if self.newtask_ft_full_unfreeze and self.newtask_ft_unfreeze_action_head:
            raise ValueError(
                "newtask_ft_full_unfreeze already trains the action head; set only one of the two."
            )
        if self.newtask_ft_dsbc_enabled and not self.newtask_ft_enabled:
            raise ValueError("newtask_ft_dsbc_enabled requires newtask_ft_enabled.")
        if self.newtask_joint_enabled:
            if not self.newtask_ft_enabled:
                raise ValueError("newtask_joint_enabled requires newtask_ft_enabled.")
            if self.newtask_ft_dsbc_enabled:
                raise ValueError("NewTask Joint does not support DSBC.")
            if (
                self.newtask_ft_unfreeze_action_head
                or self.newtask_ft_unfreeze_skill_layers
                or self.newtask_ft_full_unfreeze
            ):
                raise ValueError(
                    "NewTask Joint requires the complete skill-only route and action head "
                    "to remain frozen."
                )
            if not self.train_skill_predictor:
                raise ValueError("NewTask Joint requires train_skill_predictor=true.")
            if not str(self.skill_predictor_checkpoint_path or "").strip():
                raise ValueError(
                    "NewTask Joint requires skill_predictor_checkpoint_path."
                )
            if self.skill_predictor_end_state_mode != "xyz":
                raise ValueError(
                    "NewTask Joint requires skill_predictor_end_state_mode='xyz'."
                )
            if not self.skill_predictor_start_proprio:
                raise ValueError(
                    "NewTask Joint requires skill_predictor_start_proprio=true."
                )
            if self.skill_predictor_lora:
                raise ValueError("NewTask Joint does not use Predictor LoRA.")
            if not self.skill_flow_enabled or not (
                self.skill_flow_target == "canonical"
                or (self.uses_motion_window and self.skill_flow_target == "residual_window")
            ):
                raise ValueError(
                    "NewTask Joint routing requires canonical targets or a Direct/Residual 4H window."
                )
            if self.skill_flow_latent_best_of_n_enabled:
                raise ValueError("NewTask Joint does not support latent Best-of-N.")
            weights = (
                self.newtask_joint_gt_skill_weight,
                self.newtask_joint_gt_xyz_weight,
                self.newtask_joint_route_hard_weight,
                self.newtask_joint_route_ste_weight,
            )
            if any(not math.isfinite(value) or value < 0.0 for value in weights):
                raise ValueError("NewTask Joint loss weights must be finite and non-negative.")
            if self.newtask_joint_route_timesteps <= 0:
                raise ValueError("newtask_joint_route_timesteps must be positive.")
            if self.newtask_joint_predictor_lr_scale <= 0.0:
                raise ValueError("newtask_joint_predictor_lr_scale must be positive.")
            if self.skill_predictor_start_proprio_dim <= 0:
                raise ValueError("skill_predictor_start_proprio_dim must be positive.")
            if self.newtask_joint_terminator_enabled:
                if self.terminator_post_end_steps < 0:
                    raise ValueError("Joint Terminator post_end_steps must be non-negative.")
                if not self.train_terminator:
                    raise ValueError(
                        "Joint Terminator co-training requires train_terminator=true."
                    )
                if not str(self.terminator_checkpoint_path or "").strip():
                    raise ValueError(
                        "Joint Terminator co-training requires terminator_checkpoint_path."
                    )
                if not self.terminator_termination_only:
                    raise ValueError(
                        "The first Joint Terminator implementation supports termination-only "
                        "checkpoints; progress supervision needs a separate unjittered target contract."
                    )
                if self.terminator_proprio_history:
                    raise ValueError("Joint Terminator does not support proprio-history checkpoints.")
                if self.terminator_start_randomization_shift_current_observation:
                    raise ValueError(
                        "Joint Terminator requires start-anchor-only randomization; shifting the "
                        "shared current observation would alter the Predictor/VSA sample."
                    )
                if (
                    self.terminator_agent_patch_align_weight > 0.0
                    or self.terminator_wrist_patch_align_weight > 0.0
                    or self.terminator_chunk_end_pose_mode != "off"
                ):
                    raise ValueError(
                        "Joint Terminator currently supports the isolated termination objective only."
                    )
                if (
                    not math.isfinite(self.newtask_joint_terminator_weight)
                    or self.newtask_joint_terminator_weight < 0.0
                ):
                    raise ValueError(
                        "newtask_joint_terminator_weight must be finite and non-negative."
                    )
                if self.newtask_joint_terminator_lr_scale <= 0.0:
                    raise ValueError(
                        "newtask_joint_terminator_lr_scale must be positive."
                    )
        if self.newtask_ft_enabled:
            if not (is_layerwise and not is_arch3):
                raise ValueError(
                    "newtask_ft_enabled supports only Arch4--Arch20, whose "
                    "skill-only route exits before the visual bridge layers; got "
                    f"{self.architecture_label!r}."
                )
            if self.training_skill_source != "gt":
                raise ValueError(
                    "newtask_ft_enabled requires training_skill_source=gt."
                )
            if self.use_muon:
                raise ValueError("newtask_ft_enabled does not support use_muon.")
            if self.skill_flow_latent_best_of_n_enabled:
                raise ValueError(
                    "newtask_ft_enabled does not support latent Best-of-N "
                    "checkpoints: their mode selection needs the skill-flow target."
                )
        expected_architecture = (
            LAYERWISE_COND_BOTTLENECK_ARCHITECTURE
            if is_layerwise
            else (
                FIXED_VISUAL_BOTTLENECK_ARCHITECTURE
                if is_visual_bottleneck
                else COND_GEMMA_ARCHITECTURE
            )
        )
        if self.uses_vanila_expert:
            expected_revisions = (
                VANILA_REVISIONS[self.architecture_label],
                VANILA_LEGACY_REVISIONS.get(self.architecture_label, VANILA_REVISIONS[self.architecture_label]),
            )
        elif self.uses_bspline_plan:
            expected_revisions = (
                BSPLINE_REVISIONS[self.architecture_label],
                BSPLINE_LEGACY_REVISIONS.get(
                    self.architecture_label, BSPLINE_REVISIONS[self.architecture_label]
                ),
                PI05_VLM_WOVIS_LEGACY_REVISIONS.get(
                    self.architecture_label, BSPLINE_REVISIONS[self.architecture_label]
                ),
            )
        elif self.uses_direct_action:
            expected_revisions = (DIRECT_PATCH_REVISION,)
        elif self.architecture_label in RESIDUAL_PATCH_ARCH_LABELS:
            expected_revisions = (RESIDUAL_PATCH_REVISION,)
        elif self.architecture_label == "fullskill_1":
            expected_revisions = (FULLSKILL_1_REVISION,)
        elif self.architecture_label == "fullskill_2":
            expected_revisions = (FULLSKILL_2_REVISION,)
        elif self.architecture_label in FULLSKILL_VIS_REVISIONS:
            expected_revisions = (
                FULLSKILL_VIS_REVISIONS[self.architecture_label],
                FULLSKILL_VIS_LEGACY_REVISIONS.get(self.architecture_label, FULLSKILL_VIS_REVISIONS[self.architecture_label]),
                FULLSKILL_VIS_SPLIT_REVISIONS.get(self.architecture_label, FULLSKILL_VIS_REVISIONS[self.architecture_label]),
            )
        elif self.architecture_label == "both_3":
            expected_revisions = (
                LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,
            )
        elif self.architecture_label == "both_5":
            expected_revisions = (
                LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,
            )
        elif self.architecture_label == "both_4":
            expected_revisions = (
                LAYERWISE_COND_BOTTLENECK_BOTH_GOAL_FREE_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,
            )
        elif self.architecture_label == "both_lit_7":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_7_REVISION,)
        elif self.architecture_label == "both_lit_4_dedicated":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_DEDICATED_REVISION,)
        elif self.architecture_label == "both_lit_6":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_6_REVISION,)
        elif self.architecture_label == "both_lit_5":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_5_REVISION,)
        elif self.architecture_label == "wristonly_lit_5":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_5_REVISION,)
        elif self.architecture_label == "both_lit_4":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_REVISION,)
        elif self.architecture_label == "wristonly_lit_4":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_4_REVISION,)
        elif self.architecture_label == "both_lit_1":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_1_REVISION,)
        elif self.architecture_label == "wristonly_lit_1":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_1_REVISION,)
        elif self.architecture_label == "both_lit_2":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_2_REVISION,)
        elif self.architecture_label == "wristonly_lit_2":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_2_REVISION,)
        elif self.architecture_label == "both_lit_3":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_LIT_3_REVISION,)
        elif self.architecture_label == "wristonly_lit_3":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_LIT_3_REVISION,)
        elif self.architecture_label == "both_2":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,)
        elif self.architecture_label == "wristonly_2":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,)
        elif self.architecture_label == "both_1":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_ALIGN_REVISION,)
        elif self.architecture_label == "wristonly_1":
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_ALIGN_REVISION,)
        elif is_arch20:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_REVISION,)
        elif is_arch19:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_SKILL_DELTA_REVISION,)
        elif is_arch18 and is_goal_norm:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_NORM_REVISION,)
        elif is_arch18 and is_align:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,)
        elif is_arch17 and is_align:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_ALIGN_REVISION,)
        elif is_arch16 and is_align:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_ALIGN_REVISION,)
        elif is_arch18:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_REVISION,)
        elif is_arch17:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_REVISION,)
        elif is_arch16:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_REVISION,)
        elif is_arch15:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_END_POSE_REVISION,)
        elif is_arch14:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_EXPERT_END_POSE_REVISION,)
        elif is_arch13:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_REVISION,)
        elif is_arch12_2:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_TERMINATION_REVISION,)
        elif is_arch12_1:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_REVISION,)
        elif is_arch11_2:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_TERMINATION_REVISION,)
        elif is_arch11_1:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_REVISION,)
        elif is_arch10_2:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_COND_TERMINATION_REVISION,)
        elif is_arch10_1:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_REVISION,)
        elif is_arch9_2:
            expected_revisions = (
                LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_TERMINATION_REVISION,
                LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_COND_TERMINATION_REVISION,
            )
        elif is_arch9_1:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_REVISION,)
        elif is_arch8_2:
            expected_revisions = (
                LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_TERMINATION_REVISION,
                LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_COND_TERMINATION_REVISION,
            )
        elif is_arch8_1:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_REVISION,)
        elif is_arch7:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_LATENT_XYZ_REVISION,)
        elif is_arch6:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_LATENT_UV_REVISION,)
        elif is_arch5:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_UV_REVISION,)
        elif is_arch4:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_CORE_EXIT_REVISION,)
        elif is_arch3:
            expected_revisions = (LAYERWISE_COND_BOTTLENECK_REVISION,)
        elif is_arch2:
            expected_revisions = (LATE_VISUAL_BOTTLENECK_REVISION,)
        elif is_arch1:
            expected_revisions = (FIXED_VISUAL_BOTTLENECK_REVISION,)
        else:
            expected_revisions = (COND_GEMMA_ARCHITECTURE_REVISION,)
        expected_vision_mode = (
            LAYERWISE_COND_BOTTLENECK_CROSS_ATTENTION
            if is_layerwise
            else (
                FIXED_BOTTLENECK_CROSS_ATTENTION
                if is_visual_bottleneck
                else INTERLEAVED_CROSS_ATTENTION
            )
        )
        if self.architecture != expected_architecture:
            family_name = (
                "fixed visual bottleneck"
                if is_visual_bottleneck
                else "Cond-Gemma"
            )
            raise ValueError(
                f"{self.architecture_label} requires architecture="
                f"{expected_architecture!r} ({family_name}); got "
                f"{self.architecture!r}."
            )
        if self.architecture_revision not in expected_revisions:
            raise ValueError(
                f"{self.architecture_label} requires architecture_revision="
                f"{'|'.join(expected_revisions)!r}; got {self.architecture_revision!r}."
            )
        if (not is_visual_bottleneck) and not self.uses_pi05_vlm_vision and (
            self.cond_encoder_variant != self.action_expert_variant
        ):
            raise ValueError(
                "Arch0/Arch3/Arch4/Arch5 require matching 18-layer cond/expert variants; got "
                f"{self.cond_encoder_variant!r} and {self.action_expert_variant!r}."
            )
        if self.conditioning_route != "state_cond":
            raise ValueError(
                "The retained Stage1 contract fixes conditioning_route='state_cond'; "
                f"got {self.conditioning_route!r}."
            )
        if self.vision_conditioning_mode != expected_vision_mode:
            raise ValueError(
                f"{self.architecture_label} requires vision_conditioning_mode="
                f"{expected_vision_mode!r}; got "
                f"{self.vision_conditioning_mode!r}."
            )
        if is_visual_bottleneck or is_layerwise:
            if (
                int(self.visual_bottleneck_tokens) <= 0
                or (
                    is_visual_bottleneck
                    and int(self.visual_bottleneck_tokens) % 2 != 0
                )
            ):
                raise ValueError(
                    "visual_bottleneck_tokens must be positive (and even for "
                    "Arch1/Arch2 so top and wrist receive equal query counts); "
                    f"got {self.visual_bottleneck_tokens}."
                )
            if (is_dedicated_align or is_lit) and int(self.visual_bottleneck_tokens) != 100:
                raise ValueError(
                    f"{self.architecture_label} fixes visual_bottleneck_tokens=100; "
                    f"got {self.visual_bottleneck_tokens}."
                )
            fixed_interface = {
                "visual_bottleneck_width": (self.visual_bottleneck_width, 256),
                "visual_bottleneck_heads": (self.visual_bottleneck_heads, 4),
                "visual_bridge_heads": (self.visual_bridge_heads, 8),
                "visual_bridge_gate_init": (self.visual_bridge_gate_init, 0.01),
            }
            changed = {
                name: actual
                for name, (actual, expected) in fixed_interface.items()
                if actual != expected
            }
            if changed:
                raise ValueError(
                    "Arch1/Arch2/Arch3/Arch4/Arch5 fix the non-token bottleneck geometry; "
                    "got overrides "
                    f"{changed}."
                )
        if not 1 <= int(self.visual_bridge_last_n_layers) <= 18:
            raise ValueError(
                "visual_bridge_last_n_layers must be within [1, 18], got "
                f"{self.visual_bridge_last_n_layers}."
            )
        if self.architecture_label in FULLSKILL_VIS_ARCH_LABELS:
            if int(self.visual_bridge_last_n_layers) > 17:
                raise ValueError("Fullskill visual models require visual_bridge_last_n_layers within [1, 17].")
            if (self.architecture_label in FULLSKILL_VIS_LEGACY_REVISIONS
                and int(self.visual_bridge_last_n_layers) != 1
                and self.architecture_revision != FULLSKILL_VIS_SPLIT_REVISIONS[self.architecture_label]):
                raise ValueError("Legacy Fullskill visual revisions fix the 17+1 split; other splits require the split_v3 revision.")
            if self.skill_flow_latent_best_of_n_enabled or self.newtask_joint_enabled:
                raise ValueError("Fullskill visual models currently support ordinary PT/standalone FT, not latent Best-of-N or Joint routing.")
        if self.bspline_trajectory not in {'', 'eef_pose', 'eef_pose_gripper_action', 'joint_proprio'}:
            raise ValueError('Unsupported bspline_trajectory')
        if self.bspline_trajectory:
            joint = self.bspline_trajectory == 'joint_proprio'
            if (not self.uses_bspline_plan or self.bimanual_spatial_auxiliary
                    or self.chunk_end_state_dim != 6
                    or self.skill_plan_state_dim != (8 if joint else 7)
                    or self.bspline_gripper_action != (self.bspline_trajectory == 'eef_pose_gripper_action')):
                raise ValueError('DROID Bspline trajectory disagrees with plan/spatial dimensions')
            if self.bspline_trajectory in {'joint_proprio', 'eef_pose'}:
                for key in ('bspline_proprio_q01', 'bspline_proprio_q99'):
                    values = getattr(self, key)
                    if len(values) != 8 or not all(math.isfinite(v) for v in values):
                        raise ValueError('Joint Bspline requires finite measured 8D proprio quantiles')
                if any(hi < lo for lo, hi in zip(self.bspline_proprio_q01, self.bspline_proprio_q99)):
                    raise ValueError('Joint Bspline proprio quantiles must be ordered')
        if self.bspline_gripper_action and (
            not self.uses_bspline_plan or self.bimanual_spatial_auxiliary
            or self.chunk_end_state_dim not in (6, 8) or self.skill_plan_state_dim != 7
        ):
            raise ValueError("bspline_gripper_action requires a 7D LIBERO plan and 8D proprio statistics.")
        if (len(self.bspline_gripper_action_range) != 2
                or not all(math.isfinite(v) for v in self.bspline_gripper_action_range)
                or self.bspline_gripper_action_range[0] >= self.bspline_gripper_action_range[1]):
            raise ValueError('bspline_gripper_action_range must contain increasing finite bounds')
        if self.uses_bspline_plan:
            if self.uses_dual_bottleneck and int(self.visual_bridge_last_n_layers) != 9:
                raise ValueError("Dual bottleneck requires a 9+9 Expert split (visual_bridge_last_n_layers=9).")
            if not 1 <= int(self.visual_bridge_last_n_layers) <= 17:
                raise ValueError("Fullskill Bspline requires visual_bridge_last_n_layers within [1, 17].")
            if (self.architecture_revision == BSPLINE_LEGACY_REVISIONS.get(self.architecture_label)
                and int(self.visual_bridge_last_n_layers) != 9):
                raise ValueError("Legacy Bspline v1 checkpoints fix the 9-9 split; use v2 for other splits.")
            if self.newtask_joint_enabled or self.skill_flow_latent_best_of_n_enabled or self.newtask_ft_dsbc_enabled:
                raise ValueError("Fullskill Bspline supports PT/standalone FT only, without Joint, Best-of-N, or DSBC.")
            if self.bspline_tokens < 2 or not math.isfinite(self.bspline_loss_weight) or self.bspline_loss_weight <= 0:
                raise ValueError("Bspline tokens must be >=2 and loss weight must be finite and positive.")
            if self.skill_plan_state_dim <= 0:
                raise ValueError("skill_plan_state_dim must be positive.")
            if (not self.bspline_gripper_action and self.bspline_trajectory not in {'joint_proprio', 'eef_pose'}
                    and self.chunk_end_state_dim != self.skill_plan_state_dim):
                raise ValueError(
                    "Fullskill Bspline requires chunk_end_state_dim to match "
                    f"skill_plan_state_dim ({self.skill_plan_state_dim}), got "
                    f"{self.chunk_end_state_dim}."
                )
            for name in ("chunk_end_state_q01", "chunk_end_state_q99"):
                values = getattr(self, name)
                if (values is None or len(values) != self.chunk_end_state_dim
                        or not all(math.isfinite(v) for v in values)):
                    raise ValueError(
                        "Fullskill Bspline requires finite "
                        f"{self.chunk_end_state_dim}D {name} statistics."
                    )
            if not self.skill_image_keys:
                raise ValueError("skill_image_keys must contain at least one camera.")
            if self.bimanual_spatial_auxiliary:
                if len(self.skill_image_keys) != 3:
                    raise ValueError(
                        "ABC bimanual spatial auxiliary requires ordered top/left/right cameras."
                    )
                for name in ("bimanual_goal_xyz_q01", "bimanual_goal_xyz_q99"):
                    values = getattr(self, name)
                    if values is None or len(values) != 6 or not all(math.isfinite(v) for v in values):
                        raise ValueError(f"Bimanual spatial auxiliary requires finite 6D {name}.")
                if any(
                    hi <= lo for lo, hi in zip(
                        self.bimanual_goal_xyz_q01,
                        self.bimanual_goal_xyz_q99,
                        strict=True,
                    )
                ):
                    raise ValueError("bimanual_goal_xyz_q99 must exceed q01 on every axis.")
        if self.uses_vanila_expert:
            expected_bridge_layers = vanila_bridge_layers(self.architecture_label)
            if self.visual_bridge_last_n_layers != expected_bridge_layers:
                raise ValueError(f"{self.architecture_label} fixes visual_bridge_last_n_layers={expected_bridge_layers}.")
            if self.newtask_joint_enabled or self.skill_flow_latent_best_of_n_enabled or self.newtask_ft_dsbc_enabled:
                raise ValueError("Vanila has no full-skill route; Joint, Best-of-N and DSBC are unsupported.")
            for name in ("chunk_end_state_q01", "chunk_end_state_q99"):
                values = getattr(self, name)
                if values is None or len(values) != 8 or not all(math.isfinite(v) for v in values):
                    raise ValueError(f"Vanila requires finite 8D {name} statistics for its XYZ auxiliary.")
        if not self.uses_vanila_expert and (is_arch4 or is_arch5 or is_arch6 or is_arch7 or is_arch8 or is_wrist_end_pose or is_arch13) and int(self.visual_bridge_last_n_layers) == 18:
            raise ValueError(
                "Arch4--Arch13 require visual_bridge_last_n_layers <= 17 so the "
                "skill-only motion core contains at least one Expert layer."
            )
        if not math.isfinite(self.cond_focus_uv_loss_weight) or self.cond_focus_uv_loss_weight <= 0:
            raise ValueError("cond_focus_uv_loss_weight must be finite and positive.")
        if not (is_arch5 or is_arch6 or is_arch13) and self.cond_focus_uv_loss_weight != 1.0:
            raise ValueError("cond_focus_uv_loss_weight is configurable only for Arch5/Arch6/Arch13.")
        if not math.isfinite(self.cond_end_xyz_loss_weight) or self.cond_end_xyz_loss_weight <= 0:
            raise ValueError("cond_end_xyz_loss_weight must be finite and positive.")
        if not (is_arch7 or is_arch8) and self.cond_end_xyz_loss_weight != 1.0:
            raise ValueError("cond_end_xyz_loss_weight is configurable only for Arch7/Arch8.")
        if (is_arch8 or is_arch13 or is_both) and self.foveated_vision_enabled:
            raise ValueError(
                "Arch8/Arch13/Both require original uncropped agent view: "
                "foveated_vision_enabled=false."
            )
        if self.skill_end_pose_mode not in {"xyz", "pose"}:
            raise ValueError("skill_end_pose_mode must be xyz|pose.")
        if not (is_wrist_end_pose or is_arch14) and self.skill_end_pose_mode != "xyz":
            raise ValueError("skill_end_pose_mode is configurable only for Arch9--Arch12 and Arch14/Arch15.")
        if (is_skill_delta or is_arch19) and self.skill_end_pose_mode != "xyz":
            # A rotation difference is not the component-wise difference of two axis-angles.
            raise ValueError("Arch16--Arch19 condition on skill start/end translations: skill_end_pose_mode must be xyz.")
        if is_skill_only_patch_align and self.skill_end_pose_mode != "xyz":
            raise ValueError("WristOnly/Both condition on raw skill-end XYZ: skill_end_pose_mode must be xyz.")
        if is_wrist_end_pose and self.foveated_vision_enabled:
            raise ValueError("Arch9--Arch12 are wrist-only: foveated_vision_enabled must be false.")
        for name, value, allow_zero in (
            ("bottleneck_termination_loss_weight", self.bottleneck_termination_loss_weight, False),
            ("bottleneck_termination_target_sigma", self.bottleneck_termination_target_sigma, True),
            ("bottleneck_termination_positive_weight", self.bottleneck_termination_positive_weight, False),
        ):
            if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
                raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}.")
        if not (is_arch8_2 or is_arch9_2 or is_arch10_2 or is_arch11_2 or is_arch12_2) and (
            self.bottleneck_termination_loss_weight != 1.0
            or self.bottleneck_termination_target_sigma != 2.0
            or self.bottleneck_termination_positive_weight != 2.0
        ):
            raise ValueError("termination settings are configurable only for Arch8_2/Arch9_2/Arch10_2/Arch11_2/Arch12_2.")
        if not (is_arch2 or is_layerwise) and int(self.visual_bridge_last_n_layers) != 1:
            raise ValueError(
                "visual_bridge_last_n_layers is an Arch2/Arch3/Arch4/Arch5 setting; "
                "Arch0/Arch1 must leave it at the compatibility default 1."
            )
        if not self.uses_pi05_vlm_vision and self.vision_backbone != "dino":
            raise ValueError("Stage 1 requires the DINO vision path; vision_backbone must be 'dino'.")
        if self.dino_image_size <= 0:
            raise ValueError("dino_image_size must be positive.")
        if not math.isfinite(self.vsa_top_crop_zoom) or self.vsa_top_crop_zoom < 1:
            raise ValueError("vsa_top_crop_zoom must be finite and >= 1.")
        if self.vsa_top_crop_enabled and (
            not self.uses_dual_bottleneck or self.dual_uses_start_proprio or self.bimanual_spatial_auxiliary
            or self.newtask_joint_enabled or self.foveated_vision_enabled
            or self.foveation_randomization_enabled
        ):
            raise ValueError("VSA Top crop requires a current-frame dual bottleneck without other camera transforms or Joint FT.")
        if self.dino_lr_scale <= 0.0:
            raise ValueError("dino_lr_scale must be positive.")
        if self.dino_lr is not None and self.dino_lr <= 0.0:
            raise ValueError("dino_lr must be positive when set.")
        if self.freeze_vision_encoder and self.dino_lr is not None:
            raise ValueError("dino_lr cannot be set when freeze_vision_encoder=True.")
        if self.foveation_shape not in {"square", "circle"}:
            raise ValueError(
                "foveation_shape must be square|circle, got "
                f"{self.foveation_shape!r}."
            )
        if self.foveation_mode not in {"partial_fov", "crop"}:
            raise ValueError(
                "foveation_mode must be partial_fov|crop, got "
                f"{self.foveation_mode!r}."
            )
        if self.foveation_crop_size <= 0 or self.foveation_output_size <= 0:
            raise ValueError(
                "foveation_crop_size and foveation_output_size must be positive."
            )
        if self.foveation_inner_box_mode not in {"box", "blur"}:
            raise ValueError(
                "foveation_inner_box_mode must be box|blur, got "
                f"{self.foveation_inner_box_mode!r}."
            )
        if (
            self.foveation_inner_box_size <= 0
            or self.foveation_inner_box_line_width <= 0
        ):
            raise ValueError(
                "foveation inner-box size and line width must be positive."
            )
        if self.foveation_inner_box_size > self.foveation_crop_size:
            raise ValueError(
                "foveation_inner_box_size cannot exceed foveation_crop_size."
            )
        if self.foveation_sharp_size <= 0:
            raise ValueError("foveation_sharp_size must be positive.")
        if self.foveation_feather < 0:
            raise ValueError("foveation_feather must be non-negative.")
        if self.foveation_peripheral_mode not in {"blur", "black"}:
            raise ValueError("foveation_peripheral_mode must be blur|black.")
        if self.foveation_mode == "crop" and self.foveation_peripheral_mode == "black":
            raise ValueError("foveation_peripheral_mode=black requires partial_fov.")
        if self.foveation_peripheral_blur_radius < 0:
            raise ValueError(
                "foveation_peripheral_blur_radius must be non-negative."
            )
        for name, low, high, minimum, maximum in (
            (
                "brightness",
                self.foveation_brightness_min,
                self.foveation_brightness_max,
                0.0,
                None,
            ),
            (
                "contrast",
                self.foveation_contrast_min,
                self.foveation_contrast_max,
                0.0,
                None,
            ),
            (
                "saturation",
                self.foveation_saturation_min,
                self.foveation_saturation_max,
                0.0,
                None,
            ),
            (
                "hue",
                self.foveation_hue_min,
                self.foveation_hue_max,
                -0.5,
                0.5,
            ),
            (
                "input_blur_radius",
                self.foveation_input_blur_min_radius,
                self.foveation_input_blur_max_radius,
                0.0,
                None,
            ),
        ):
            if not math.isfinite(low) or not math.isfinite(high) or low > high:
                raise ValueError(
                    f"foveation_{name} range must be finite and ordered, got "
                    f"[{low}, {high}]."
                )
            if low < minimum or (maximum is not None and high > maximum):
                suffix = (
                    f">= {minimum}"
                    if maximum is None
                    else f"within [{minimum}, {maximum}]"
                )
                raise ValueError(f"foveation_{name} values must be {suffix}.")
        if self.foveation_crop_offset_min_px > self.foveation_crop_offset_max_px:
            raise ValueError(
                "foveation crop-offset range must be ordered, got "
                f"[{self.foveation_crop_offset_min_px}, "
                f"{self.foveation_crop_offset_max_px}]."
            )
        if (
            self.foveation_inner_box_offset_min_px
            > self.foveation_inner_box_offset_max_px
        ):
            raise ValueError(
                "foveation inner-box offset range must be ordered, got "
                f"[{self.foveation_inner_box_offset_min_px}, "
                f"{self.foveation_inner_box_offset_max_px}]."
            )
        if self.vsa_debug_steps < 0:
            raise ValueError("vsa_debug_steps must be non-negative.")
        if any(step <= 0 for step in self.vsa_debug_schedule):
            raise ValueError("vsa_debug_schedule entries must be positive optimizer steps.")
        if tuple(sorted(set(self.vsa_debug_schedule))) != self.vsa_debug_schedule:
            raise ValueError("vsa_debug_schedule must be sorted and contain no duplicates.")
        if self.scheduler_mode not in {"cosine_decay", "warmup_constant"}:
            raise ValueError(
                "scheduler_mode must be 'cosine_decay' or 'warmup_constant', got "
                f"{self.scheduler_mode!r}."
            )
        if self.scheduler_warmup_steps < 0:
            raise ValueError("scheduler_warmup_steps must be non-negative.")
        if self.scheduler_decay_steps <= 0:
            raise ValueError("scheduler_decay_steps must be positive.")
        if not self.skill_fsq_levels or any(level <= 1 for level in self.skill_fsq_levels):
            raise ValueError(f"skill_fsq_levels must all be greater than one, got {self.skill_fsq_levels}.")
        expected_vocab = math.prod(self.skill_fsq_levels)
        if self.skill_vocab_size != expected_vocab:
            raise ValueError(
                f"skill_vocab_size={self.skill_vocab_size} does not match "
                f"prod(skill_fsq_levels)={expected_vocab}."
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError("n_action_steps cannot exceed chunk_size.")
        if self.uses_motion_window:
            if self.visual_bottleneck_tokens != 100:
                raise ValueError("Window patch requires 100 bottleneck queries.")
            if (not self.skill_flow_enabled or self.skill_flow_target != "residual_window"
                or self.skill_flow_max_length != 4 * self.chunk_size
                or not self.skill_flow_state_conditioned or self.training_skill_source != "gt"):
                raise ValueError("Window patch requires GT skill and a state-conditioned 4H residual_window.")
            if self.skill_flow_latent_best_of_n_enabled or self.newtask_ft_dsbc_enabled:
                raise ValueError("Window patch does not support latent Best-of-N or DSBC.")
        if min(self.max_state_dim, self.max_action_dim, self.num_inference_steps) <= 0:
            raise ValueError("State/action dimensions and num_inference_steps must be positive.")
        if self.model_type == "skill_expert" and self.action_loss_mode != "flow":
            raise ValueError(
                "Stage1 action_loss_mode is fixed to 'flow'; configure only "
                "cumulative_xyz_loss_enabled and cumulative_xyz_loss_weight."
            )
        if not math.isfinite(self.cumulative_xyz_loss_weight) or self.cumulative_xyz_loss_weight <= 0:
            raise ValueError("cumulative_xyz_loss_weight must be finite and positive.")
        if not math.isfinite(self.skill_flow_weight) or self.skill_flow_weight <= 0:
            raise ValueError("skill_flow_weight must be finite and positive.")
        if self.skill_flow_max_length < 0:
            raise ValueError("skill_flow_max_length must be non-negative.")
        if self.skill_flow_target not in {"canonical", "extended_chunk", "residual_window"}:
            raise ValueError(
                "skill_flow_target must be canonical|extended_chunk, got "
                f"{self.skill_flow_target!r}."
            )
        if self.skill_flow_chunk_multiplier <= 0:
            raise ValueError("skill_flow_chunk_multiplier must be positive.")
        if self.skill_flow_latent_candidates <= 0:
            raise ValueError("skill_flow_latent_candidates must be positive.")
        if not 1 <= self.skill_flow_latent_top_k <= self.skill_flow_latent_candidates:
            raise ValueError(
                "skill_flow_latent_top_k must be within [1, candidates], got "
                f"{self.skill_flow_latent_top_k} for "
                f"{self.skill_flow_latent_candidates} candidates."
            )
        if self.skill_flow_latent_assignment_timesteps <= 0:
            raise ValueError(
                "skill_flow_latent_assignment_timesteps must be positive."
            )
        if self.skill_flow_latent_ranking_route not in {"main", "skill_only"}:
            raise ValueError(
                "skill_flow_latent_ranking_route must be main|skill_only, got "
                f"{self.skill_flow_latent_ranking_route!r}."
            )
        if self.skill_flow_latent_dim != 2:
            raise ValueError(
                "The Stage-1 mode latent is fixed to two dimensions; got "
                f"skill_flow_latent_dim={self.skill_flow_latent_dim}."
            )
        if self.skill_flow_latent_distribution != "uniform_square":
            raise ValueError(
                "skill_flow_latent_distribution is fixed to 'uniform_square', got "
                f"{self.skill_flow_latent_distribution!r}."
            )
        if (
            not math.isfinite(self.skill_flow_latent_gain_init)
            or self.skill_flow_latent_gain_init <= 0
        ):
            raise ValueError("skill_flow_latent_gain_init must be finite and positive.")
        if self.skill_flow_latent_best_of_n_enabled:
            # Stage 2 disables the training-only skill-flow auxiliary while
            # retaining the Stage-1 mode-latent projection as part of its
            # frozen action prior.
            if not self.skill_flow_enabled and self.model_type != "skill_vla_stage2":
                raise ValueError(
                    "latent Best-of-N requires skill_flow_enabled."
                )
            if self.architecture_label not in {
                "arch0_skill",
                "arch0_skill_chunk",
                "arch1_skill",
                "arch1_skill_chunk",
                "arch2_skill",
                "arch2_skill_chunk",
                "arch3_skill",
                "arch3_skill_chunk",
                "arch4_skill",
                "arch4_skill_chunk",
                "arch5_skill",
                "arch5_skill_chunk",
                "arch6_skill",
                "arch6_skill_chunk",
                "arch7_skill",
                "arch7_skill_chunk",
                "arch8_1_skill",
                "arch8_1_skill_chunk",
                "arch8_2_skill",
                "arch8_2_skill_chunk",
                "arch9_1_skill",
                "arch9_1_skill_chunk",
                "arch9_2_skill",
                "arch9_2_skill_chunk",
                "arch10_1_skill",
                "arch10_1_skill_chunk",
                "arch10_2_skill",
                "arch10_2_skill_chunk",
                "arch11_1_skill",
                "arch11_1_skill_chunk",
                "arch11_2_skill",
                "arch11_2_skill_chunk",
                "arch12_1_skill",
                "arch12_1_skill_chunk",
                "arch12_2_skill",
                "arch12_2_skill_chunk",
                "arch13_skill",
                "arch13_skill_chunk",
                "arch14_skill",
                "arch14_skill_chunk",
                "arch15_skill",
                "arch15_skill_chunk",
                "arch16_skill",
                "arch16_skill_chunk",
                "arch16_align_skill",
                "arch16_align_skill_chunk",
                "arch17_skill",
                "arch17_skill_chunk",
                "arch17_align_skill",
                "arch17_align_skill_chunk",
                "arch18_skill",
                "arch18_skill_chunk",
                "arch18_align_skill",
                "arch18_align_skill_chunk",
                "arch18_align_norm_skill",
                "arch18_align_norm_skill_chunk",
                "arch19_skill",
                "arch19_skill_chunk",
                "arch20_skill",
                "arch20_skill_chunk",
            }:
                raise ValueError(
                    "latent Best-of-N is supported only by *_skill and "
                    "*_skill_chunk modes; got "
                    f"{self.architecture_label!r}."
                )
        elif self.skill_flow_latent_fp32:
            raise ValueError(
                "skill_flow_latent_fp32 requires latent Best-of-N to be enabled."
            )
        if self.skill_flow_enabled:
            supported_skill_flow = {
                "wristonly_lit_1": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_1_REVISION,
                    "canonical",
                    False,
                ),
                "both_lit_1": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_1_REVISION,
                    "canonical",
                    False,
                ),
                "wristonly_lit_2": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_2_REVISION,
                    "canonical",
                    False,
                ),
                "both_lit_2": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_2_REVISION,
                    "canonical",
                    False,
                ),
                "wristonly_lit_3": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_3_REVISION,
                    "canonical",
                    False,
                ),
                "both_lit_3": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_3_REVISION,
                    "canonical",
                    False,
                ),
                "wristonly_lit_4": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_4_REVISION,
                    "canonical",
                    False,
                ),
                "both_lit_4": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_REVISION,
                    "canonical",
                    False,
                ),
                "wristonly_lit_5": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_LIT_5_REVISION,
                    "canonical",
                    False,
                ),
                "both_lit_5": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_5_REVISION,
                    "canonical",
                    False,
                ),
                "both_lit_6": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_6_REVISION,
                    "canonical",
                    False,
                ),
                "both_lit_7": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_7_REVISION,
                    "canonical",
                    False,
                ),
                "both_lit_4_dedicated": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_LIT_4_DEDICATED_REVISION,
                    "canonical",
                    False,
                ),
                "wristonly_1": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "wristonly_2": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "both_1": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "both_2": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_ONLY_DEDICATED_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "both_3": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "fullskill_1": (FULLSKILL_1_REVISION, "canonical", False),
                "fullskill_2": (FULLSKILL_2_REVISION, "canonical", False),
                **{label: (revision, "canonical", False) for label, revision in FULLSKILL_VIS_REVISIONS.items()},
                "both_5": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "both_4": (
                    LAYERWISE_COND_BOTTLENECK_BOTH_GOAL_FREE_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_DEDICATED_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "arch0_skill": (
                    COND_GEMMA_ARCHITECTURE_REVISION,
                    "canonical",
                    False,
                ),
                "arch0_skill_chunk": (
                    COND_GEMMA_ARCHITECTURE_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch1_skill": (
                    FIXED_VISUAL_BOTTLENECK_REVISION,
                    "canonical",
                    False,
                ),
                "arch1_skill_chunk": (
                    FIXED_VISUAL_BOTTLENECK_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch2_skill": (
                    LATE_VISUAL_BOTTLENECK_REVISION,
                    "canonical",
                    False,
                ),
                "arch2_skill_chunk": (
                    LATE_VISUAL_BOTTLENECK_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch3_skill": (
                    LAYERWISE_COND_BOTTLENECK_REVISION,
                    "canonical",
                    False,
                ),
                "arch3_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch4_skill": (
                    LAYERWISE_COND_BOTTLENECK_CORE_EXIT_REVISION,
                    "canonical",
                    False,
                ),
                "arch4_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_CORE_EXIT_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch5_skill": (
                    LAYERWISE_COND_BOTTLENECK_UV_REVISION,
                    "canonical",
                    False,
                ),
                "arch5_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_UV_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch6_skill": (
                    LAYERWISE_COND_BOTTLENECK_LATENT_UV_REVISION,
                    "canonical",
                    False,
                ),
                "arch6_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_LATENT_UV_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch7_skill": (
                    LAYERWISE_COND_BOTTLENECK_LATENT_XYZ_REVISION,
                    "canonical",
                    False,
                ),
                "arch7_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_LATENT_XYZ_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch8_1_skill": (
                    LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_REVISION,
                    "canonical",
                    False,
                ),
                "arch8_1_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch8_2_skill": (
                    LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_TERMINATION_REVISION,
                    "canonical",
                    False,
                ),
                "arch8_2_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_UV_COND_XYZ_TERMINATION_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch9_1_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_REVISION,
                    "canonical",
                    False,
                ),
                "arch9_1_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch9_2_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_TERMINATION_REVISION,
                    "canonical",
                    False,
                ),
                "arch9_2_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_SKILL_END_POSE_TERMINATION_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch10_1_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_REVISION,
                    "canonical",
                    False,
                ),
                "arch10_1_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch10_2_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_COND_TERMINATION_REVISION,
                    "canonical",
                    False,
                ),
                "arch10_2_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_END_POSE_COND_TERMINATION_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch11_1_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_REVISION,
                    "canonical",
                    False,
                ),
                "arch11_1_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch11_2_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_TERMINATION_REVISION,
                    "canonical",
                    False,
                ),
                "arch11_2_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_END_POSE_TERMINATION_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch12_1_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_REVISION,
                    "canonical",
                    False,
                ),
                "arch12_1_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch12_2_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_TERMINATION_REVISION,
                    "canonical",
                    False,
                ),
                "arch12_2_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_COND_SKILL_END_POSE_EXPERT_SKILL_TERMINATION_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch13_skill": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_REVISION,
                    "canonical",
                    False,
                ),
                "arch13_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch14_skill": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_EXPERT_END_POSE_REVISION,
                    "canonical",
                    False,
                ),
                "arch14_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_COND_UV_EXPERT_END_POSE_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch15_skill": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_END_POSE_REVISION,
                    "canonical",
                    False,
                ),
                "arch15_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_END_POSE_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch16_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_REVISION,
                    "canonical",
                    False,
                ),
                "arch16_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch16_align_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "arch16_align_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_ALIGN_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch17_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_REVISION,
                    "canonical",
                    False,
                ),
                "arch17_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch17_align_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "arch17_align_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_DELTA_BRIDGE_PROPRIO_ALIGN_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch18_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_REVISION,
                    "canonical",
                    False,
                ),
                "arch18_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch18_align_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,
                    "canonical",
                    False,
                ),
                "arch18_align_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch18_align_norm_skill": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_NORM_REVISION,
                    "canonical",
                    False,
                ),
                "arch18_align_norm_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_WRIST_EXPERT_SKILL_START_END_BRIDGE_PROPRIO_ALIGN_NORM_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch19_skill": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_SKILL_DELTA_REVISION,
                    "canonical",
                    False,
                ),
                "arch19_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_EXPERT_SKILL_DELTA_REVISION,
                    "extended_chunk",
                    False,
                ),
                "arch20_skill": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_REVISION,
                    "canonical",
                    False,
                ),
                "arch20_skill_chunk": (
                    LAYERWISE_COND_BOTTLENECK_XYZ_SKILL_COND_UV_REVISION,
                    "extended_chunk",
                    False,
                ),
            }
            supported_skill_flow.update({
                label: (RESIDUAL_PATCH_REVISION, "residual_window", True)
                for label in RESIDUAL_PATCH_ARCH_LABELS
            })
            supported_skill_flow.update({
                label: (DIRECT_PATCH_REVISION, "residual_window", True)
                for label in DIRECT_PATCH_ARCH_LABELS
            })
            expected = supported_skill_flow.get(self.architecture_label)
            # Arch8_2/9_2 v1 used bottleneck-token termination readout while
            # v2 reads final Cond hidden. Both revisions share the same skill
            # flow contract so historical checkpoints remain valid. Fullskill
            # visual V1/V2 also share the canonical/state-free target contract;
            # revision membership was already validated above.
            if expected is not None and (
                is_arch8_2 or is_arch9_2 or self.architecture_label in FULLSKILL_VIS_ARCH_LABELS
            ):
                expected = (self.architecture_revision, expected[1], expected[2])
            actual = (
                self.architecture_revision,
                self.skill_flow_target,
                self.skill_flow_state_conditioned,
            )
            if not (
                self.architecture == expected_architecture
                and self.conditioning_route == "state_cond"
                and expected == actual
            ):
                raise ValueError(
                    "skill_flow_enabled requires one of "
                    "arch0_skill|arch0_skill_chunk|arch1_skill|"
                    "arch1_skill_chunk|arch2_skill|arch2_skill_chunk|"
                    "arch3_skill|arch3_skill_chunk|arch4_skill|"
                    "arch4_skill_chunk|arch5_skill|arch5_skill_chunk|"
                    "arch6_skill|arch6_skill_chunk|arch7_skill|"
                    "arch7_skill_chunk|Arch8--Arch13 *_skill/*_skill_chunk with its "
                    f"fixed target/state contract; got label={self.architecture_label!r}, "
                    f"revision={self.architecture_revision!r}, "
                    f"target={self.skill_flow_target!r}, "
                    f"state_conditioned={self.skill_flow_state_conditioned}."
                )
            if self.skill_flow_max_length <= 0:
                raise ValueError(
                    "Skill-flow architectures require a positive skill_flow_max_length."
                )
            if (
                self.skill_flow_target == "canonical"
                and self.training_skill_source != "gt"
            ):
                raise ValueError(
                    "Canonical *_skill modes currently require "
                    "training_skill_source='gt'."
                )
            if (
                self.skill_flow_target == "extended_chunk"
                and self.skill_flow_max_length
                != self.chunk_size * self.skill_flow_chunk_multiplier
            ):
                raise ValueError(
                    "Extended skill-flow length must equal chunk_size * "
                    "skill_flow_chunk_multiplier, got "
                    f"{self.skill_flow_max_length} != {self.chunk_size} * "
                    f"{self.skill_flow_chunk_multiplier}."
                )
        if self.model_type == "skill_expert":
            expected_skill_flow = self.architecture_label not in {
                *BSPLINE_ARCH_LABELS, *VANILA_LABELS,
                "arch0",
                "arch1",
                "arch2",
                "arch3",
                "arch4",
                "arch5",
                "arch6",
                "arch7",
                "arch8_1",
                "arch8_2",
                "arch9_1",
                "arch9_2",
                "arch10_1",
                "arch10_2",
                "arch11_1",
                "arch11_2",
                "arch12_1",
                "arch12_2",
                "arch13",
                "arch14",
                "arch15",
                "arch16",
                "arch17",
                "arch18",
                "arch16_align",
                "arch17_align",
                "arch18_align",
                "arch18_align_norm",
                "arch19",
                "arch20",
            }
            if self.skill_flow_enabled != expected_skill_flow:
                raise ValueError(
                    f"{self.architecture_label} requires "
                    f"skill_flow_enabled={expected_skill_flow}."
                )
        if self.transition_jitter_pmax < 0:
            raise ValueError("transition_jitter_pmax must be non-negative.")
        if not 0.0 <= self.transition_jitter_pmax_percent <= 100.0:
            raise ValueError("transition_jitter_pmax_percent must be in [0, 100].")
        if self.transition_jitter_pmax > 0 and self.transition_jitter_pmax_percent > 0.0:
            raise ValueError(
                "transition_jitter_pmax and transition_jitter_pmax_percent are mutually exclusive."
            )
        directional_jitter = (
            self.transition_jitter_early_start_pmax,
            self.transition_jitter_late_start_pmax,
            self.transition_jitter_early_end_pmax,
            self.transition_jitter_late_end_pmax,
        )
        if any(value < -1 for value in directional_jitter):
            raise ValueError(
                "transition jitter directional pmax values must be -1 (legacy "
                f"fallback) or non-negative, got {directional_jitter}."
            )
        resolved_jitter = tuple(
            self.transition_jitter_pmax if value < 0 else value
            for value in directional_jitter
        )
        if max(resolved_jitter) > self.transition_jitter_pmax:
            raise ValueError(
                "transition_jitter_pmax must cover every directional window: "
                f"storage={self.transition_jitter_pmax}, directional={resolved_jitter}."
            )
        if self.transition_jitter_distribution not in {"half_normal", "uniform"}:
            raise ValueError(
                "transition_jitter_distribution must be 'half_normal' or 'uniform', got "
                f"{self.transition_jitter_distribution!r}."
            )
        if self.training_skill_source not in {"gt", "predictor"}:
            raise ValueError(
                "training_skill_source must be 'gt' or 'predictor', got "
                f"{self.training_skill_source!r}."
            )
        predictor_source = self.skill_predictor_checkpoint_path or getattr(
            self, "stage1_checkpoint_path", None
        )
        if self.training_skill_source == "predictor" and not str(
            predictor_source or ""
        ).strip():
            raise ValueError(
                "training_skill_source='predictor' requires "
                "skill_predictor_checkpoint_path."
            )
        if self.uses_skill_predictor:
            if self.skill_predictor_train_vision_encoder and (
                not self.skill_predictor_freeze_vlm or self.skill_predictor_detach_vlm
            ):
                raise ValueError(
                    "Vision-only Predictor adaptation requires skill_predictor_freeze_vlm=True "
                    "and skill_predictor_detach_vlm=False."
                )
            if not self.skill_predictor_freeze_vlm and self.skill_predictor_lora:
                raise ValueError(
                    "skill_predictor_lora must be False when the complete predictor VLM "
                    "is co-trained."
                )
            if self.skill_predictor_lora and self.skill_predictor_detach_vlm:
                raise ValueError(
                    "skill_predictor_detach_vlm must be False when skill_predictor_lora=True "
                    "so predictor gradients can reach the skill adapter."
                )
            if (
                self.skill_predictor_freeze_vlm
                and not self.skill_predictor_lora
                and not self.skill_predictor_train_vision_encoder
                and not self.skill_predictor_detach_vlm
            ):
                raise ValueError(
                    "skill_predictor_detach_vlm=False requires skill_predictor_lora=True; "
                    "set skill_predictor_freeze_vlm=False for full VLM co-training."
                )
            if not self.skill_predictor_freeze_vlm and self.skill_predictor_detach_vlm:
                raise ValueError(
                    "skill_predictor_detach_vlm must be False when the complete VLM is co-trained."
                )
            if self.skill_predictor_vlm_variant != "gemma_2b":
                raise ValueError("The pi0.5 base predictor VLM must use gemma_2b.")
            if self.skill_predictor_lora:
                if not str(self.skill_predictor_lora_targets).strip():
                    raise ValueError("skill_predictor_lora_targets cannot be empty.")
                if self.skill_predictor_lora_rank <= 0:
                    raise ValueError("skill_predictor_lora_rank must be positive.")
                if self.skill_predictor_lora_alpha <= 0.0:
                    raise ValueError("skill_predictor_lora_alpha must be positive.")
                if self.skill_predictor_lora_dropout < 0.0:
                    raise ValueError("skill_predictor_lora_dropout must be non-negative.")
            if min(
                self.skill_predictor_image_size,
                self.skill_predictor_reader_tokens,
                self.skill_predictor_reader_depth,
                self.skill_predictor_reader_heads,
                self.tokenizer_max_length,
            ) <= 0:
                raise ValueError("Skill predictor image, reader, and tokenizer sizes must be positive.")
            if self.skill_predictor_deadzone_frac < 0.0:
                raise ValueError("skill_predictor_deadzone_frac must be non-negative.")
            if self.skill_predictor_vlm_lr_scale <= 0.0:
                raise ValueError("skill_predictor_vlm_lr_scale must be positive.")
            if self.skill_predictor_focus_uv_loss_weight < 0.0:
                raise ValueError(
                    "skill_predictor_focus_uv_loss_weight must be non-negative."
                )
            if self.skill_predictor_end_state_mode not in {"off", "xyz", "full_state"}:
                raise ValueError("skill_predictor_end_state_mode must be off|xyz|full_state.")
            if self.skill_predictor_focus_uv_enabled and self.skill_predictor_end_state_mode != "off":
                raise ValueError("The skill predictor cannot train UV and end-state heads together.")
            if self.skill_predictor_end_state_dim < 3:
                raise ValueError("skill_predictor_end_state_dim must be at least 3.")
            if not math.isfinite(self.skill_predictor_end_state_loss_weight) or self.skill_predictor_end_state_loss_weight < 0:
                raise ValueError("skill_predictor_end_state_loss_weight must be finite and non-negative.")
            if not (self.skill_predictor_attend_image or self.skill_predictor_attend_language):
                raise ValueError("Skill predictor must attend image and/or language tokens.")
        if self.train_terminator:
            if not str(self.fsq_path or "").strip():
                raise ValueError("Historical own terminator requires fsq_path.")
        if self.uses_detached_termination_bottleneck:
            self.vlm_termination_enabled = True
        if self.vlm_termination_start_proprio and (
            not self.uses_detached_termination_bottleneck
            or self.bimanual_spatial_auxiliary
            or (self.bspline_gripper_action and self.bspline_trajectory != 'eef_pose_gripper_action')
        ):
            raise ValueError("Termination start proprio requires the 8D, non-gripper-action termbn_detach model")
        if self.termination_only_training:
            if self.skillvla_backbone != "pi05" or not self.uses_dual_bottleneck or not self.dual_omits_current_expert_proprio:
                raise ValueError("Termination-only retrofit requires a pi05 nonproprio dual-bottleneck VSA.")
            if self.newtask_joint_enabled or self.newtask_ft_dsbc_enabled or self.train_terminator:
                raise ValueError("Termination-only retrofit cannot train external/joint auxiliaries.")
            if self.vlm_termination_loss_weight <= 0:
                raise ValueError("Termination-only retrofit requires a positive termination loss weight.")
        if self.termination_base_checkpoint and not self.termination_only_training:
            raise ValueError("A compact termination base requires termination_only_training=true.")
        if self.vlm_termination_enabled:
            if self.vlm_termination_proprio_conditioning not in {"none", "adaln"}:
                raise ValueError("vlm_termination_proprio_conditioning must be none|adaln")
            if self.vlm_termination_proprio_conditioning != "none" and not self.skillvla_backbone.startswith("groot_"):
                raise ValueError("Private termination proprio AdaLN is only supported for GR00T")
            if not self.uses_dual_bottleneck or self.dual_uses_start_proprio:
                raise ValueError("VLM termination requires a dual bottleneck without skill-start proprio.")
            if self.newtask_joint_enabled:
                raise ValueError("Shared-VLM termination requires standalone VSA training.")
            if self.bimanual_spatial_auxiliary and not self.uses_detached_termination_bottleneck:
                raise ValueError("ABC integrated termination requires the termbn_detach architecture.")
            if self.training_skill_source != "gt" or self.skill_flow_latent_best_of_n_enabled:
                raise ValueError("VLM termination requires GT transition-selected skills and one action-flow candidate.")
            for name in ("loss_weight", "target_sigma", "positive_weight"):
                value = getattr(self, "vlm_termination_" + name)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"vlm_termination_{name} must be finite and non-negative.")
            if self.vlm_termination_post_end_steps < 0:
                raise ValueError("vlm_termination_post_end_steps must be non-negative.")
        if self.dual_fullskill_readout not in {"middle", "final"}:
            raise ValueError("dual_fullskill_readout must be middle|final.")
        if self.dual_fullskill_readout == "final" and (
            not self.uses_dual_bottleneck or self.dual_uses_start_proprio
        ):
            raise ValueError("Final full-skill readout requires a dual bottleneck without start proprio.")
        if self.dual_bottleneck_layerwise and (
            not self.uses_dual_bottleneck or self.dual_uses_start_proprio
            or self.architecture_label.endswith("_last")
        ):
            raise ValueError("Layerwise dual bottlenecks require the full 9+9 bridge without start proprio.")

    def validate_features(self) -> None:
        if self.input_features is None:
            self.input_features = {}
        if self.output_features is None:
            self.output_features = {}
        if OBS_STATE not in self.input_features:
            self.input_features[OBS_STATE] = PolicyFeature(
                type=FeatureType.STATE, shape=(self.max_state_dim,)
            )
        if ACTION not in self.output_features:
            self.output_features[ACTION] = PolicyFeature(
                type=FeatureType.ACTION, shape=(self.max_action_dim,)
            )

    @property
    def normalizes_goal_xyz(self) -> bool:
        """Whether the skill goal xyz is put on observation.state's quantile scale (_align_norm)."""
        return self.architecture_label.startswith(WRIST_GOAL_NORMALIZED_ARCH_PREFIXES)

    @property
    def uses_bspline_plan(self) -> bool:
        return self.architecture_label in BSPLINE_ARCH_LABELS

    @property
    def uses_vanila_expert(self) -> bool:
        return self.architecture_label in VANILA_LABELS

    @property
    def uses_dual_bottleneck(self) -> bool:
        return self.architecture_label in DUAL_BOTTLENECK_NAMES

    @property
    def dual_omits_current_expert_proprio(self) -> bool:
        return self.architecture_label in (
            DUAL_BOTTLENECK_NOPROPRIO_LABEL, DUAL_BOTTLENECK_NOPROPRIO_LAST_LABEL,
            DUAL_BOTTLENECK_NOPROPRIO_WOVIS_LABEL,
            DUAL_BOTTLENECK_TERM_DETACH_LABEL,
        )

    @property
    def uses_detached_termination_bottleneck(self) -> bool:
        return self.termination_only_training or self.architecture_label == DUAL_BOTTLENECK_TERM_DETACH_LABEL

    @property
    def dual_uses_start_proprio(self) -> bool:
        return self.architecture_label == DUAL_BOTTLENECK_NOPROPRIO_WOVIS_LABEL

    @property
    def uses_vision_only_expert(self) -> bool:
        return vanila_base_label(self.architecture_label) == "vanila_vision_only"

    @property
    def uses_uniform_pi05_vanila_expert(self) -> bool:
        """All 18 layers read Z18 with time-only or Skill/UV direct conditions."""
        return self.architecture_label in VANILA_PI05_VLM_UNIFORM_LABELS

    @property
    def uses_top_uv_goal(self) -> bool:
        """Top UV conditioning; diffaux2 predicts Expert XYZ, diffaux3/4 use GT."""
        return self.architecture_label in UV_BSPLINE_REVISIONS or self.uses_vanila_expert

    @property
    def trains_agent_end_state_prediction(self) -> bool:
        """Predict normalized state8/XYZ3 using the architecture's auxiliary readout."""
        return self.uses_dual_bottleneck or self.architecture_label in (*UV_BSPLINE_DIFFAUX_LABELS, *UV_BSPLINE_GT_XYZ_LABELS, *UV_BSPLINE_SKILL_LABELS, *VANILA_LABELS)

    @property
    def uses_triple_auxiliary_prediction(self) -> bool:
        return self.uses_dual_bottleneck or self.architecture_label in (*UV_BSPLINE_DIFFAUX3_LABELS, *UV_BSPLINE_DUAL_XYZ_LABELS, *UV_BSPLINE_SKILL_LABELS, *VANILA_LABELS)

    @property
    def uses_independent_skill_planner(self) -> bool:
        return self.uses_dual_bottleneck or self.architecture_label in UV_BSPLINE_SKILL_LABELS

    @property
    def uses_pi05_vlm_vision(self) -> bool:
        return self.architecture_label in PI05_VLM_LABELS

    @property
    def uses_skill_expert_uv_goal(self) -> bool:
        """Independent-planner ablations: Expert reads end UV, not end XYZ."""
        return self.uses_dual_bottleneck or self.architecture_label in UV_BSPLINE_SKILL_UV_LABELS or vanila_base_label(self.architecture_label) in ("vanila", "vanila_last")

    @property
    def uses_skill_uv_goal_conditioning(self) -> bool:
        """Vision UV and XYZ-space input noise, including Expert-UV-free models."""
        return self.uses_dual_bottleneck or self.architecture_label in UV_BSPLINE_SKILL_COND_UV_LABELS or self.uses_vanila_expert

    @property
    def omits_skill_expert_uv_goal(self) -> bool:
        """The Expert gets start XYZ only; end UV is a vision-side input."""
        return self.architecture_label in UV_BSPLINE_SKILL_NOUV_BASE_LABELS or vanila_base_label(self.architecture_label) in ("vanila_nouv", "vanila_nouv_last") or self.uses_vision_only_expert

    @property
    def uses_skill_prefix_vision(self) -> bool:
        """Both Planner and Action prefix bridges are absent in `_wovis`."""
        return (not self.dual_uses_start_proprio and not self.uses_vanila_expert
                and self.architecture_label not in UV_BSPLINE_SKILL_WOVIS_LABELS)

    @property
    def omits_start_vision(self) -> bool:
        """Current-only Vanilla/pi05vlm wovis have no start-image encoding or loss."""
        if self.uses_dual_bottleneck:
            return True
        if self.uses_vanila_expert:
            return self.architecture_revision != VANILA_LEGACY_REVISIONS.get(self.architecture_label)
        legacy = (
            VANILA_LEGACY_REVISIONS.get(self.architecture_label)
            or PI05_VLM_WOVIS_LEGACY_REVISIONS.get(self.architecture_label)
        )
        return legacy is not None and self.architecture_revision != legacy

    @property
    def skill_planner_mode(self) -> str:
        if self.uses_dual_bottleneck:
            return "denoising"
        return (
            self.architecture_label.removesuffix("_pi05vlm").removesuffix("_last").removeprefix("uv_bspline_skill_").removesuffix("_nouv").removesuffix("_wovis").removesuffix("_none")
            if self.uses_independent_skill_planner else ""
        )

    @property
    def uses_gemma_xyz_readout(self) -> bool:
        return self.architecture_label in (*UV_BSPLINE_DIFFAUX4_LABELS, *UV_BSPLINE_DUAL_XYZ_LABELS)

    @property
    def uses_separate_vision_tower_xyz(self) -> bool:
        """Independent start-Gemma XYZ objective alongside bottleneck XYZ."""
        return self.architecture_label in UV_BSPLINE_DUAL_XYZ_LABELS

    @property
    def uses_expert_uv_and_xyz(self) -> bool:
        return self.architecture_label in UV_BSPLINE_EXPERT_UV_XYZ_LABELS

    @property
    def vision_tower_xyz_loss_weight(self) -> float:
        return 1.0 if self.uses_separate_vision_tower_xyz else 0.0

    @property
    def uses_start_predicted_expert_xyz(self) -> bool:
        """GT-trained diffaux3/4 deploy their own start-image XYZ prediction."""
        return self.architecture_label in UV_BSPLINE_GT_XYZ_LABELS

    @property
    def uses_start_xyz_auxiliary(self) -> bool:
        return (self.architecture_label in UV_BSPLINE_DIFFAUX4_START_XYZ_BASE_LABELS
                or self.uses_separate_vision_tower_xyz)

    @property
    def uses_uv_readout_token(self) -> bool:
        return self.uses_gemma_xyz_readout and self.architecture_label.endswith("_uvtoken")

    @property
    def uses_gt_expert_xyz(self) -> bool:
        return self.architecture_label in UV_BSPLINE_GT_XYZ_LABELS

    @property
    def predicts_xyz_only(self) -> bool:
        return self.uses_predicted_expert_xyz or self.uses_gt_expert_xyz or self.uses_skill_uv_goal_conditioning

    @property
    def goal_input_noise_max_m(self) -> float:
        return 0.01 if self.uses_gt_expert_xyz or self.uses_skill_uv_goal_conditioning else 0.0

    @property
    def uses_joint_bottleneck_self_attention(self) -> bool:
        """Camera-specific cross-attention followed by joint 100-token self-attention."""
        return self.uses_dual_bottleneck or self.architecture_label in (
            UV_BSPLINE_JOINT_SELF_ATTENTION_LABEL,
            *UV_BSPLINE_PREDICTED_XYZ_LABELS, *UV_BSPLINE_GT_XYZ_LABELS,
            *UV_BSPLINE_SKILL_LABELS, *VANILA_LABELS,
        )

    @property
    def uses_predicted_expert_xyz(self) -> bool:
        return self.architecture_label in UV_BSPLINE_PREDICTED_XYZ_LABELS

    @property
    def detaches_predicted_expert_xyz(self) -> bool:
        return self.uses_predicted_expert_xyz and "_detach" in self.architecture_label

    @property
    def agent_end_state_loss_weight(self) -> float:
        if self.uses_predicted_expert_xyz and self.architecture_label.removesuffix("_last").endswith(("_topw1", "_xyzw1")):
            return 1.0
        return float(self.wrist_patch_align_loss_weight)

    @property
    def patch_alignment_objective_weight(self) -> float:
        # XYZ3 variants weight each component inside the auxiliary loss.
        return 1.0 if self.predicts_xyz_only else float(self.wrist_patch_align_loss_weight)

    @property
    def reads_bspline_plan(self) -> bool:
        return (
            self.uses_bspline_plan
            and not self.uses_dual_bottleneck
            and not bspline_base_label(self.architecture_label).endswith("_current_none")
            and self.architecture_label.removesuffix("_pi05vlm").removesuffix("_last").removesuffix("_nouv").removesuffix("_wovis") != "uv_bspline_skill_denoising_none"
        )

    @property
    def uses_current_bspline_vision(self) -> bool:
        """The prefix and action suffix share one live current-observation encoding."""
        return bspline_base_label(self.architecture_label) in (
            "fullskill_bspline_3_lastlayer_lastvis_current",
            "fullskill_bspline_3_lastlayer_lastvis_current_preskill",
            "fullskill_bspline_3_lastlayer_lastvis_current_none",
        )

    @property
    def uses_bspline_preskill_memory(self) -> bool:
        return bspline_base_label(self.architecture_label) == "fullskill_bspline_3_lastlayer_lastvis_current_preskill"

    @property
    def uses_symmetric_start_vision(self) -> bool:
        """Dedicated/action readers; current-only Bspline shares one observation."""
        if self.omits_start_vision:
            return False
        label = self.architecture_label
        return self.uses_vanila_expert or self.uses_bspline_plan or (
            label in FULLSKILL_VIS_REVISIONS and label != "fullskill_vis_1"
            and self.architecture_revision in (
                FULLSKILL_VIS_REVISIONS[label], FULLSKILL_VIS_SPLIT_REVISIONS.get(label),
            )
        )

    @property
    def trains_wrist_patch_alignment(self) -> bool:
        """Whether the training-only wrist patch head runs (the _align labels); inference is unchanged."""
        return self.architecture_label.startswith(WRIST_PATCH_ALIGN_ARCH_PREFIXES)

    @property
    def trains_agent_patch_alignment(self) -> bool:
        """Whether top and wrist cameras have independent patch-alignment heads."""
        return (self.architecture_label.startswith(DUAL_PATCH_ALIGN_ARCH_PREFIXES)
                and (not self.trains_agent_end_state_prediction or self.uses_triple_auxiliary_prediction
                     or self.uses_gemma_xyz_readout))

    @property
    def trains_chunk_end_patch_alignment(self) -> bool:
        """Same Both3 readout, supervised at the current chunk's end instead of the skill end."""
        return self.architecture_label == "fullskill_1"

    @property
    def uses_residual_action(self) -> bool:
        return self.architecture_label in RESIDUAL_PATCH_ARCH_LABELS

    @property
    def uses_direct_action(self) -> bool:
        return self.architecture_label in DIRECT_PATCH_ARCH_LABELS

    @property
    def uses_motion_window(self) -> bool:
        """Both families reuse the fixed 4H target, historically named residual_window."""
        return self.architecture_label in WINDOW_PATCH_ARCH_LABELS

    @property
    def detaches_motion_base_from_action(self) -> bool:
        """Training-only ablation; forward weights/readouts remain shared."""
        return self.uses_motion_window and self.architecture_label.endswith("_dGD")

    @property
    def trains_chunk_end_state_prediction(self) -> bool:
        """Whether the final latent-only LIT pose decoder is supervised."""
        return self.architecture_label in LIT_CHUNK_END_POSE_ARCH_LABELS

    @property
    def uses_skill_predictor(self) -> bool:
        """Whether this policy must instantiate/tokenize the predictor path."""
        return (
            self.train_skill_predictor
            or self.training_skill_source == "predictor"
            or self.newtask_joint_enabled
        )

    @property
    def bspline_plan_quantiles(self) -> tuple[list[float], list[float]]:
        """Plan scales, independent of the untouched proprio/auxiliary scales."""
        if getattr(self, 'bspline_trajectory', '') == 'joint_proprio':
            return self.bspline_proprio_q01, self.bspline_proprio_q99
        if getattr(self, 'bspline_trajectory', '') == 'eef_pose':
            return (list(self.chunk_end_state_q01) + [self.bspline_proprio_q01[7]],
                    list(self.chunk_end_state_q99) + [self.bspline_proprio_q99[7]])
        if self.bspline_gripper_action:
            lo, hi = self.bspline_gripper_action_range
            return list(self.chunk_end_state_q01[:6]) + [lo], list(self.chunk_end_state_q99[:6]) + [hi]
        return self.chunk_end_state_q01, self.chunk_end_state_q99

    def get_optimizer_preset(self) -> AdamWConfig | MuonConfig:
        if self.use_muon:
            # Muon-specific hyperparameters (momentum, ns_steps, ...) stay at
            # MuonConfig defaults; the shared lr/weight_decay are reusable
            # because of the match_rms_adamw update scaling.
            return MuonConfig(
                lr=self.optimizer_lr,
                weight_decay=self.optimizer_weight_decay,
                grad_clip_norm=self.optimizer_grad_clip_norm,
                adamw_betas=self.optimizer_betas,
                adamw_eps=self.optimizer_eps,
            )
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> LRSchedulerConfig:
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
    def action_delta_indices(self) -> list[int]:
        horizon = self.chunk_size
        if self.skill_flow_enabled and self.skill_flow_target == "extended_chunk":
            horizon = max(horizon, self.skill_flow_max_length)
        return list(range(horizon))

    @property
    def reward_delta_indices(self) -> None:
        return None
