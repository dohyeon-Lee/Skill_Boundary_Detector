#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
import logging
from pprint import pformat

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.skill_predictor_modes import predictor_uses_wrist
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.abc_native_dataset import ABC_NATIVE_FORMAT, ABCNativeDataset
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.dino_feature_dataset import DinoFrameFeatureDataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.multi_dataset import MultiLeRobotDataset
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset
from lerobot.datasets.transforms import ImageTransforms
from lerobot.utils.constants import ACTION, OBS_PREFIX, OBS_STATE, REWARD

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}


def _restrict_droid_state_only_columns(dataset, delta_timestamps):
    """Do not send preserved camera/EEF/source tensors through DP worker IPC.

    Conversion deliberately retains these fields for later VLA geometry. A
    state-only DP only needs its conditioning/target windows and row identity.
    With many prefetched workers, unused storages can exhaust file descriptors.
    The selection is in memory; source Parquet and metadata stay untouched.
    """
    required = {OBS_STATE, ACTION, 'index', 'episode_index', 'frame_index',
                'timestamp', 'task_index', 'subtask_index', *(delta_timestamps or {})}
    columns = [key for key in dataset.hf_dataset.column_names if key in required]
    dataset.reader.hf_dataset = dataset.hf_dataset.select_columns(columns)
    logging.info('DROID state-only DP worker columns: %s', columns)


def resolve_delta_timestamps(
    cfg: PreTrainedConfig, ds_meta: LeRobotDatasetMetadata
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the PreTrainedConfig.

    Args:
        cfg (PreTrainedConfig): The PreTrainedConfig to read delta_indices from.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    delta_timestamps = {}
    for key in ds_meta.features:
        if key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        if key.startswith(OBS_PREFIX) and cfg.observation_delta_indices is not None:
            # Auxiliary temporal terminators need only a proprio history.
            # Keep camera observations at the current frame so it can still be
            # co-trained with any visual auxiliary without decoding T videos.
            if (
                getattr(cfg, "type", None) == "skill_aux"
                and (
                    getattr(cfg, "train_state_rnn_terminator", False)
                    or (
                        getattr(cfg, "train_terminator", False)
                        and getattr(cfg, "terminator_proprio_history", False)
                    )
                )
                and key != OBS_STATE
            ):
                continue
            # DINO / state-only modes condition on observation.state only — skip windowing other obs.
            vision_off = getattr(cfg, "use_dino_features", False) or getattr(cfg, "state_only", False)
            if vision_off and key != OBS_STATE:
                continue
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.observation_delta_indices]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps


def _foveated_vision_config(policy: PreTrainedConfig) -> dict:
    """Translate the checkpoint's flat config into the dataset transform."""
    return {
        "enabled": bool(getattr(policy, "foveated_vision_enabled", False)),
        "randomization_enabled": bool(
            getattr(policy, "foveation_randomization_enabled", False)
        ),
        "mode": str(getattr(policy, "foveation_mode", "partial_fov")),
        "crop_size": int(getattr(policy, "foveation_crop_size", 128)),
        "output_size": int(getattr(policy, "foveation_output_size", 224)),
        "inner_box_enabled": bool(
            getattr(policy, "foveation_inner_box_enabled", True)
        ),
        "inner_box_mode": str(
            getattr(policy, "foveation_inner_box_mode", "blur")
        ),
        "inner_box_size": int(getattr(policy, "foveation_inner_box_size", 32)),
        "inner_box_line_width": int(
            getattr(policy, "foveation_inner_box_line_width", 3)
        ),
        "shape": str(getattr(policy, "foveation_shape", "square")),
        "sharp_size": int(getattr(policy, "foveation_sharp_size", 96)),
        "feather": int(getattr(policy, "foveation_feather", 20)),
        "peripheral_mode": str(getattr(policy, "foveation_peripheral_mode", "blur")),
        "peripheral_blur_radius": float(
            getattr(policy, "foveation_peripheral_blur_radius", 8.0)
        ),
        "color_enabled": bool(
            getattr(policy, "foveation_color_enabled", False)
        ),
        "brightness": (
            float(getattr(policy, "foveation_brightness_min", 0.8)),
            float(getattr(policy, "foveation_brightness_max", 1.2)),
        ),
        "contrast": (
            float(getattr(policy, "foveation_contrast_min", 0.8)),
            float(getattr(policy, "foveation_contrast_max", 1.2)),
        ),
        "saturation": (
            float(getattr(policy, "foveation_saturation_min", 0.8)),
            float(getattr(policy, "foveation_saturation_max", 1.2)),
        ),
        "hue": (
            float(getattr(policy, "foveation_hue_min", -0.15)),
            float(getattr(policy, "foveation_hue_max", 0.15)),
        ),
        "crop_enabled": bool(getattr(policy, "foveation_crop_enabled", False)),
        "crop_offset_px": (
            int(getattr(policy, "foveation_crop_offset_min_px", -24)),
            int(getattr(policy, "foveation_crop_offset_max_px", 24)),
        ),
        "inner_box_offset_px": (
            int(getattr(policy, "foveation_inner_box_offset_min_px", -4)),
            int(getattr(policy, "foveation_inner_box_offset_max_px", 4)),
        ),
        "input_blur_enabled": bool(
            getattr(policy, "foveation_input_blur_enabled", False)
        ),
        "input_blur_radius": (
            float(getattr(policy, "foveation_input_blur_min_radius", 0.0)),
            float(getattr(policy, "foveation_input_blur_max_radius", 4.0)),
        ),
    }


def _newtask_ft_skips_skill_flow(policy_cfg) -> bool:
    """Mirror of the policy's rule, kept import-free so dataset creation stays lightweight."""
    if not getattr(policy_cfg, "newtask_ft_enabled", False):
        return False
    if getattr(policy_cfg, "newtask_joint_enabled", False):
        return False
    if getattr(policy_cfg, "newtask_ft_freeze_expert", False):
        return not bool(getattr(policy_cfg, "newtask_ft_skill_flow_loss", False))
    route_trainable = (
        getattr(policy_cfg, "newtask_ft_unfreeze_action_head", False)
        or getattr(policy_cfg, "newtask_ft_train_skill_prefix_only", False)
        or getattr(policy_cfg, "newtask_ft_unfreeze_skill_layers", False)
        or getattr(policy_cfg, "newtask_ft_full_unfreeze", False)
    )
    return not (route_trainable and getattr(policy_cfg, "newtask_ft_skill_flow_loss", True))


def make_dataset(cfg: TrainPipelineConfig) -> ABCNativeDataset | LeRobotDataset | MultiLeRobotDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """
    image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )

    if isinstance(cfg.dataset.repo_id, str):
        ds_meta = LeRobotDatasetMetadata(
            cfg.dataset.repo_id, root=cfg.dataset.root, revision=cfg.dataset.revision
        )
        is_abc_native = ds_meta.info.get("storage_format") == ABC_NATIVE_FORMAT
        if is_abc_native and cfg.dataset.streaming:
            raise ValueError("ABC native datasets do not support streaming mode.")
        delta_timestamps = resolve_delta_timestamps(cfg.policy, ds_meta)
        # DINO uses precomputed tokens, state-only uses no vision → skip loading video frames.
        _no_video = (
            getattr(cfg.policy, "use_dino_features", False)
            or getattr(cfg.policy, "state_only", False)
            or getattr(cfg.policy, "state_only_auxiliary", False)
            # Both Predictor architectures explicitly query jittered starts.
            or getattr(cfg.policy, "predictor_transition_sampling", False)
        )
        video_keys_to_load = [] if _no_video else None
        if not cfg.dataset.streaming:
            # Skill policies add the (jittered) skill-start image/state + skill code per item.
            dataset_cls = ABCNativeDataset if is_abc_native else LeRobotDataset
            policy_type = getattr(cfg.policy, "type", None)
            if policy_type in {"skill_aux", "skill_expert", "skill_vla_stage2"}:
                if is_abc_native:
                    if policy_type not in {"skill_expert", "skill_aux"}:
                        raise NotImplementedError(
                            "ABC-native SkillVLA currently supports Stage-1 skill_expert "
                            f"training, not {policy_type}."
                        )
                if policy_type == "skill_aux":
                    needs_predictor_start = bool(
                        getattr(cfg.policy, "train_skill_predictor", False)
                    )
                    needs_previous_action = bool(
                        getattr(cfg.policy, "train_terminator", False)
                    )
                    needs_terminator_start = bool(
                        getattr(cfg.policy, "train_terminator", False)
                        and getattr(cfg.policy, "terminator_start_proprio", False)
                    )
                    if needs_predictor_start or needs_previous_action:
                        from functools import partial

                        from lerobot.policies.skillVLA.dataset_skillVLA import (
                            SkillVLADataset,
                        )

                        dataset_cls = partial(
                            SkillVLADataset,
                            include_predictor_start_inputs=needs_predictor_start,
                            predictor_wrist_input=(
                                predictor_uses_wrist(getattr(cfg.policy, "skill_predictor_mode", "mode1"))
                            ),
                            include_terminator_start_inputs=needs_terminator_start,
                            terminator_post_end_steps=int(
                                getattr(cfg.policy, "terminator_post_end_steps", 0)
                            ),
                            terminator_history_mask_padding=bool(getattr(cfg.policy, "terminator_history_mask_padding", False)),
                            terminator_history_reset_on_skill=bool(getattr(cfg.policy, "terminator_history_reset_on_skill", False)),
                            terminator_history_length=int(getattr(cfg.policy, "terminator_history_length", 20)),
                            terminator_start_randomization=bool(
                                needs_terminator_start
                                and getattr(
                                    cfg.policy,
                                    "terminator_start_randomization",
                                    False,
                                )
                            ),
                            terminator_start_randomization_early_frames=int(
                                getattr(
                                    cfg.policy,
                                    "terminator_start_randomization_early_frames",
                                    0,
                                )
                            ),
                            terminator_start_randomization_late_frames=int(
                                getattr(
                                    cfg.policy,
                                    "terminator_start_randomization_late_frames",
                                    0,
                                )
                            ),
                            terminator_start_randomization_distribution=str(
                                getattr(
                                    cfg.policy,
                                    "terminator_start_randomization_distribution",
                                    "half_normal",
                                )
                            ),
                            terminator_start_randomization_probability=float(
                                getattr(
                                    cfg.policy,
                                    "terminator_start_randomization_probability",
                                    1.0,
                                )
                            ),
                            terminator_start_randomization_shift_current_observation=bool(
                                getattr(
                                    cfg.policy,
                                    "terminator_start_randomization_shift_current_observation",
                                    False,
                                )
                            ),
                            include_skill_end_state_target=(
                                needs_predictor_start
                                and str(getattr(cfg.policy, "skill_predictor_end_state_mode", "off"))
                                in {"xyz", "full_state"}
                            ),
                            include_terminator_goal_target=bool(
                                getattr(cfg.policy, "train_terminator", False)
                                and (getattr(cfg.policy, "terminator_goal_xyz", False)
                                     or getattr(cfg.policy, "terminator_goal_uv", False))
                            ),
                            terminator_goal_uv=bool(getattr(cfg.policy, "terminator_goal_uv", False)),
                            include_chunk_end_state_target=bool(
                                getattr(cfg.policy, "train_terminator", False)
                                and str(
                                    getattr(
                                        cfg.policy,
                                        "terminator_chunk_end_pose_mode",
                                        "off",
                                    )
                                )
                                != "off"
                            ),
                            chunk_end_state_horizon=int(
                                getattr(
                                    cfg.policy,
                                    "terminator_chunk_end_state_horizon",
                                    10,
                                )
                            ),
                            chunk_end_state_respects_skill_end=True,
                            jitter_pmax=(
                                None
                                if int(
                                    getattr(cfg.policy, "transition_jitter_pmax", -1)
                                )
                                < 0
                                else int(
                                    getattr(cfg.policy, "transition_jitter_pmax", -1)
                                )
                            ),
                            jitter_pmax_percent=float(
                                getattr(cfg.policy, "transition_jitter_pmax_percent", 0.0)
                            ),
                            jitter_preserve_gripper=bool(
                                getattr(cfg.policy, "transition_jitter_preserve_gripper", False)
                            ),
                            jitter_early_start_pmax=int(
                                getattr(
                                    cfg.policy,
                                    "transition_jitter_early_start_pmax",
                                    -1,
                                )
                            ),
                            jitter_late_start_pmax=int(
                                getattr(
                                    cfg.policy,
                                    "transition_jitter_late_start_pmax",
                                    -1,
                                )
                            ),
                            jitter_early_end_pmax=int(
                                getattr(
                                    cfg.policy,
                                    "transition_jitter_early_end_pmax",
                                    -1,
                                )
                            ),
                            jitter_late_end_pmax=int(
                                getattr(
                                    cfg.policy,
                                    "transition_jitter_late_end_pmax",
                                    -1,
                                )
                            ),
                            jitter_distribution=(
                                str(
                                    getattr(
                                        cfg.policy,
                                        "transition_jitter_distribution",
                                        "",
                                    )
                                ).strip()
                                or None
                            ),
                        )
                    else:
                        # Legacy state-only auxiliaries need neither extra field.
                        dataset_cls = LeRobotDataset
                else:
                    from functools import partial

                    from lerobot.policies.skillVLA.dataset_skillVLA import SkillVLADataset

                    dataset_cls = (
                        partial(
                            SkillVLADataset,
                            decode_predictor_start_images=(
                                (not getattr(cfg.policy, "omits_start_vision", False)
                                 and (not getattr(cfg.policy, "uses_current_bspline_vision", False)
                                      or getattr(cfg.policy, "uses_start_xyz_auxiliary", False)))
                                or getattr(cfg.policy, "newtask_joint_enabled", False)
                                or getattr(cfg.policy, "training_skill_source", "gt") != "gt"
                            ),
                            include_preskill_plan_inputs=getattr(cfg.policy, "uses_bspline_preskill_memory", False),
                            vlm_termination_enabled=bool(getattr(cfg.policy, "vlm_termination_enabled", False)),
                            vlm_termination_start_proprio=bool(getattr(cfg.policy, "vlm_termination_start_proprio", False)),
                            vlm_termination_post_end_steps=int(getattr(cfg.policy, "vlm_termination_post_end_steps", 10)),
                            goal_xyz_uv_noise=(getattr(cfg.policy, "uses_gt_expert_xyz", False)
                                               or getattr(cfg.policy, "uses_skill_uv_goal_conditioning", False)),
                            include_terminator_start_inputs=bool(
                                policy_type == "skill_expert"
                                and getattr(cfg.policy, "newtask_joint_enabled", False)
                                and getattr(
                                    cfg.policy,
                                    "newtask_joint_terminator_enabled",
                                    False,
                                )
                            ),
                            separate_terminator_start_inputs=bool(
                                policy_type == "skill_expert"
                                and getattr(cfg.policy, "newtask_joint_enabled", False)
                                and getattr(
                                    cfg.policy,
                                    "newtask_joint_terminator_enabled",
                                    False,
                                )
                            ),
                            terminator_post_end_steps=(
                                int(getattr(cfg.policy, "terminator_post_end_steps", 0))
                                if getattr(cfg.policy, "newtask_joint_enabled", False)
                                and getattr(cfg.policy, "newtask_joint_terminator_enabled", False)
                                else 0
                            ),
                            include_terminator_predictor_inputs=bool(
                                policy_type == "skill_expert"
                                and getattr(cfg.policy, "newtask_joint_enabled", False)
                                and getattr(
                                    cfg.policy,
                                    "newtask_joint_terminator_enabled",
                                    False,
                                )
                            ),
                            terminator_start_randomization=bool(
                                policy_type == "skill_expert"
                                and getattr(cfg.policy, "newtask_joint_enabled", False)
                                and getattr(
                                    cfg.policy,
                                    "newtask_joint_terminator_enabled",
                                    False,
                                )
                                and getattr(
                                    cfg.policy,
                                    "terminator_start_randomization",
                                    False,
                                )
                            ),
                            terminator_start_randomization_early_frames=int(
                                getattr(
                                    cfg.policy,
                                    "terminator_start_randomization_early_frames",
                                    0,
                                )
                            ),
                            terminator_start_randomization_late_frames=int(
                                getattr(
                                    cfg.policy,
                                    "terminator_start_randomization_late_frames",
                                    0,
                                )
                            ),
                            terminator_start_randomization_distribution=str(
                                getattr(
                                    cfg.policy,
                                    "terminator_start_randomization_distribution",
                                    "half_normal",
                                )
                            ),
                            terminator_start_randomization_probability=float(
                                getattr(
                                    cfg.policy,
                                    "terminator_start_randomization_probability",
                                    1.0,
                                )
                            ),
                            terminator_start_randomization_shift_current_observation=False,
                            include_canonical_skill_actions=bool(
                                (
                                    getattr(cfg.policy, "skill_flow_enabled", False)
                                    # Frozen Expert weights can still pass skill-loss gradients
                                    # into trainable visual inputs. Targets follow the loss switch.
                                    and not _newtask_ft_skips_skill_flow(cfg.policy)
                                    and getattr(
                                        cfg.policy,
                                        "skill_flow_target",
                                        "canonical",
                                    )
                                    == "canonical"
                                )
                                or (
                                    policy_type == "skill_vla_stage2"
                                    and getattr(
                                        cfg.policy,
                                        "dsbc_latent_predictor_enabled",
                                        False,
                                    )
                                    and getattr(
                                        cfg.policy,
                                        "dsbc_latent_supervision",
                                        "main_chunk",
                                    )
                                    == "skill_only"
                                )
                            ),
                            canonical_skill_action_max_length=int(
                                getattr(cfg.policy, "skill_flow_max_length", 0)
                            )
                            or None,
                            residual_action_horizon=(
                                int(cfg.policy.chunk_size)
                                if getattr(cfg.policy, "uses_motion_window", False) else 0
                            ),
                            jitter_pmax=int(
                                getattr(cfg.policy, "transition_jitter_pmax", 0)
                            ),
                            jitter_pmax_percent=float(
                                getattr(cfg.policy, "transition_jitter_pmax_percent", 0.0)
                            ),
                            jitter_preserve_gripper=bool(
                                getattr(cfg.policy, "transition_jitter_preserve_gripper", False)
                            ),
                            jitter_early_start_pmax=int(
                                getattr(
                                    cfg.policy,
                                    "transition_jitter_early_start_pmax",
                                    -1,
                                )
                            ),
                            jitter_late_start_pmax=int(
                                getattr(
                                    cfg.policy,
                                    "transition_jitter_late_start_pmax",
                                    -1,
                                )
                            ),
                            jitter_early_end_pmax=int(
                                getattr(
                                    cfg.policy,
                                    "transition_jitter_early_end_pmax",
                                    -1,
                                )
                            ),
                            jitter_late_end_pmax=int(
                                getattr(
                                    cfg.policy,
                                    "transition_jitter_late_end_pmax",
                                    -1,
                                )
                            ),
                            jitter_distribution=str(
                                getattr(
                                    cfg.policy,
                                    "transition_jitter_distribution",
                                    "half_normal",
                                )
                            ),
                            foveated_vision_config=_foveated_vision_config(
                                cfg.policy
                            ),
                            bspline_gripper_action=bool(getattr(cfg.policy, "bspline_gripper_action", False)),
                            bspline_trajectory=str(getattr(cfg.policy, "bspline_trajectory", "")),
                            bspline_skill_state_tokens=(
                                int(getattr(cfg.policy, "bspline_tokens", 30))
                                if getattr(cfg.policy, "uses_bspline_plan", False)
                                and not _newtask_ft_skips_skill_flow(cfg.policy) else 0
                            ),
                            include_skill_end_xyz_target=(
                                policy_type == "skill_expert"
                                and str(getattr(cfg.policy, "architecture_label", "")).startswith(("arch7", "arch8_1", "arch8_2", "arch13", "arch14", "arch15", "arch20"))
                            ),
                            include_skill_end_state_target=(
                                policy_type == "skill_expert"
                                and (
                                    getattr(cfg.policy, "newtask_joint_enabled", False)
                                    or getattr(cfg.policy, "uses_motion_window", False)
                                    or getattr(cfg.policy, "uses_top_uv_goal", False)
                                    or
                                    str(getattr(cfg.policy, "architecture_label", "")).startswith(
                                        ("arch9_1", "arch9_2", "arch10_1", "arch10_2", "arch11_1", "arch11_2", "arch12_1", "arch12_2",
                                         # skill displacement = skill_end_state - skill_start_state (always in the batch)
                                        "arch16", "arch17", "arch18", "arch19",
                                        "wristonly_1", "wristonly_2", "both_1", "both_2", "both_3", "both_4", "both_5", "fullskill_1", "fullskill_2", "fullskill_vis_", "fullskill_bspline_",
                                        "wristonly_lit_1", "wristonly_lit_2", "wristonly_lit_3", "wristonly_lit_4", "wristonly_lit_5",
                                        "both_lit_1", "both_lit_2", "both_lit_3", "both_lit_4", "both_lit_4_dedicated", "both_lit_5", "both_lit_6", "both_lit_7")
                                    )
                                    # Arch14 pose mode needs XYZ+axis-angle, which only the full end state carries.
                                    or (
                                        str(getattr(cfg.policy, "architecture_label", "")).startswith(("arch14", "arch15"))
                                        and getattr(cfg.policy, "skill_end_pose_mode", "xyz") == "pose"
                                    )
                                )
                            ),
                            include_chunk_end_state_target=bool(
                                policy_type == "skill_expert"
                                and getattr(
                                    cfg.policy,
                                    "trains_chunk_end_state_prediction",
                                    False,
                                )
                            ),
                            include_chunk_end_patch_target=bool(
                                policy_type == "skill_expert"
                                and getattr(cfg.policy, "trains_chunk_end_patch_alignment", False)
                            ),
                            chunk_end_state_horizon=int(
                                getattr(cfg.policy, "chunk_size", 0)
                            ),
                            chunk_end_state_respects_skill_end=bool(
                                getattr(
                                    cfg.policy,
                                    "mask_actions_after_skill_end",
                                    True,
                                )
                            ),
                        )
                        if policy_type in {"skill_expert", "skill_vla_stage2"}
                        else SkillVLADataset
                    )
                if is_abc_native:
                    from functools import partial

                    from lerobot.policies.skillVLA.abc_native_skillvla_dataset import (
                        ABCNativeSkillVLADataset,
                    )

                    dataset_cls = partial(
                        ABCNativeSkillVLADataset,
                        vlm_termination_enabled=bool(getattr(cfg.policy, "vlm_termination_enabled", False)),
                        vlm_termination_post_end_steps=int(getattr(cfg.policy, "vlm_termination_post_end_steps", 10)),
                        include_predictor_start_inputs=bool(
                            policy_type == "skill_aux" and getattr(cfg.policy, "train_skill_predictor", False)
                        ),
                        terminator_post_end_steps=(
                            int(getattr(cfg.policy, "terminator_post_end_steps", 0))
                            if policy_type == "skill_aux" and getattr(cfg.policy, "train_terminator", False) else 0
                        ),
                        jitter_pmax=int(
                            getattr(cfg.policy, "transition_jitter_pmax", 0)
                        ),
                        jitter_pmax_percent=float(
                            getattr(cfg.policy, "transition_jitter_pmax_percent", 0.0)
                        ),
                        jitter_preserve_gripper=bool(
                            getattr(cfg.policy, "transition_jitter_preserve_gripper", False)
                        ),
                        jitter_early_start_pmax=int(
                            getattr(cfg.policy, "transition_jitter_early_start_pmax", -1)
                        ),
                        jitter_late_start_pmax=int(
                            getattr(cfg.policy, "transition_jitter_late_start_pmax", -1)
                        ),
                        jitter_early_end_pmax=int(
                            getattr(cfg.policy, "transition_jitter_early_end_pmax", -1)
                        ),
                        jitter_late_end_pmax=int(
                            getattr(cfg.policy, "transition_jitter_late_end_pmax", -1)
                        ),
                        jitter_distribution=str(
                            getattr(cfg.policy, "transition_jitter_distribution", "half_normal")
                        ),
                        bspline_skill_state_tokens=(
                            int(getattr(cfg.policy, "bspline_tokens", 30))
                            if getattr(cfg.policy, "uses_bspline_plan", False)
                            and not _newtask_ft_skips_skill_flow(cfg.policy)
                            else 0
                        ),
                    )
            dataset_kwargs = {}
            if is_abc_native:
                dataset_kwargs["tasks"] = cfg.dataset.tasks
                dataset_kwargs["episode_selection_manifest"] = (
                    cfg.dataset.episode_selection_manifest
                )
            elif cfg.dataset.tasks is not None:
                raise ValueError(
                    "dataset.tasks is only supported for ABC native datasets; "
                    f"{cfg.dataset.repo_id!r} is not one."
                )
            elif cfg.dataset.episode_selection_manifest is not None:
                raise ValueError(
                    "dataset.episode_selection_manifest is only supported for ABC native datasets; "
                    f"{cfg.dataset.repo_id!r} is not one."
                )
            dataset = dataset_cls(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=cfg.dataset.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                video_backend=cfg.dataset.video_backend,
                tolerance_s=cfg.tolerance_s,
                video_keys_to_load=video_keys_to_load,
                **dataset_kwargs,
            )
            droid_stage = getattr(cfg, "droid_idle_filter", {})
            if (
                isinstance(dataset, LeRobotDataset)
                and droid_stage.get("workflow_domain") == "droid"
                and droid_stage.get("stage") == "DP"
                and getattr(cfg.policy, "type", None) == "diffusion"
                and getattr(cfg.policy, "state_only", False)
            ):
                # Dense numeric DROID histories need no per-window Arrow/torch
                # conversion. Cache only these small columns, never camera data.
                columns = [key for key in (OBS_STATE, ACTION) if key in (delta_timestamps or {})]
                dataset.cache_delta_columns(columns)
                _restrict_droid_state_only_columns(dataset, delta_timestamps)
                logging.info("Cached DROID DP temporal columns in CPU RAM: %s", columns)
            if (
                isinstance(dataset, LeRobotDataset)
                and getattr(cfg.policy, "type", None) == "skill_aux"
                and getattr(cfg.policy, "train_state_rnn_terminator", False)
            ):
                dataset.cache_delta_columns([OBS_STATE])
                logging.info(
                    "Cached %s in RAM for auxiliary RNN history windows ",
                    OBS_STATE,
                )
        else:
            dataset = StreamingLeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=cfg.dataset.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                max_num_shards=cfg.num_workers,
                tolerance_s=cfg.tolerance_s,
            )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
        dataset = MultiLeRobotDataset(
            cfg.dataset.repo_id,
            # TODO(aliberts): add proper support for multi dataset
            # delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=cfg.dataset.video_backend,
        )
        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )

    if cfg.dataset.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats.setdefault(key, {})[stats_type] = torch.tensor(
                    stats, dtype=torch.float32
                )

    # SkillVLA datasets materialize grounding during their own build stage.
    # This runtime view is for policies trained on RAW datasets (Diffusion,
    # pi05); applying it to a SkillVLA policy with the same config field would
    # subtract the episode reference twice.
    proprio_grounding = getattr(cfg.policy, "proprio_grounding", "none")
    if getattr(cfg.policy, "type", None) in {"diffusion", "pi05"} and proprio_grounding != "none":
        if cfg.dataset.streaming:
            raise ValueError("Episode-start proprio grounding is not supported for streaming datasets.")
        if isinstance(dataset, ABCNativeDataset):
            raise ValueError(
                "ABC native observation.state contains YAM joint positions, not EEF XYZ in state[:3]; "
                "set policy.proprio_grounding=none."
            )
        if not isinstance(dataset, LeRobotDataset):
            raise TypeError(
                "Episode-start proprio grounding requires a frame-level LeRobotDataset, "
                f"got {type(dataset).__name__}."
            )
        from lerobot.datasets.proprio_grounding import (
            EpisodeStartXYZGroundedDataset,
            normalize_proprio_grounding,
        )

        proprio_grounding = normalize_proprio_grounding(proprio_grounding)
        if proprio_grounding == "episode_start_xyz":
            # Dense state windows otherwise perform hundreds of tiny HF gathers. This is only
            # an optimization for policies that query a state HISTORY (Diffusion); pi05 reads
            # the single current state, has no state delta window, and must skip it.
            if OBS_STATE in (getattr(dataset, "delta_timestamps", None) or {}):
                dataset.cache_delta_columns([OBS_STATE])
            dataset = EpisodeStartXYZGroundedDataset(dataset)
            logging.info(
                "Applied episode-start XYZ grounding before policy normalization."
            )

    if getattr(cfg.policy, "use_dino_features", False):
        if not getattr(cfg.policy, "dino_feature_dir", None):
            raise ValueError("policy.dino_feature_dir is required when policy.use_dino_features=true")
        dataset = DinoFrameFeatureDataset(
            dataset,
            feature_dir=cfg.policy.dino_feature_dir,
            image_keys=list(cfg.policy.dino_image_keys),
            output_key=cfg.policy.dino_token_key,
            observation_delta_indices=cfg.policy.observation_delta_indices,
            cache_size=cfg.policy.dino_cache_size,
        )

    # (skill_decoder_dino 토큰 래퍼 은퇴 — terminator co-training은 배치의 현재 프레임 이미지를
    #  fsq._prepare_decoder_tokens의 raw 분기로 ONLINE 토큰화한다. 디스크 DINO precompute 제거.)

    return dataset
