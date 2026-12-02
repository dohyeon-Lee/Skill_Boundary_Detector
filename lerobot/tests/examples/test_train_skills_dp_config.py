import sys
from pathlib import Path

import pytest


CONFIG_SRC = Path(__file__).resolve().parents[2] / "skillVLA/libero/configs/train_skills/src"
sys.path.insert(0, str(CONFIG_SRC))

from train_skills_config import (  # noqa: E402
    build_data_settings,
    dp_train_settings,
    load_config,
)


BUILD_DATA_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "skillVLA/libero/configs/train_skills/build_data/build_data_config.yaml"
)
DP_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "skillVLA/libero/configs/train_skills/DP/dp_config.yaml"
)
DP_TRAIN_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "skillVLA/libero/configs/train_skills/DP/src/train_dp.sbatch"
)
BUILD_DATA_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "skillVLA/libero/configs/train_skills/build_data/src/build_skillset.sbatch"
)


def _config(tmp_path: Path) -> dict[str, object]:
    return {
        "project_root": str(tmp_path),
        "dataset_root": "dataset",
        "outputs_root": "outputs",
        "target_dataset": "demo_full_full",
        "dp_n_obs_steps": 4,
        "dp_future_action_horizon": 8,
    }


@pytest.mark.parametrize("model_root", ["outputs", "shared_pt_outputs"])
def test_resolving_exported_dp_root_does_not_append_dp_twice(tmp_path, monkeypatch, model_root):
    config = _config(tmp_path)
    config["dp_outputs_root"] = model_root
    first = dp_train_settings(config)
    monkeypatch.setenv("DP_OUTPUTS_ROOT", str(first["dp_outputs_root"]))
    second = dp_train_settings(config)
    assert second["dp_outputs_root"] == tmp_path / model_root / "DP"
    assert second["dp_policy_path"] == first["dp_policy_path"]


def test_dp_settings_resolve_only_dp_inputs(tmp_path: Path):
    settings = dp_train_settings(_config(tmp_path))

    assert settings["target_dataset"] == "demo_full_full"
    assert settings["dp_n_action_steps"] == 8
    assert settings["dp_action_sequence_mode"] == "future_only"
    assert settings["dp_trajectory_horizon"] == 8
    assert settings["dp_future_action_horizon"] == 8
    assert settings["dp_drop_n_last_frames"] == 7
    assert settings["dp_relative"] is False
    assert settings["dp_unet_size"] == "base"
    assert settings["dp_down_dims"] == [512, 1024, 2048]
    assert settings["dp_down_dims_arg"] == "[512,1024,2048]"
    assert settings["dp_amp"] is False
    assert settings["dp_lr_scheduler"] == "cosine"
    assert settings["dp_lr_scheduler_suffix"] == ""
    assert settings["dp_history_encoder"] == "flat"
    assert settings["dp_history_encoder_dim"] == 128
    assert settings["dp_proprio_grounding"] == "none"
    assert settings["raw_dataset_dir"] == tmp_path / "dataset" / "demo_full_full"


def test_future_only_dp_decouples_observation_and_action_horizons(tmp_path: Path):
    config = _config(tmp_path)
    config.update(
        dp_n_obs_steps=20,
        dp_future_action_horizon=24,
        dp_n_action_steps=5,
        dp_action_sequence_mode="future_only",
    )

    settings = dp_train_settings(config)

    assert settings["dp_n_obs_steps"] == 20
    assert settings["dp_future_action_horizon"] == 24
    assert settings["dp_n_action_steps"] == 5
    assert settings["dp_drop_n_last_frames"] == 23


def test_future_only_dp_defaults_execution_length_to_future_horizon(tmp_path: Path):
    config = _config(tmp_path)
    config["dp_action_sequence_mode"] = "future_only"

    settings = dp_train_settings(config)

    assert settings["dp_n_action_steps"] == 8


def test_history_reconstruction_derives_all_internal_temporal_settings(tmp_path: Path):
    config = _config(tmp_path)
    config.update(
        dp_n_obs_steps=20,
        dp_future_action_horizon=24,
        dp_action_sequence_mode="history_reconstruction",
    )

    settings = dp_train_settings(config)

    assert settings["dp_n_obs_steps"] == 20
    assert settings["dp_future_action_horizon"] == 24
    assert settings["dp_trajectory_horizon"] == 43
    assert settings["dp_n_action_steps"] == 24
    assert settings["dp_drop_n_last_frames"] == 23


def test_real_dp_yaml_exposes_only_two_numeric_temporal_knobs():
    config = load_config(DP_CONFIG)
    settings = dp_train_settings(config)

    assert "dp_horizon" not in config
    assert "dp_n_action_steps" not in config
    assert "dp_drop_n_last_frames" not in config
    expected_horizon = int(config["dp_future_action_horizon"])
    if config["dp_action_sequence_mode"] == "history_reconstruction":
        expected_horizon += int(config["dp_n_obs_steps"]) - 1
    assert settings["dp_trajectory_horizon"] == expected_horizon
    assert settings["dp_future_action_horizon"] == int(config["dp_future_action_horizon"])
    assert settings["dp_n_action_steps"] == int(config["dp_future_action_horizon"])
    assert settings["dp_drop_n_last_frames"] == int(config["dp_future_action_horizon"]) - 1
    assert settings["dp_amp"] is bool(config["dp_amp"])


def test_small_unet_adds_only_the_small_suffix(tmp_path: Path):
    config = _config(tmp_path)
    config["dp_unet_size"] = "small"

    settings = dp_train_settings(config)

    assert settings["dp_down_dims"] == [128, 256, 512]
    assert settings["dp_policy"] == "dp_demo_full_full_future_only_obs4_future8_small"


def test_constant_lr_scheduler_adds_policy_suffix(tmp_path: Path):
    config = _config(tmp_path)
    config["dp_lr_scheduler"] = "constant"

    settings = dp_train_settings(config)

    assert settings["dp_lr_scheduler"] == "constant"
    assert settings["dp_lr_scheduler_suffix"] == "_constLR"
    assert settings["dp_policy"] == (
        "dp_demo_full_full_future_only_obs4_future8_constLR"
    )


def test_dp_settings_reject_invalid_lr_scheduler(tmp_path: Path):
    config = _config(tmp_path)
    config["dp_lr_scheduler"] = "linear"

    with pytest.raises(ValueError, match="dp_lr_scheduler must be one of"):
        dp_train_settings(config)


@pytest.mark.parametrize(
    "history_encoder",
    ["gru", "transformer", "transformer_cls"],
)
def test_temporal_history_encoder_adds_policy_suffix(tmp_path: Path, history_encoder: str):
    config = _config(tmp_path)
    config["dp_history_encoder"] = history_encoder

    settings = dp_train_settings(config)

    assert settings["dp_history_encoder"] == history_encoder
    assert settings["dp_history_encoder_dim"] == 128
    suffix = "gru_iid" if history_encoder == "gru" else history_encoder
    assert settings["dp_policy"] == (
        f"dp_demo_full_full_future_only_obs4_future8_{suffix}"
    )


@pytest.mark.parametrize('encoder', ['flat', 'GRU_iid', 'GRU_epi', 'transformer', 'transformer_cls'])
@pytest.mark.parametrize('size,dims', [('small', [128, 256, 512]), ('base', [512, 1024, 2048])])
def test_libero_architecture_choices_match_abc(tmp_path, encoder, size, dims):
    settings = dp_train_settings({
        **_config(tmp_path), 'dp_history_encoder': encoder, 'dp_unet_size': size,
    })
    is_gru = encoder.lower().startswith('gru')
    assert settings['dp_history_encoder'] == ('gru' if is_gru else encoder)
    assert settings['dp_history_gru_layers'] == 2
    assert settings['dp_history_gru_stateful'] == is_gru
    assert settings['dp_history_gru_training'] == ('epi' if encoder == 'GRU_epi' else 'iid')
    assert settings['dp_dataloader_persistent_workers'] == (encoder == 'GRU_epi')
    assert settings['dp_down_dims'] == dims
    suffix = '' if encoder == 'flat' else '_' + encoder.lower()
    size_suffix = '_small' if size == 'small' else ''
    assert settings['dp_policy'] == f'dp_demo_full_full_future_only_obs4_future8{suffix}{size_suffix}'


def test_epi_without_dataloader_workers_disables_persistence(tmp_path):
    settings = dp_train_settings({**_config(tmp_path), 'dp_history_encoder': 'GRU_epi', 'dp_num_workers': 0})
    assert settings['dp_dataloader_persistent_workers'] is False


def test_old_gru_name_selects_new_iid_variant(tmp_path):
    old = dp_train_settings({**_config(tmp_path), 'dp_history_encoder': 'gru'})
    explicit = dp_train_settings({**_config(tmp_path), 'dp_history_encoder': 'GRU_iid'})
    assert old == explicit


@pytest.mark.parametrize('vision', ['action', 'resnet'])
def test_streaming_gru_rejects_non_state_inputs_before_submission(tmp_path, vision):
    with pytest.raises(ValueError, match='require dp_vision: state'):
        dp_train_settings({**_config(tmp_path), 'dp_history_encoder': 'GRU_iid', 'dp_vision': vision})


def test_dp_settings_reject_invalid_history_encoder(tmp_path: Path):
    config = _config(tmp_path)
    config["dp_history_encoder"] = "rnn"

    with pytest.raises(ValueError, match="dp_history_encoder must be one of"):
        dp_train_settings(config)


@pytest.mark.parametrize("history_encoder", ["transformer", "transformer_cls"])
def test_transformer_history_width_must_match_four_heads(
    tmp_path: Path, history_encoder: str
):
    config = _config(tmp_path)
    config.update(
        dp_history_encoder=history_encoder,
        dp_history_encoder_dim=126,
    )

    with pytest.raises(ValueError, match="must be divisible by 4"):
        dp_train_settings(config)


def test_episode_start_grounding_adds_grounded_suffix(tmp_path: Path):
    config = _config(tmp_path)
    config["dp_proprio_grounding"] = "episode_start_xyz"

    settings = dp_train_settings(config)

    assert settings["dp_proprio_grounding"] == "episode_start_xyz"
    assert settings["dp_policy"] == "dp_demo_full_full_grounded_future_only_obs4_future8"


def test_action_history_mode_ignores_proprio_grounding_and_names_contract(tmp_path: Path):
    config = _config(tmp_path)
    config.update(dp_vision="action", dp_proprio_grounding="episode_start_xyz")

    settings = dp_train_settings(config)

    assert settings["dp_vision"] == "action"
    assert settings["dp_proprio_grounding"] == "none"
    assert settings["dp_proprio_grounding_suffix"] == ""
    assert settings["dp_policy"] == "dp_demo_full_full_action_future_only_obs4_future8"


def test_action_history_mode_rejects_relative_action_targets(tmp_path: Path):
    config = _config(tmp_path)
    config.update(dp_vision="action", dp_relative=True)

    with pytest.raises(ValueError, match="does not currently support dp_relative"):
        dp_train_settings(config)


def test_episode_start_grounding_rejects_relative_action_mode(tmp_path: Path):
    config = _config(tmp_path)
    config.update(dp_proprio_grounding="episode_start_xyz", dp_relative=True)

    with pytest.raises(ValueError, match="cannot be combined with dp_relative"):
        dp_train_settings(config)


def test_dp_settings_reject_unknown_unet_size(tmp_path: Path):
    config = _config(tmp_path)
    config["dp_unet_size"] = "tiny"

    with pytest.raises(ValueError, match="dp_unet_size must be one of"):
        dp_train_settings(config)


def test_dp_train_script_uses_bf16_toggle_and_inline_cuda_guard():
    script = DP_TRAIN_SCRIPT.read_text()

    assert "prepare_inline_cuda_guard" in script
    assert "require_cuda_or_requeue" not in script
    assert "ACCELERATE_MIXED_PRECISION=bf16" in script
    assert '--policy.use_amp="${DP_AMP}"' in script
    assert '--policy.down_dims="${DP_DOWN_DIMS_ARG}"' in script
    assert '--policy.history_encoder="${DP_HISTORY_ENCODER}"' in script
    assert '--policy.history_encoder_dim="${DP_HISTORY_ENCODER_DIM}"' in script
    assert '--policy.history_gru_stateful="${DP_HISTORY_GRU_STATEFUL}"' in script
    assert '--policy.history_gru_layers="${DP_HISTORY_GRU_LAYERS}"' in script
    assert '--policy.history_gru_training="${DP_HISTORY_GRU_TRAINING}"' in script
    assert '--dataloader_persistent_workers="${DP_DATALOADER_PERSISTENT_WORKERS}"' in script
    assert '--policy.scheduler_name="${DP_LR_SCHEDULER}"' in script
    assert 'handle_inline_cuda_guard_exit "${TRAIN_STATUS}"' in script
    assert '--policy.history_conditioning=action' in script


def test_default_state_encoder_is_omitted_from_policy_name(tmp_path: Path):
    config = _config(tmp_path)

    state_settings = dp_train_settings(config)
    resnet_settings = dp_train_settings({**config, "dp_vision": "resnet"})

    assert state_settings["dp_policy"] == "dp_demo_full_full_future_only_obs4_future8"
    assert resnet_settings["dp_policy"] == "dp_demo_full_full_resnet_future_only_obs4_future8"


def test_dp_settings_reject_invalid_execution_length(tmp_path: Path):
    config = _config(tmp_path)
    config.update(dp_action_sequence_mode="future_only", dp_n_action_steps=9)

    with pytest.raises(ValueError, match=r"dp_n_action_steps must be in \[1, 8\]"):
        dp_train_settings(config)


def test_dp_settings_reject_removed_observation_aligned_mode(tmp_path: Path):
    config = _config(tmp_path)
    config["dp_action_sequence_mode"] = "observation_aligned"

    with pytest.raises(ValueError, match="dp_action_sequence_mode must be one of"):
        dp_train_settings(config)


def test_dp_settings_do_not_read_downstream_fsq_or_bsq_config(tmp_path: Path):
    config = _config(tmp_path)
    config.update(
        fsq_quantizer="not-a-mapping",
        fsq_autoencoder={"mode": "invalid"},
        bsq_code_dim="invalid",
    )

    settings = dp_train_settings(config)

    assert settings["target_dataset"] == "demo_full_full"
    assert not any(key.startswith("fsq_") or key.startswith("bsq_") for key in settings)


def test_dp_joint_relative_mode_is_preserved(tmp_path: Path):
    config = _config(tmp_path)
    config["dp_relative"] = True

    settings = dp_train_settings(config)

    assert settings["dp_relative"] is True


def test_build_data_settings_ignore_downstream_quantizer_and_autoencoder(tmp_path: Path):
    config = _config(tmp_path)
    config.update(
        fsq_quantizer="not-a-mapping",
        fsq_autoencoder={"mode": "invalid"},
        bsq_code_dim="invalid",
        skillset_mode="std",
    )

    settings = build_data_settings(config)

    assert settings["target_dataset"] == "demo_full_full"
    assert settings["fsq_inputs_dir"] == (
        tmp_path / "dataset" / "FSQ_dataset" / "demo_full_full" / "FSQ_inputs"
    )
    assert settings["skillset_mode"] == "std"
    assert "_std_episodemean_100p" in settings["skillset_seg_name"]
    assert "fsq_quantizer" not in settings
    assert "fsq_autoencoder_mode" not in settings
    assert "bsq_code_dim" not in settings


def test_gaussian_x0hat_mode_resolves_final_boundary_detector_preset(tmp_path: Path):
    config = _config(tmp_path)
    config.update(skillset_mode="gaussian_x0hat")

    settings = build_data_settings(config)

    assert settings["skillset_probe_type"] == "pca_action"
    assert settings["skillset_pca_scale_mode"] == "std"
    assert settings["skillset_probe_count"] == 96
    assert settings["skillset_probe_generation"] == "scheduler_gaussian"
    assert settings["skillset_gaussian_sampling"] == "iid"
    assert settings["skillset_gaussian_include_mean"] is False
    assert settings["skillset_denoise_output"] == "pred_original_sample"
    assert settings["skillset_score_metric"] == "covariance_gated_cosine"
    assert settings["skillset_gmm_covariance"] == "diag"
    assert settings["skillset_min_effective_samples"] == 0.0
    assert settings["skillset_score_power"] == 2.0
    assert settings["skillset_terminal_mask_frames"] == 24
    assert settings["skillset_boundary_threshold_mode"] == "global_mean"
    assert settings["skillset_cpu_partition"] == "dell_cpu"
    assert settings["skillset_cpu_qos"] == "cpu_qos"
    assert settings["skillset_replan_interval"] == 5
    assert settings["skillset_nms_dist"] == 15
    assert "_gaussian_x0hat_globalmean_100p" in settings["skillset_seg_name"]


def test_gaussian_build_respects_explicit_probe_axes(tmp_path: Path):
    config = _config(tmp_path)
    config.update(skillset_mode="gaussian_x0hat", skillset_probe_exclude_indices=[7],
                  skillset_gripper_indices=[7], skillset_gripper_values=[0, 1])
    settings = build_data_settings(config)
    assert settings["skillset_probe_exclude_indices"] == "7"
    assert settings["skillset_probe_generation"] == "scheduler_gaussian"
    assert settings["skillset_gripper_indices"] == "7"
    assert settings["skillset_gripper_values"] == "0,1"
    config.pop('skillset_probe_exclude_indices')
    assert build_data_settings(config)["skillset_probe_exclude_indices"] == ""


def test_real_build_data_yaml_resolves_without_fsq_config():
    config = load_config(BUILD_DATA_CONFIG)
    settings = build_data_settings(config)

    assert settings["target_dataset"] == config["target_dataset"]
    assert settings["dp_policy"] == config["dp_run_name"]
    assert settings["dp_checkpoint"] == str(config["dp_checkpoint"])
    assert settings["skillset_mode"] == config["skillset_mode"]
    assert settings["skillset_probe_count"] == 96
    assert settings["skillset_replan_interval"] == 5
    assert settings["skillset_nms_dist"] == 15
    assert settings["skillset_boundary_threshold_mode"] == "global_mean"


def test_build_inherits_grounding_from_checkpoint_instead_of_yaml():
    config_text = BUILD_DATA_CONFIG.read_text()
    script = BUILD_DATA_SCRIPT.read_text()

    assert "skillset_proprio_grounding" not in config_text
    assert "SKILLSET_PROPRIO_GROUNDING" not in script
    assert "--proprio_grounding" not in script
    assert "inherited automatically from the DP checkpoint" in script
