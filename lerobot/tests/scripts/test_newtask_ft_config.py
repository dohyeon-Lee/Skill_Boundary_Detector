from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

import pytest

CONFIGS = Path(__file__).resolve().parents[2] / "skillVLA/libero/configs/train_skillVLA"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


VSA = _load("newtask_ft_vsa_config", CONFIGS / "FT/VSA/src/newtask_ft_vsa_config.py")
AUX = _load("terminator_train_config_newtask", CONFIGS / "PT/src/auxiliary/auxiliary_train_config.py")


def _dataset(root: Path, source: str, run: str, *, fsq=("fsq_run", "2000"), focus_uv=True, levels=(3, 3, 3)) -> Path:
    run_dir = root / "dataset/skillvla_dataset" / source / run
    (run_dir / "skillvla/meta").mkdir(parents=True)
    info = {
        "skill_fsq_levels": list(levels),
        "skill_pmax": 10,
        "skill_jitter_late_start_pmax": 5,
        "skill_observed_max_length": 171,
        "proprio_grounding": "episode_start_xyz",
        "features": {"observation.state": {"shape": [8]}, "action": {"shape": [7]}},
    }
    if focus_uv:
        (run_dir / "skill_focus_uv.npz").touch()
        info["skill_focus_uv_path"] = str(run_dir / "skill_focus_uv.npz")
        info["skill_focus_uv_normalization"] = "minus_one_to_one"
    (run_dir / "skillvla/meta/info.json").write_text(json.dumps(info))
    (run_dir / "FSQ.pt").touch()
    if fsq is not None:
        (run_dir / "fsq_source.json").write_text(
            json.dumps({"source_fsq_run_name": fsq[0], "source_fsq_checkpoint": fsq[1]})
        )
    return run_dir


def _checkpoint(root: Path, group: str, run: str, config: dict) -> Path:
    path = root / "outputs" / group / run / "checkpoints/050000/pretrained_model"
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config))
    (path / "model.safetensors").touch()
    (path / "policy_preprocessor.json").write_text("{}")
    return path


def test_vsa_dataloader_spawn_settings(tmp_path):
    config = _vsa_setup(tmp_path)
    config.setdefault("training", {})["dataloader"] = {
        "workers": 4, "persistent_workers": True,
        "multiprocessing_context": "spawn", "prefetch_factor": 2,
    }
    settings = VSA.build_settings(config)
    assert settings["num_workers"] == 4
    assert settings["dataloader_persistent_workers"] is True
    assert settings["dataloader_multiprocessing_context"] == "spawn"
    assert settings["dataloader_prefetch_factor"] == 2
    config["training"]["dataloader"]["workers"] = 0
    with pytest.raises(ValueError, match="persistent_workers requires"):
        VSA.build_settings(config)


def test_skill_prefix_ft_resolver_preserves_losses_and_freezes_action_head(tmp_path):
    config = _vsa_setup(tmp_path, label="uv_bspline_denoising_dualbottleneck_pi05vlm_9_9_noproprio_termbn_detach")
    path = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(path.read_text())
    source["visual_bridge_last_n_layers"] = 9
    path.write_text(json.dumps(source))
    config["adaptation"] = {"train_skill_prefix_only": True, "skill_flow_loss": True}
    settings = VSA.build_settings(config)
    assert settings["train_skill_prefix_only"] and settings["trainable_expert_layers"] == 9
    assert not settings["unfreeze_action_head"] and not settings["unfreeze_skill_layers"]
    assert settings["skill_flow_loss"] and settings["skill_flow_active"] and settings["visual_aux_loss"]
    assert "_skillprefix_skillbspline" in settings["run_name"]
    assert json.loads(path.read_text()) == source
    for conflict in ("freeze_expert", "freeze_skill_core", "full_unfreeze", "train_bridge_layers_and_head"):
        config["adaptation"][conflict] = True
        with pytest.raises(ValueError, match="train_skill_prefix_only"):
            VSA.build_settings(config)
        del config["adaptation"][conflict]


def _vsa_setup(tmp_path: Path, *, label="arch13_skill", **dataset_kwargs) -> dict:
    pt_run = _dataset(tmp_path, "pt_source", "FSQ333_pt")
    _dataset(tmp_path, "new_task", "FSQ333_ft", **dataset_kwargs)
    (tmp_path / "models/dino").mkdir(parents=True)
    checkpoint = _checkpoint(
        tmp_path,
        "skillVLA_stage1/VSA",
        "bs32_pt_run",
        {
            "type": "skill_expert",
            "architecture_label": label,
            "skill_fsq_levels": [3, 3, 3],
            "skill_vocab_size": 27,
            "skill_code_space_id": "FSQ333_pt",
            "proprio_grounding": "episode_start_xyz",
            "fsq_path": str(pt_run / "FSQ.pt"),
            "dino_model_path": "/other/machine/models/dino",
            "tokenizer_path": "/other/machine/models/tokenizer",
            "visual_bridge_last_n_layers": 1,
            "skill_flow_enabled": label.endswith(("_skill", "_skill_chunk")),
            "skill_flow_max_length": 186,
            "skill_flow_target": "canonical",
            "input_features": {"observation.state": {"shape": [8]}},
            "output_features": {"action": {"shape": [7]}},
        },
    )
    return {
        "project_root": str(tmp_path),
        "dataset_root": "dataset",
        "outputs_root": "outputs",
        "stage1_component": "VSA",
        "newtask_ft": True,
        "dataset": {"skillvla_root": "skillvla_dataset", "source": "new_task", "run": "FSQ333_ft"},
        "warm_start": {"vsa_checkpoint": str(checkpoint.relative_to(tmp_path))},
        "run": {"suffix": "t1"},
    }


def test_vsa_inherits_checkpoint_and_uses_new_dataset(tmp_path: Path) -> None:
    settings = VSA.build_settings(_vsa_setup(tmp_path))
    assert settings["architecture_label"] == "arch13_skill"
    assert settings["freeze_vision_encoder"] is False
    assert settings["transition_jitter_pmax"] == 10
    assert settings["transition_jitter_late_start_pmax"] == 5
    assert settings["dino_model_path"] == tmp_path / "models/dino"
    assert settings["fsq_path"] == tmp_path / "dataset/skillvla_dataset/new_task/FSQ333_ft/FSQ.pt"
    assert settings["run_name"] == "bs32_pt_run_50k_new_task_ft_bs32_t1"
    assert settings["output_dir"].parent == tmp_path / "outputs/skillVLA_FT/VSA"


@pytest.mark.parametrize("component", ["VSA", "Predictor"])
@pytest.mark.parametrize("variant", ["percent", "directional", "disabled", "overflow", "legacy_override"])
def test_ft_inherits_transition_randomization_from_its_checkpoint(tmp_path, component, variant):
    resolver = VSA if component == "VSA" else AUX
    config = _vsa_setup(tmp_path) if component == "VSA" else _aux_setup(tmp_path, component)
    checkpoint = Path(config["warm_start"][f"{component.lower()}_checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = tmp_path / checkpoint
    policy_path = checkpoint / "config.json"
    policy = json.loads(policy_path.read_text())
    if component == "Predictor":
        policy.update(AUX._predictor_contract({"skill_predictor": {"spatial_target": "uv"}}))
    source = {
        "transition_jitter_pmax": 0,
        "transition_jitter_pmax_percent": 25.0,
        "transition_jitter_preserve_gripper": True,
        "transition_jitter_distribution": "uniform",
        **{f"transition_jitter_{direction}_pmax": 0 for direction in
           ("early_start", "late_start", "early_end", "late_end")},
    }
    info_path = tmp_path / "dataset/skillvla_dataset/new_task/FSQ333_ft/skillvla/meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(skill_jitter_max_percent=35.0, skill_jitter_gripper_validity=True)
    info_path.write_text(json.dumps(info))
    if variant == "directional":
        source.update(transition_jitter_pmax=7, transition_jitter_pmax_percent=0.0,
                      transition_jitter_late_start_pmax=3,
                      transition_jitter_early_end_pmax=7,
                      transition_jitter_early_start_pmax=-1)
    elif variant == "disabled":
        source.update(transition_jitter_pmax_percent=0.0, transition_jitter_preserve_gripper=False)
    elif variant == "overflow":
        source["transition_jitter_pmax_percent"] = 40.0
    elif variant == "legacy_override":
        config["transition_randomization"] = {"enabled": False}
    policy.update(source)
    policy_path.write_text(json.dumps(policy))
    if variant == "overflow":
        with pytest.raises(ValueError, match="exceeds the built maximum"):
            resolver.build_settings(config)
        return
    settings = resolver.build_settings(config)
    if variant in {"disabled", "legacy_override"}:
        assert settings["transition_jitter_pmax"] == 0
        assert settings["transition_jitter_pmax_percent"] == 0.0
        assert settings["transition_jitter_preserve_gripper"] is False
    elif variant == "directional":
        assert settings["transition_jitter_pmax"] == 7
        assert settings["transition_jitter_early_start_pmax"] == 7
        assert settings["transition_jitter_late_start_pmax"] == 3
        assert settings["transition_jitter_late_end_pmax"] == 0
        assert settings["transition_jitter_pmax_percent"] == 0.0
        assert settings["transition_jitter_distribution"] == "uniform"
    else:
        for key, value in source.items():
            assert settings[key] == value
    assert json.loads(policy_path.read_text()) == policy


def test_vsa_appends_common_suffix_after_component_suffix(tmp_path: Path) -> None:
    config = _vsa_setup(tmp_path)
    config["run"]["common_suffix"] = "shared"

    settings = VSA.build_settings(config)

    assert settings["run_name"].endswith("_t1_shared")


@pytest.mark.parametrize("label", [
    "both_3", "fullskill_bspline_3_firstlayer", "fullskill_bspline_3_lastlayer",
    "fullskill_bspline_3_lastlayer_lastvis", "fullskill_bspline_3_lastlayer_lastvis_first",
    "fullskill_bspline_3_lastlayer_lastvis_last",
    "fullskill_bspline_3_firstlayer_lastvis", "fullskill_bspline_3_firstlayer_lastvis_first",
    "fullskill_bspline_3_firstlayer_lastvis_last",
    "fullskill_bspline_3_lastlayer_lastvis_current",
    "fullskill_bspline_3_lastlayer_lastvis_current_preskill",
    "fullskill_bspline_3_lastlayer_lastvis_current_none",
    "uv_fullskill_bspline_3_lastlayer_lastvis",
    "uv_fullskill_bspline_3_lastlayer_lastvis_current",
    "uv_fullskill_bspline_3_lastlayer_lastvis_current_preskill",
    "uv_fullskill_bspline_3_lastlayer_lastvis_current_none",
    "uv_fullskill_bspline_3_lastlayer_lastvis_diffaux",
    "uv_fullskill_bspline_3_lastlayer_lastvis_current_diffaux",
    "uv_fullskill_bspline_3_lastlayer_lastvis_current_preskill_diffaux",
    "uv_fullskill_bspline_3_lastlayer_lastvis_current_none_diffaux",
    "uv_bspline_lastlayer_current_preskill_diffaux",
    "uv_bspline_lastlayer_current_preskill_diffaux2_detach",
    "uv_bspline_lastlayer_current_preskill_diffaux2_attach",
    "uv_bspline_lastlayer_current_preskill_diffaux2_detach_topw1",
    "uv_bspline_lastlayer_current_preskill_diffaux2_attach_topw1",
])
@pytest.mark.parametrize("destination,keep", [("scratch2", 1), ("scratch", 2), ("scratch2", -1)])
def test_vsa_archive_settings_are_opt_in_and_preserve_training_contract(tmp_path, label, destination, keep):
    config = _vsa_setup(tmp_path, label=label)
    config["training"] = {"schedule": {"steps": 10000, "save_every": 1000}}
    baseline = VSA.build_settings(config)
    assert baseline["checkpoint_archive"] == ""
    assert baseline["keep_checkpoints"] == -1

    config["training"].update(checkpoint_archive=destination, keep_checkpoints=keep)
    settings = VSA.build_settings(config)

    assert settings["checkpoint_archive"] == destination
    assert settings["keep_checkpoints"] == keep
    assert settings["steps"] == 10000 and settings["save_freq"] == 1000
    assert {key for key in settings if settings[key] != baseline[key]} == {
        key for key, value in {"checkpoint_archive": destination, "keep_checkpoints": keep}.items()
        if value != baseline[key]
    }


@pytest.mark.parametrize("keep,destination", [
    (0, "scratch2"), (-2, "scratch2"), (True, "scratch2"), (1.5, "scratch2"),
    ("1", "scratch2"), (None, "scratch2"), (1, "local"),
])
def test_vsa_rejects_unsafe_checkpoint_retention(tmp_path, keep, destination):
    config = _vsa_setup(tmp_path)
    config["training"] = {"checkpoint_archive": destination, "keep_checkpoints": keep}
    with pytest.raises(ValueError, match="checkpoint"):
        VSA.build_settings(config)


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("archive_enabled", [False, True])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_vsa_launcher_passes_archive_settings_on_fresh_and_resumed_runs(resume, archive_enabled, checkpointing):
    script = (CONFIGS / "FT/VSA/src/train.sbatch").read_text()
    match = re.search(r"(?ms)^TRAIN_ARGS\+=\(\n.*?^\)", script)
    assert match is not None
    # The common append must be outside/after the fresh-vs-resume conditional.
    setup_end = script.index("# Operational settings")
    assert script[:setup_end].rstrip().endswith("fi")
    assert match.start() > setup_end
    assert match.end() < script.index("PYTORCH_ALLOC_CONF=")
    env = dict(os.environ)
    env.pop("CHECKPOINT_ARCHIVE", None)
    env.pop("KEEP_CHECKPOINTS", None)
    env.pop("PROTECT_CHECKPOINTS", None)
    env['GRADIENT_CHECKPOINTING'] = str(checkpointing).lower()
    env.update(BATCH_SIZE='16', NUM_WORKERS='8', DATALOADER_PREFETCH_FACTOR='4',
               DATALOADER_PERSISTENT_WORKERS='false')
    if archive_enabled:
        env.update(CHECKPOINT_ARCHIVE="scratch2", KEEP_CHECKPOINTS="1")
    initial = "--resume=true" if resume else "--policy.path=/source/pretrained_model"
    result = subprocess.run(
        ["bash", "-c", f"set -eu\nTRAIN_ARGS=({initial})\n{match.group()}\nprintf '%s\\0' \"${{TRAIN_ARGS[@]}}\""],
        env=env, capture_output=True, text=True, check=True,
    )
    assert result.stdout.split("\0")[:-1] == [
        initial,
        "--batch_size=16",
        "--num_workers=8",
        "--dataloader_persistent_workers=false",
        "--dataloader_prefetch_factor=4",
        *['--policy.' + name + '=' + str(checkpointing).lower() for name in (
            'gradient_checkpointing', 'action_expert_checkpointing', 'skill_planner_checkpointing',
            'vlm_checkpointing', 'vision_checkpointing')],
        "--checkpoint_archive=" + ("scratch2" if archive_enabled else ""),
        "--keep_checkpoints=" + ("1" if archive_enabled else "-1"),
        "--protect_checkpoints=[]",
    ]


def test_vsa_vision_only_checkpointing_reaches_launcher(tmp_path):
    config = _vsa_setup(tmp_path)
    config.setdefault('training', {})['gradient_checkpointing'] = {'vision': True}
    settings = VSA.build_settings(config)
    assert settings['gradient_checkpointing'] is False
    assert settings['vision_checkpointing'] == 'true'
    for name in ('action_expert', 'skill_planner', 'vlm'):
        assert settings[name + '_checkpointing'] == 'false'
    script = (CONFIGS / 'FT/VSA/src/train.sbatch').read_text()
    match = re.search(r'(?ms)^TRAIN_ARGS\+=\(\n.*?^\)', script)
    env = {**os.environ, **{key.upper(): str(value).lower() for key, value in settings.items()}}
    result = subprocess.run(
        ['bash', '-c', 'set -eu\nTRAIN_ARGS=()\n' + match.group() + '\nprintf "%s\\n" "${TRAIN_ARGS[@]}"'],
        env=env, capture_output=True, text=True, check=True,
    )
    assert '--policy.vision_checkpointing=true' in result.stdout.splitlines()
    for name in ('gradient', 'action_expert', 'skill_planner', 'vlm'):
        assert '--policy.' + name + '_checkpointing=false' in result.stdout.splitlines()








def test_vsa_ft_local_retention_resolves_protected_steps_without_archiving(tmp_path):
    config = _vsa_setup(tmp_path)
    config['training'] = {'checkpoint_archive': '', 'keep_checkpoints': 1,
                          'protect_checkpoints': [10000, 3000, 5000, 3000]}
    settings = VSA.build_settings(config)
    assert settings['keep_checkpoints'] == 1
    assert json.loads(settings['protect_checkpoints']) == [3000, 5000, 10000]
    assert settings['checkpoint_archive'] == ''
    config['training']['checkpoint_archive'] = 'scratch2'
    with pytest.raises(ValueError, match='without checkpoint_archive'):
        VSA.build_settings(config)


@pytest.mark.parametrize("variant", range(1, 7))
@pytest.mark.parametrize("family", ["direct", "residual"])
@pytest.mark.parametrize("dgd", [False, True])
@pytest.mark.parametrize("bridge_layers", [1, 9])
def test_direct_patch_ft_inherits_window_checkpoint(tmp_path, variant, family, dgd, bridge_layers):
    label = f"{family}_patch_{variant}" + ("_dGD" if dgd else "")
    config = _vsa_setup(tmp_path, label=label)
    checkpoint = tmp_path / config["warm_start"]["vsa_checkpoint"]
    path = checkpoint / "config.json"
    source = json.loads(path.read_text())
    source.update(architecture_revision=f"layerwise_cond_bottleneck_{family}_patch_v1",
                  visual_bridge_last_n_layers=bridge_layers,
                  skill_flow_enabled=True, skill_flow_target="residual_window",
                  skill_flow_state_conditioned=True, skill_flow_max_length=40,
                  chunk_size=10, n_action_steps=10)
    path.write_text(json.dumps(source))
    settings = VSA.build_settings(config)
    assert settings["architecture_label"] == label
    assert settings["trainable_expert_layers"] == bridge_layers
    assert settings["unfreeze_action_head"] is False
    assert settings["unfreeze_skill_layers"] is False
    assert settings["full_unfreeze"] is False
    assert settings["skill_flow_active"] is False  # default FT freezes the base/head
    assert json.loads(path.read_text())["skill_flow_max_length"] == 40


@pytest.mark.parametrize("label", ["arch0_skill", "arch3_skill", "arch1_skill_chunk"])
def test_vsa_rejects_shared_route_architectures(tmp_path: Path, label: str) -> None:
    with pytest.raises(ValueError, match="shared-route Arch0--Arch3"):
        VSA.build_settings(_vsa_setup(tmp_path, label=label))


@pytest.mark.parametrize("label", ["arch4_skill", "arch10_1_skill", "arch12_2_skill", "arch8_1_skill", "arch14_skill", "arch15_skill", "arch16_skill", "arch17_skill", "arch18_skill", "arch16_align_skill", "arch17_align_skill", "arch18_align_skill", "arch18_align_norm_skill", "arch19_skill", "arch20_skill"])
def test_vsa_accepts_core_exit_architectures(tmp_path: Path, label: str) -> None:
    assert VSA.build_settings(_vsa_setup(tmp_path, label=label))["architecture_label"] == label


@pytest.mark.parametrize(
    "label",
    ["wristonly_1", "both_2", "wristonly_lit_3", "both_lit_5", "future_core_exit_v1"],
)
def test_vsa_does_not_require_new_core_exit_names_in_a_second_allow_list(
    tmp_path: Path, label: str
) -> None:
    assert VSA.build_settings(_vsa_setup(tmp_path, label=label))["architecture_label"] == label


def test_vsa_rejects_different_fsq_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="different FSQ model"):
        VSA.build_settings(_vsa_setup(tmp_path, fsq=("other_fsq", "2000")))


def test_vsa_requires_focus_uv_for_spatial_architectures(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="skill_focus_uv"):
        VSA.build_settings(_vsa_setup(tmp_path, focus_uv=False))
    assert VSA.build_settings(_vsa_setup(tmp_path / "b", label="arch4_skill", focus_uv=False))


@pytest.mark.parametrize("label", ["arch7_skill", "arch18_align", "both_lit_4_dedicated", "fullskill_2"])
def test_vsa_xyz_only_ft_accepts_dataset_without_uv(tmp_path, label):
    settings = VSA.build_settings(_vsa_setup(tmp_path, label=label, focus_uv=False))
    assert settings["architecture_label"] == label


@pytest.mark.parametrize("label", ["both_3", "direct_patch_2", "fullskill_1"])
def test_vsa_top_patch_ft_still_requires_uv(tmp_path, label):
    with pytest.raises(FileNotFoundError, match="skill_focus_uv"):
        VSA.build_settings(_vsa_setup(tmp_path, label=label, focus_uv=False))


def test_vsa_rejects_model_sections_in_yaml(tmp_path: Path) -> None:
    config = _vsa_setup(tmp_path)
    config["architecture"] = {"name": "arch13_skill"}
    with pytest.raises(ValueError, match="inherits the model contract"):
        VSA.build_settings(config)


def _aux_setup(tmp_path: Path, component: str, **dataset_kwargs) -> dict:
    pt_run = _dataset(tmp_path, "pt_source", "FSQ333_pt")
    _dataset(tmp_path, "new_task", "FSQ333_ft", **dataset_kwargs)
    tokenizer = tmp_path / "models/tokenizer"
    tokenizer.mkdir(parents=True)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (tokenizer / name).write_text("{}")
    common = {
        "type": "skill_aux",
        "skill_fsq_levels": [3, 3, 3],
        "skill_vocab_size": 27,
        "skill_code_space_id": "FSQ333_pt",
        "fsq_path": str(pt_run / "FSQ.pt"),
        "training_batch_size": 16,
        "dataset_source_lineage": ["pt_source"],
        "run_suffix_lineage": [],
        "tokenizer_path": "models/tokenizer",
    }
    predictor = _checkpoint(
        tmp_path, "skillVLA_stage1/Predictor", "p",
        {**common, "train_skill_predictor": True,
         **AUX._predictor_contract({'skill_predictor': {'spatial_target': 'uv'}})},
    )
    terminator = _checkpoint(
        tmp_path, "skillVLA_stage1/Terminator", "t",
        {
            **common,
            "train_terminator": True,
            "terminator_context": "none",
            "terminator_arch": "fusion",
            "terminator_vision_backbone": "dino",
            "terminator_freeze_vision_encoder": True,
            "terminator_termination_only": True,
        },
    )
    return {
        "project_root": str(tmp_path),
        "dataset_root": "dataset",
        "outputs_root": "outputs",
        "stage1_component": component,
        "newtask_ft": True,
        "mode": "ft",
        "dataset": {"skillvla_root": "skillvla_dataset", "source": "new_task", "run": "FSQ333_ft"},
        "warm_start": {
            "vsa_checkpoint": "unused",
            "predictor_checkpoint": str(predictor),
            "terminator_checkpoint": str(terminator),
        },
    }


@pytest.mark.parametrize('component', ['VSA', 'Predictor', 'Terminator'])
def test_ft_episode_limit_is_ordered_and_has_its_own_output(tmp_path, component):
    import pandas as pd

    resolver = VSA if component == 'VSA' else AUX
    cfg = _vsa_setup(tmp_path) if component == 'VSA' else _aux_setup(tmp_path, component)
    if component == 'Predictor':
        checkpoint = Path(cfg['warm_start']['predictor_checkpoint']) / 'config.json'
        source = json.loads(checkpoint.read_text())
        source.update(AUX._predictor_contract({'skill_predictor': {'spatial_target': 'uv'}}))
        checkpoint.write_text(json.dumps(source))
    cfg['dataset']['n_episodes'] = 'all'
    full = resolver.build_settings(cfg)
    assert json.loads(full['dataset_episodes']) is None
    metadata = full['skillvla_dataset_dir'] / 'meta/episodes/chunk-000'
    metadata.mkdir(parents=True)
    # Deliberately shuffled, non-contiguous IDs: select metadata order by ID,
    # rather than assuming range(N) or taking parquet row order.
    ids = [42, 0, 19, 2, 7, 15, 18, 23, 31, 35, 39, 40]
    pd.DataFrame({'episode_index': ids}).to_parquet(metadata / 'file-000.parquet')
    cfg['dataset']['n_episodes'] = 10
    limited = resolver.build_settings(cfg)
    assert json.loads(limited['dataset_episodes']) == sorted(ids)[:10]
    assert '_ep10' in limited['run_name']
    assert limited['output_dir'] != full['output_dir']
    cfg['dataset']['episode_ids'] = [42, 7]
    selected = resolver.build_settings(cfg)
    assert json.loads(selected['dataset_episodes']) == [7, 42]
    assert '_ep2_ids' in selected['run_name']
    cfg['dataset']['episode_ids'] = [19, 7]
    other = resolver.build_settings(cfg)
    assert selected['output_dir'] != other['output_dir']
    cfg['dataset']['episode_ids'] = [7, 42]
    assert resolver.build_settings(cfg)['output_dir'] == selected['output_dir']
    cfg['dataset']['episode_ids'] = []
    cfg['dataset']['n_episodes'] = 13
    with pytest.raises(ValueError, match='exceeds the 12 available episodes'):
        resolver.build_settings(cfg)


@pytest.mark.parametrize('ids,message', [([0, 0], 'unique'), ([True], 'unique'), ([99], 'unavailable')])
def test_explicit_episode_selection_rejects_invalid_or_missing_ids(tmp_path, ids, message):
    import pandas as pd

    metadata = tmp_path / 'meta/episodes'
    metadata.mkdir(parents=True)
    pd.DataFrame({'episode_index': [0, 7]}).to_parquet(metadata / 'file.parquet')
    with pytest.raises(ValueError, match=message):
        VSA.resolve_training_episodes({'dataset': {'episode_ids': ids}}, tmp_path)


def _per_task_metadata(dataset, *, statistics=True):
    import pandas as pd

    # Interleaved global IDs and non-contiguous task IDs expose mistakes that
    # assume contiguous per-task episodes or use the outer list index as task ID.
    pairs = pd.DataFrame({
        'episode_index': [90, 31, 4, 40, 8, 3, 21, 50, 12],
        'task_index': [9, 7, 2, 9, 7, 2, 7, 9, 2],
    })
    metadata = pairs[['episode_index']].copy()
    if statistics:
        for bound in ('min', 'max'):
            metadata[f'stats/task_index/{bound}'] = [[task] for task in pairs['task_index']]
    directory = dataset / 'meta/episodes'
    directory.mkdir(parents=True, exist_ok=True)
    metadata.to_parquet(directory / 'file.parquet')
    if not statistics:
        (dataset / 'data').mkdir()
        # Multiple frames per episode must not count as multiple episodes.
        pd.concat([pairs, pairs]).to_parquet(dataset / 'data/file.parquet')


@pytest.mark.parametrize('component', ['VSA', 'Predictor', 'Terminator'])
def test_ft_selects_each_task_and_keeps_selection_in_output_name(tmp_path, component):
    resolver = VSA if component == 'VSA' else AUX
    cfg = _vsa_setup(tmp_path) if component == 'VSA' else _aux_setup(tmp_path, component)
    if component == 'Predictor':
        checkpoint = Path(cfg['warm_start']['predictor_checkpoint']) / 'config.json'
        source = json.loads(checkpoint.read_text())
        source.update(AUX._predictor_contract({'skill_predictor': {'spatial_target': 'uv'}}))
        checkpoint.write_text(json.dumps(source))
    dataset = resolver.build_settings(cfg)['skillvla_dataset_dir']
    _per_task_metadata(dataset)
    cfg['dataset'].update(episode_selection='per_task', n_episodes=1, episode_ids=[])
    first = resolver.build_settings(cfg)
    assert json.loads(first['dataset_episodes']) == [3, 8, 40]
    assert '_ep1_pertask' in first['run_name']

    # Local ordinals, not global IDs; [] deliberately omits one task.
    cfg['dataset']['episode_ids'] = [[2, 0], [], [1]]
    explicit = resolver.build_settings(cfg)
    assert json.loads(explicit['dataset_episodes']) == [3, 12, 50]
    assert '_epselect_pertask_ids' in explicit['run_name']
    assert explicit['output_dir'] != first['output_dir']
    cfg['dataset']['episode_ids'] = [[0, 2], [], [1]]
    assert resolver.build_settings(cfg)['output_dir'] == explicit['output_dir']
    cfg['dataset']['episode_ids'] = [[0, 1], [], [1]]
    assert resolver.build_settings(cfg)['output_dir'] != explicit['output_dir']

    cfg['dataset'].update(n_episodes='all', episode_ids=[])
    assert json.loads(resolver.build_settings(cfg)['dataset_episodes']) is None


@pytest.mark.parametrize('statistics', [True, False])
def test_per_task_selection_sorts_actual_episode_ids(tmp_path, statistics):
    _per_task_metadata(tmp_path, statistics=statistics)
    cfg = {'dataset': {'episode_selection': 'per_task', 'n_episodes': 2}}
    assert VSA.resolve_training_episodes(cfg, tmp_path) == [3, 4, 8, 21, 40, 50]


@pytest.mark.parametrize('options,message', [
    ({'episode_ids': [0, 1, 2]}, 'one list'),
    ({'episode_ids': [[0], [0]]}, 'one list per task'),
    ({'episode_ids': [[0, 0], [0], [0]]}, 'unique'),
    ({'episode_ids': [[True], [0], [0]]}, 'unique'),
    ({'episode_ids': [[3], [0], [0]]}, 'task 2 has 3 episodes'),
    ({'episode_ids': [[], [], []]}, 'no training episodes'),
    ({'n_episodes': 4}, 'exceeds task 2'),
    ({'n_episodes': 0}, 'positive integer'),
])
def test_invalid_per_task_selection_fails_before_submission(tmp_path, options, message):
    _per_task_metadata(tmp_path)
    cfg = {'dataset': {'episode_selection': 'per_task', 'n_episodes': 1, **options}}
    with pytest.raises(ValueError, match=message):
        VSA.resolve_training_episodes(cfg, tmp_path)


@pytest.mark.parametrize(
    ("component", "trained", "skipped"),
    [("Predictor", "train_skill_predictor", "train_terminator"),
     ("Terminator", "train_terminator", "train_skill_predictor")],
)
def test_aux_component_uses_only_its_checkpoint(tmp_path: Path, component, trained, skipped) -> None:
    settings = AUX.build_settings(_aux_setup(tmp_path, component))
    assert settings[trained] is True and settings[skipped] is False
    assert settings["initialization_mode"] == "ft"
    # The new run tag differs, but the shared FSQ model keeps the code space.
    assert settings["skill_code_space_id"] == "FSQ333_pt"
    assert json.loads(settings["dataset_source_lineage"]) == ["pt_source", "new_task"]
    assert settings["output_dir"].parent == tmp_path / "outputs/skillVLA_FT" / component


def test_aux_rejects_different_fsq_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="different FSQ model"):
        AUX.build_settings(_aux_setup(tmp_path, "Predictor", fsq=("other", "1")))


def test_aux_can_skip_fsq_verification(tmp_path: Path) -> None:
    config = _aux_setup(tmp_path, "Terminator", fsq=None)
    with pytest.raises(FileNotFoundError, match="fsq_source.json"):
        AUX.build_settings(config)
    config["fsq"] = {"verify_source": False}
    assert AUX.build_settings(config)["skill_code_space_id"] == "FSQ333_pt"


@pytest.mark.parametrize("change", [None, "different_codebook", "modified_bytes", "modified_contract", "checkpoint_identity"])
def test_aux_droid_verified_fsq_provenance_survives_cluster_relocation(tmp_path, change):
    import hashlib
    runs = tmp_path / 'dataset_DROID/skillvla'
    original, target = runs / 'play/PT', runs / 'coffee/FT'
    identity = hashlib.sha256(b'original FSQ weights').hexdigest()
    for folder in (original, target):
        folder.mkdir(parents=True)
        weights = b'different FSQ weights' if change == 'different_codebook' and folder == target else b'original FSQ weights'
        digest = hashlib.sha256(weights).hexdigest()
        (folder/'FSQ.pt').write_bytes(weights)
        contract = json.dumps(dict(format='droid_skillvla_v2', fsq_sha256=digest))
        (folder/'build_contract.json').write_text(contract)
        (folder/'build_verified.json').write_text(json.dumps(dict(verified=True,
            contract_sha256=hashlib.sha256(contract.encode()).hexdigest(), fsq_sha256=digest,
            artifacts={'FSQ.pt': digest})))
    if change == 'modified_bytes':
        (target/'FSQ.pt').write_bytes(b'changed after build')
    if change == 'modified_contract':
        (target/'build_contract.json').write_text((target/'build_contract.json').read_text()+' ')
    source = dict(skill_code_space_id='0'*64 if change == 'checkpoint_identity' else identity,
                  fsq_path='/another/cluster/dataset_DROID/skillvla/play/PT/FSQ.pt')
    if change:
        with pytest.raises(ValueError):
            AUX.newtask_ft_code_space_id(source, tmp_path/'checkpoint', target)
    else:
        assert AUX.newtask_ft_code_space_id(source, tmp_path/'checkpoint', target) == identity


def test_shipped_yaml_layers_resolve_common_file() -> None:
    from_loader = VSA.load_stage1_component_config(CONFIGS / "FT/VSA/vsa_ft_config.yaml")
    assert from_loader["stage1_component"] == "VSA"
    assert from_loader["dataset"]["source"]
    assert "vsa_checkpoint" in from_loader["warm_start"]
    for name in ("Predictor/predictor_ft_config.yaml",):
        merged = VSA.load_stage1_component_config(CONFIGS / "FT" / name)
        assert merged["mode"] == "ft" and merged["newtask_ft"] is True
        assert "stage1_common" not in merged and "newtask_ft_common" not in merged


def test_vsa_rebases_fsq_path_recorded_on_another_cluster(tmp_path: Path) -> None:
    config = _vsa_setup(tmp_path)
    checkpoint = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    saved = json.loads(checkpoint.read_text())
    saved["fsq_path"] = "/data1/other/dataset_filtered/skillvla_dataset/pt_source/FSQ333_pt/FSQ.pt"
    checkpoint.write_text(json.dumps(saved))
    assert VSA.build_settings(config)["architecture_label"] == "arch13_skill"


@pytest.mark.parametrize(("step", "label"), [("170000", "170k"), ("085000", "85k"), ("001500", "001500"), ("best", "best")])
def test_vsa_step_label(step: str, label: str) -> None:
    assert VSA._step_label(step) == label
















def test_aux_checkpoint_under_the_wrong_group_is_relocated(tmp_path: Path) -> None:
    config = _aux_setup(tmp_path, "Terminator")
    real = Path(config["warm_start"]["terminator_checkpoint"])
    legacy_run = tmp_path / "outputs/skillVLA_terminator/t"
    legacy_run.parent.mkdir(parents=True)
    real.parents[2].rename(legacy_run)  # the run really lives in the legacy group
    settings = AUX.build_settings(config)  # yaml still says skillVLA_stage1/Terminator/t
    assert settings["terminator_checkpoint_path"] == legacy_run / "checkpoints/050000/pretrained_model"


def test_warm_start_accepts_run_and_checkpoint_selectors(tmp_path: Path) -> None:
    vsa = _vsa_setup(tmp_path / "vsa")
    vsa["warm_start"] = {"vsa_checkpoint": {"run": "bs32_pt_run", "checkpoint": "last"}}
    settings = VSA.build_settings(vsa)
    assert settings["vsa_checkpoint_path"].parts[-4:] == ("bs32_pt_run", "checkpoints", "050000", "pretrained_model")
    assert "_50k_" in settings["run_name"]  # "last" resolved to the concrete step

    aux = _aux_setup(tmp_path / "aux", "Terminator")
    legacy_run = tmp_path / "aux/outputs/skillVLA_terminator/t"
    legacy_run.parent.mkdir(parents=True)
    Path(aux["warm_start"]["terminator_checkpoint"]).parents[2].rename(legacy_run)
    aux["warm_start"] = {
        "vsa_checkpoint": {"run": "ignored", "checkpoint": "1"},
        "predictor_checkpoint": {"run": "", "checkpoint": ""},
        "terminator_checkpoint": {"run": "t", "checkpoint": "050000"},
    }
    resolved = AUX.build_settings(aux)
    assert resolved["terminator_checkpoint_path"] == legacy_run / "checkpoints/050000/pretrained_model"

    aux["warm_start"]["terminator_checkpoint"] = {"run": "missing", "checkpoint": "050000"}
    with pytest.raises(FileNotFoundError, match="not found in"):
        AUX.build_settings(aux)
    aux["warm_start"]["terminator_checkpoint"] = {"run": "a/b", "checkpoint": "1"}
    with pytest.raises(ValueError, match="names, not paths"):
        AUX.build_settings(aux)


def test_vsa_removed_choices_are_fixed_but_old_default_snapshots_still_load(tmp_path: Path) -> None:
    config = _vsa_setup(tmp_path)
    base = VSA.build_settings(config)
    assert base["freeze_vision_encoder"] is False
    assert base["unfreeze_action_head"] is False
    assert base["full_unfreeze"] is False
    assert base["dsbc_enabled"] is False
    config["adaptation"] = {
        "train_dino": False,
        "dino_lr_scale": 1.0,
        "unfreeze_action_head": False,
        "full_unfreeze": False,
        "skill_flow_loss": False,
        "dsbc": False,
    }
    assert VSA.build_settings(config)["run_name"] == base["run_name"]
    for key, value in (
        ("unfreeze_action_head", True),
        ("dsbc", True),
    ):
        config["adaptation"] = {key: value}
        with pytest.raises(ValueError, match="no longer a standalone VSA FT choice"):
            VSA.build_settings(config)
    config["adaptation"] = {"normalization": "dataset"}
    with pytest.raises(ValueError, match="Unsupported adaptation settings"):
        VSA.build_settings(config)


@pytest.mark.parametrize("label", [
    "uv_bspline_skill_denoising_none", "uv_bspline_skill_denoising_none_nouv",
    "uv_bspline_skill_denoising_none_wovis", "uv_bspline_skill_denoising_none_wovis_nouv",
])
@pytest.mark.parametrize("scale", [1.0, 0.1])
def test_frozen_expert_can_train_dino_without_changing_other_ft_choices(tmp_path, label, scale):
    config = _vsa_setup(tmp_path, label=label)
    config["adaptation"] = {"freeze_expert": True, "skill_flow_loss": True, "visual_aux_loss": True, "train_dino": False}
    frozen = VSA.build_settings(config)
    config["adaptation"].update(train_dino=True, dino_lr_scale=scale)
    before = json.loads(json.dumps(config))
    trained = VSA.build_settings(config)
    assert not trained["freeze_vision_encoder"]
    assert trained["freeze_expert"] and trained["trainable_expert_layers"] == 0
    assert not trained["unfreeze_action_head"] and not trained["unfreeze_skill_layers"]
    assert trained["visual_aux_loss"] and trained["gradient_checkpointing"] is False
    assert trained["skill_flow_active"] is ("_wovis" not in label)
    assert trained["dino_lr_scale"] == scale
    assert trained["run_name"] == frozen["run_name"]
    changed = {k for k in trained if trained[k] != frozen[k]}
    assert changed == {"freeze_vision_encoder"} | ({"dino_lr_scale"} if scale != 1 else set())
    assert config == before


@pytest.mark.parametrize("scale", [0, -0.1])
def test_vsa_rejects_nonpositive_dino_lr_scale(tmp_path, scale):
    config = _vsa_setup(tmp_path)
    config["adaptation"] = {"train_dino": True, "dino_lr_scale": scale}
    with pytest.raises(ValueError, match="dino_lr_scale must be positive"):
        VSA.build_settings(config)


@pytest.mark.parametrize("label", ["vanila", "vanila_nouv", "vanila_last", "vanila_nouv_last"])
def test_vanila_ft_freezes_expert_but_trains_dino_without_fullskill_route(tmp_path, label):
    config = _vsa_setup(tmp_path, label=label)
    path = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(path.read_text())
    source["visual_bridge_last_n_layers"] = 1 if label.endswith("_last") else 18
    path.write_text(json.dumps(source))
    config["adaptation"] = {"freeze_expert": True, "train_dino": True,
                            "skill_flow_loss": False, "visual_aux_loss": True}
    s = VSA.build_settings(config)
    assert s["freeze_expert"] and s["trainable_expert_layers"] == 0
    assert not s["freeze_vision_encoder"] and s["visual_aux_loss"]
    assert not s["unfreeze_action_head"] and not s["unfreeze_skill_layers"]
    assert not s["full_unfreeze"] and not s["skill_flow_loss"] and not s["skill_flow_active"]
    assert s["run_name"].endswith("_frozenexpert_t1")
    assert json.loads(path.read_text()) == source


@pytest.mark.parametrize("label", [
    "uv_bspline_skill_denoising_none", "uv_bspline_skill_denoising_none_nouv",
    "uv_bspline_skill_denoising_none_wovis", "uv_bspline_skill_denoising_none_wovis_nouv",
])
@pytest.mark.parametrize("skill_loss", [False, True])
@pytest.mark.parametrize("train_dino", [False, True])
def test_vsa_full_unfreeze_preserves_all_requested_losses_and_dino_choice(tmp_path, label, skill_loss, train_dino):
    config = _vsa_setup(tmp_path, label=label)
    config["adaptation"] = {"full_unfreeze": True, "train_dino": train_dino,
                            "skill_flow_loss": skill_loss, "visual_aux_loss": True}
    s = VSA.build_settings(config)
    assert s["full_unfreeze"] and s["trainable_expert_layers"] == 18
    assert not s["freeze_expert"] and not s["freeze_skill_core"]
    assert not s["unfreeze_action_head"] and not s["unfreeze_skill_layers"]
    assert s["freeze_vision_encoder"] is (not train_dino)
    assert s["skill_flow_loss"] is skill_loss and s["skill_flow_active"] is skill_loss
    assert s["visual_aux_loss"] and not s["dsbc_enabled"]
    assert "_full" in s["run_name"] and ("_skillbspline" in s["run_name"]) is skill_loss
    assert "_dino_" not in s["run_name"]


@pytest.mark.parametrize("conflict", ["freeze_expert", "freeze_skill_core"])
def test_vsa_full_unfreeze_rejects_conflicting_freeze_modes(tmp_path, conflict):
    config = _vsa_setup(tmp_path, label="uv_bspline_skill_denoising_none")
    config["adaptation"] = {"full_unfreeze": True, conflict: True}
    with pytest.raises(ValueError, match="full_unfreeze cannot be combined"):
        VSA.build_settings(config)


def test_vsa_skill_flow_variants_need_a_dataset_that_fits_the_horizon(tmp_path: Path) -> None:
    # A checkpoint without a skill-flow route cannot enable the sole switch.
    plain = _vsa_setup(tmp_path / "plain", label="arch13")
    plain["adaptation"] = {"skill_flow_loss": True}
    with pytest.raises(ValueError, match="skill_flow_enabled=true"):
        VSA.build_settings(plain)

    config = _vsa_setup(tmp_path / "long")
    config["adaptation"] = {"skill_flow_loss": True}
    info = tmp_path / "long/dataset/skillvla_dataset/new_task/FSQ333_ft/skillvla/meta/info.json"
    meta = json.loads(info.read_text()); meta["skill_observed_max_length"] = 300
    info.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="does not fit"):
        VSA.build_settings(config)


def test_vsa_skill_flow_loss_unfreezes_the_expert_route(tmp_path: Path) -> None:
    config = _vsa_setup(tmp_path)
    base = VSA.build_settings(config)
    assert base["skill_flow_active"] is False and "_noskill" not in base["run_name"]
    config["adaptation"] = {"skill_flow_loss": False}
    assert VSA.build_settings(config)["run_name"] == base["run_name"]
    config["adaptation"] = {"skill_flow_loss": True}
    on = VSA.build_settings(config)
    assert on["skill_flow_active"] is True
    assert on["unfreeze_action_head"] is True
    assert on["unfreeze_skill_layers"] is True
    assert on["full_unfreeze"] is False
    assert on["run_name"].endswith("_skillflow_t1")


@pytest.mark.parametrize("label", ["both_3", "direct_patch_2", "residual_patch_2_dGD"])
@pytest.mark.parametrize("bridge_layers", [1, 9])
def test_vsa_can_freeze_all_expert_layers_without_changing_other_ft_choices(tmp_path, label, bridge_layers):
    config = _vsa_setup(tmp_path, label=label)
    checkpoint = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(checkpoint.read_text())
    source["visual_bridge_last_n_layers"] = bridge_layers
    checkpoint.write_text(json.dumps(source))
    baseline = VSA.build_settings(config)
    assert baseline["freeze_expert"] is False
    config["adaptation"] = {"freeze_expert": False}
    assert VSA.build_settings(config) == baseline
    config["adaptation"] = {"freeze_expert": True, "skill_flow_loss": False}
    frozen = VSA.build_settings(config)
    assert frozen["freeze_expert"] is True
    assert frozen["trainable_expert_layers"] == 0
    assert frozen["skill_flow_active"] is False
    assert frozen["unfreeze_action_head"] is False
    assert frozen["unfreeze_skill_layers"] is False
    assert frozen["run_name"].endswith("_frozenexpert_t1")
    changed = {key for key in baseline if frozen[key] != baseline[key]}
    assert changed == {"freeze_expert", "trainable_expert_layers", "run_name", "output_dir"}
    assert json.loads(checkpoint.read_text()) == source


@pytest.mark.parametrize("label", [
    "fullskill_vis_2_lastlayer", "fullskill_vis_2_lastlayer_lastvis",
    "fullskill_bspline_3_lastlayer", "fullskill_bspline_3_lastlayer_lastvis_current",
    "uv_fullskill_bspline_3_lastlayer_lastvis_current_diffaux",
])
def test_vsa_frozen_expert_can_train_visual_inputs_with_skill_auxiliary_loss(tmp_path, label):
    config = _vsa_setup(tmp_path, label=label)
    path = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(path.read_text())
    bspline = "bspline" in label
    source.update(skill_flow_enabled=not bspline, skill_flow_max_length=0 if bspline else 186)
    path.write_text(json.dumps(source))
    config["adaptation"] = {"freeze_expert": True, "skill_flow_loss": False}
    off = VSA.build_settings(config)
    config["adaptation"] = {"freeze_expert": True, "skill_flow_loss": True}
    on = VSA.build_settings(config)
    assert on["freeze_expert"] and on["skill_flow_active"]
    assert not on["unfreeze_skill_layers"] and not on["unfreeze_action_head"]
    assert on["trainable_expert_layers"] == 0
    kind = "bspline" if bspline else "flow"
    assert on["skill_loss_kind"] == kind
    assert on["run_name"].endswith(f"_frozenexpert_skill{kind}_t1")
    assert on["output_dir"] != off["output_dir"]
    assert on["vsa_checkpoint_path"] == off["vsa_checkpoint_path"]
    assert json.loads(path.read_text()) == source


@pytest.mark.parametrize("label", [
    "uv_fullskill_bspline_3_lastlayer_lastvis_last",
    "uv_fullskill_bspline_3_lastlayer_lastvis_diffaux_last",
    "uv_fullskill_bspline_3_lastlayer_lastvis_current_preskill_diffaux_last",
    "uv_fullskill_bspline_3_lastlayer_lastvis_current_preskill_last",
])
@pytest.mark.parametrize("skill_loss", [False, True])
def test_last_only_uv_ft_preserves_checkpoint_identity_and_frozen_expert(tmp_path, label, skill_loss):
    from lerobot.configs.uv_fullskill import UV_BSPLINE_REVISIONS

    config = _vsa_setup(tmp_path, label=label)
    path = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(path.read_text())
    source.update(architecture_revision=UV_BSPLINE_REVISIONS[label], skill_flow_enabled=False,
                  skill_flow_max_length=0, visual_bridge_last_n_layers=9,
                  bspline_tokens=30, bspline_loss_weight=1.)
    path.write_text(json.dumps(source))
    config["adaptation"] = {"freeze_expert": True, "skill_flow_loss": skill_loss}
    settings = VSA.build_settings(config)
    assert settings["architecture_label"] == label
    assert settings["freeze_expert"] and settings["trainable_expert_layers"] == 0
    assert settings["skill_loss_kind"] == "bspline"
    assert settings["skill_flow_active"] == skill_loss
    assert not settings["unfreeze_skill_layers"] and not settings["unfreeze_action_head"]
    assert json.loads(path.read_text()) == source


@pytest.mark.parametrize("label", list(__import__("lerobot.configs.uv_fullskill", fromlist=["UV_BSPLINE_GT_XYZ_LABELS"]).UV_BSPLINE_GT_XYZ_LABELS) + list(__import__("lerobot.configs.uv_fullskill", fromlist=["UV_BSPLINE_SKILL_COND_UV_LABELS"]).UV_BSPLINE_SKILL_COND_UV_LABELS))
@pytest.mark.parametrize("skill_loss", [False, True])
def test_diffaux3_ft_inherits_checkpoint_contract_and_freeze(tmp_path, label, skill_loss):
    from lerobot.configs.uv_fullskill import UV_BSPLINE_REVISIONS, UV_BSPLINE_SKILL_WOVIS_LABELS

    config = _vsa_setup(tmp_path, label=label)
    path = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(path.read_text())
    source.update(architecture_revision=UV_BSPLINE_REVISIONS[label], skill_flow_enabled=False,
                  skill_flow_max_length=0, visual_bridge_last_n_layers=9,
                  bspline_tokens=30, bspline_loss_weight=1.)
    path.write_text(json.dumps(source))
    config["adaptation"] = {"freeze_expert": True, "skill_flow_loss": skill_loss}
    settings = VSA.build_settings(config)
    assert settings["architecture_label"] == label
    assert settings["freeze_expert"] and settings["trainable_expert_layers"] == 0
    effective_loss = skill_loss and label not in UV_BSPLINE_SKILL_WOVIS_LABELS
    assert settings["skill_loss_kind"] == "bspline"
    assert settings["skill_flow_loss"] is effective_loss
    assert settings["skill_flow_active"] is effective_loss
    assert json.loads(path.read_text()) == source


@pytest.mark.parametrize("label", [
    "uv_bspline_skill_denoising_none", "uv_bspline_skill_denoising_none_nouv",
    "uv_bspline_skill_denoising_none_wovis", "uv_bspline_skill_denoising_none_wovis_nouv",
])
@pytest.mark.parametrize("freeze_expert", [False, True])
@pytest.mark.parametrize("requested_loss", [False, True])
@pytest.mark.parametrize("visual_aux", [False, True])
def test_denoising_ft_resolves_effective_loss_before_naming_and_exports(
    tmp_path, capsys, label, freeze_expert, requested_loss, visual_aux,
):
    config = _vsa_setup(tmp_path, label=label)
    config["adaptation"] = {
        "freeze_expert": freeze_expert, "skill_flow_loss": requested_loss,
        "visual_aux_loss": visual_aux,
    }
    before = json.loads(json.dumps(config))
    settings = VSA.build_settings(config)
    disabled = freeze_expert and "_wovis" in label
    effective = requested_loss and not disabled
    assert settings["skill_flow_loss"] is effective
    assert settings["skill_flow_active"] is effective
    assert settings["unfreeze_skill_layers"] is (effective and not freeze_expert)
    assert settings["unfreeze_action_head"] is (effective and not freeze_expert)
    assert ("_skillbspline" in settings["run_name"]) is effective
    assert settings["visual_aux_loss"] is visual_aux
    assert ("_novisaux" in settings["run_name"]) is (not visual_aux)
    assert settings["output_dir"].name == settings["run_name"]
    assert config == before  # Never rewrite the user's YAML/checkpoint settings.
    captured = capsys.readouterr()
    assert captured.out == ""  # Resolver stdout must stay shell-export safe.
    assert ("true -> false automatically" in captured.err) is (requested_loss and disabled)
    if requested_loss and disabled:
        config["adaptation"]["skill_flow_loss"] = False
        assert VSA.build_settings(config) == settings


def test_vsa_visual_aux_default_preserves_old_names_and_explicit_on(tmp_path):
    config = _vsa_setup(tmp_path)
    baseline = VSA.build_settings(config)
    assert baseline["visual_aux_loss"] is True
    config["adaptation"] = {"visual_aux_loss": True}
    assert VSA.build_settings(config) == baseline
    config["adaptation"]["visual_aux_loss"] = False
    off = VSA.build_settings(config)
    assert off["run_name"] == baseline["run_name"].removesuffix("_t1") + "_novisaux_t1"
    assert {key for key in baseline if baseline[key] != off[key]} == {
        "visual_aux_loss", "run_name", "output_dir",
    }
    script = (CONFIGS / "FT/VSA/src/train.sbatch").read_text()
    assert '--policy.newtask_ft_visual_aux_loss="${VISUAL_AUX_LOSS:-true}"' in script


def test_frozen_vis_skill_loss_still_requires_a_sufficient_flow_horizon(tmp_path):
    config = _vsa_setup(tmp_path)
    config["adaptation"] = {"freeze_expert": True, "skill_flow_loss": True}
    info = tmp_path / "dataset/skillvla_dataset/new_task/FSQ333_ft/skillvla/meta/info.json"
    meta = json.loads(info.read_text())
    meta["skill_observed_max_length"] = 300
    info.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="does not fit"):
        VSA.build_settings(config)


@pytest.mark.parametrize("label", [
    "uv_bspline_skill_denoising_none", "uv_bspline_skill_denoising_none_nouv",
    "uv_bspline_skill_denoising_none_wovis", "uv_bspline_skill_denoising_none_wovis_nouv",
])
@pytest.mark.parametrize("requested_loss", [False, True])
def test_skill_core_ft_keeps_prefix_frozen_without_unfreezing_full_planner(tmp_path, label, requested_loss):
    config = _vsa_setup(tmp_path, label=label)
    path = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(path.read_text())
    source["visual_bridge_last_n_layers"] = 9
    path.write_text(json.dumps(source))
    config["adaptation"] = {"freeze_skill_core": True, "skill_flow_loss": requested_loss,
                            "visual_aux_loss": True}
    settings = VSA.build_settings(config)
    wovis = "_wovis" in label
    assert settings["freeze_skill_core"] and not settings["freeze_expert"]
    assert settings["trainable_expert_layers"] == (9 if wovis else 10)
    assert settings["unfreeze_action_head"] and not settings["unfreeze_skill_layers"]
    assert settings["skill_flow_loss"] is (requested_loss and not wovis)
    assert settings["skill_flow_active"] is (requested_loss and not wovis)
    assert settings["visual_aux_loss"] and not settings["freeze_vision_encoder"]
    assert "_skillcore" in settings["run_name"]
    assert json.loads(path.read_text()) == source
    script = (CONFIGS / "FT/VSA/src/train.sbatch").read_text()
    assert '--policy.newtask_ft_freeze_skill_core="${FREEZE_SKILL_CORE:-false}"' in script


def test_skill_core_ft_rejects_conflicting_or_unrelated_modes(tmp_path):
    config = _vsa_setup(tmp_path / "independent", label="uv_bspline_skill_denoising_none")
    config["adaptation"] = {"freeze_skill_core": True, "freeze_expert": True}
    with pytest.raises(ValueError, match="freeze_skill_core"):
        VSA.build_settings(config)

    config = _vsa_setup(tmp_path / "other")
    config["adaptation"] = {"freeze_skill_core": True}
    with pytest.raises(ValueError, match="freeze_skill_core"):
        VSA.build_settings(config)


def test_dual_skill_core_ft_keeps_exact_nine_layer_split_and_losses(tmp_path):
    config = _vsa_setup(tmp_path, label="uv_bspline_denoising_dualbottleneck_pi05vlm_9_9_noproprio_termbn_detach")
    path = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(path.read_text())
    source["visual_bridge_last_n_layers"] = 9
    path.write_text(json.dumps(source))
    config["adaptation"] = {"freeze_skill_core": True, "skill_flow_loss": True,
                            "visual_aux_loss": True, "termination_loss": True}
    settings = VSA.build_settings(config)
    assert settings["freeze_skill_core"] and not settings["freeze_expert"]
    assert settings["trainable_expert_layers"] == 9
    assert settings["unfreeze_action_head"] and not settings["unfreeze_skill_layers"]
    assert not settings["train_skill_prefix_only"] and not settings["full_unfreeze"]
    assert settings["skill_flow_loss"] and settings["skill_flow_active"]
    assert settings["visual_aux_loss"] and settings["vlm_termination_loss_weight"] == 1.0
    assert "_skillcore_skillbspline" in settings["run_name"]
    assert json.loads(path.read_text()) == source

@pytest.mark.parametrize("label", [
    "uv_bspline_skill_denoising_none_wovis_last_pi05vlm",
    "uv_bspline_skill_denoising_none_wovis_nouv_last_pi05vlm",
    "uv_bspline_skill_denoising_none_last_pi05vlm", "vanila_last_pi05vlm",
])
def test_bridge_head_ft_preserves_losses_and_gets_a_distinct_output(tmp_path, label):
    config = _vsa_setup(tmp_path, label=label)
    path = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(path.read_text())
    source["visual_bridge_last_n_layers"] = 17
    path.write_text(json.dumps(source))
    config["adaptation"] = {"train_bridge_layers_and_head": True, "freeze_expert": False,
                            "skill_flow_loss": label.startswith("uv_"), "visual_aux_loss": True,
                            "train_dino": True}
    settings = VSA.build_settings(config)
    assert settings["train_bridge_layers_and_head"] and settings["unfreeze_action_head"]
    assert not settings["unfreeze_skill_layers"] and not settings["freeze_expert"]
    assert settings["trainable_expert_layers"] == "auto"  # Actual sparse connections resolve in the model.
    assert settings["visual_aux_loss"] and not settings["freeze_vision_encoder"]
    assert settings["skill_flow_loss"] is (label.startswith("uv_") and "_wovis" not in label)
    assert "_bridgehead" in settings["run_name"]
    assert json.loads(path.read_text()) == source
    script = (CONFIGS / "FT/VSA/src/train.sbatch").read_text()
    assert '--policy.newtask_ft_train_bridge_layers_and_head="${TRAIN_BRIDGE_LAYERS_AND_HEAD:-false}"' in script


@pytest.mark.parametrize("conflict", ["freeze_expert", "freeze_skill_core", "full_unfreeze"])
def test_bridge_head_ft_rejects_conflicting_modes(tmp_path, conflict):
    config = _vsa_setup(tmp_path)
    config["adaptation"] = {"train_bridge_layers_and_head": True, conflict: True}
    with pytest.raises(ValueError, match="train_bridge_layers_and_head"):
        VSA.build_settings(config)


@pytest.mark.parametrize("enabled", [False, True])
def test_vsa_termination_loss_toggle_preserves_head_and_separates_output(tmp_path, enabled):
    config = _vsa_setup(tmp_path)
    checkpoint = tmp_path / config["warm_start"]["vsa_checkpoint"] / "config.json"
    source = json.loads(checkpoint.read_text())
    source["vlm_termination_enabled"] = True
    source["vlm_termination_loss_weight"] = 1.0
    checkpoint.write_text(json.dumps(source))
    config["adaptation"] = {"termination_loss": enabled}
    settings = VSA.build_settings(config)
    assert settings["vlm_termination_loss_weight"] == float(enabled)
    assert settings["termination_loss"] is enabled
    assert ("_notermloss" in settings["run_name"]) is (not enabled)
    assert settings["freeze_vision_encoder"] is False
    assert settings["dino_lr_scale"] == 1.0
    assert settings["train_bridge_layers_and_head"] is False
    assert json.loads(checkpoint.read_text()) == source
    script = (CONFIGS / "FT/VSA/src/train.sbatch").read_text()
    assert '--policy.vlm_termination_loss_weight="${VLM_TERMINATION_LOSS_WEIGHT:-1.0}"' in script


@pytest.mark.parametrize("value,expected", [
    (False, (False, False)),
    (True, (True, True)),
    ({"llm": True, "vision": False}, (True, False)),
])
def test_aux_checkpointing_component_flags(value, expected):
    settings = AUX._checkpointing_settings(value)
    assert (settings["gradient_checkpointing_llm"], settings["gradient_checkpointing_vision"]) == expected
    assert settings["gradient_checkpointing"] == any(expected)
