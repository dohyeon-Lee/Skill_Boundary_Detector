from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import threading
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import yaml


CONFIGS = Path(__file__).resolve().parents[2] / "skillVLA/libero/configs"
SCRIPT = CONFIGS / "train_skillVLA/FT/src/run_parallel.py"
SPEC = importlib.util.spec_from_file_location("parallel_ft", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("target,expected", [(75610, ["--75610"]), ("75615", ["--75615"]),
    ("yonsei", ["--yonsei"]), ("runpod", ["--runpod"]), ("slurm", [])])
def test_destinations_reuse_native_launchers(target, expected):
    assert MODULE.target_args(target) == expected


@pytest.mark.parametrize("target", [True, None, "", "0", "--75610", "yonsei; touch /tmp/no", [75610]])
def test_destinations_reject_ambiguous_commands(target):
    with pytest.raises(ValueError):
        MODULE.target_args(target)


def test_pi05_uses_shared_source_pt_and_episode_selection_without_changing_components():
    common = {"dataset": {"source": "libero_10_full_full", "episode_selection": "per_task",
                          "n_episodes": 1, "episode_ids": [[2], [4]]},
              "warm_start": {"pi05_checkpoint": {"run": "original_pt", "checkpoint": "100000",
                                                 "outputs_root": "pt_storage"}},
              "run": {"common_suffix": "trial2"}, "outputs_root": "outputs_new"}
    component = {"ft_dataset": "old", "ft_dataset_root": "old_root",
                 "ft_pretrained_outputs_root": "old_outputs", "ft_exp": "baseline",
                 "training": {"gradient_checkpointing": False, "schedule": {"steps": 10000}}}
    cfg = MODULE.pi05_recipe(common, component)
    assert cfg["ft_dataset"] == "libero_10_full_full"
    assert cfg["ft_episode_selection"]["episode_ids"] == [[2], [4]]
    assert cfg["ft_pretrained_run_name"] == "original_pt"
    assert cfg["ft_pretrained_outputs_root"] == "pt_storage"
    assert cfg["ft_exp"] == "baseline_trial2"
    assert "ft_dataset_root" not in cfg
    assert cfg["training"] == component["training"]
    assert component["ft_dataset"] == "old"


@pytest.mark.parametrize("component", ["pi05", "vsa", "predictor"])
def test_last_checkpoint_and_groot_automatic_sources_are_pinned(tmp_path, component):
    checkpoints = tmp_path / "pt_run/checkpoints"
    source = checkpoints / "100000/pretrained_model"
    source.mkdir(parents=True)
    (checkpoints / "last").symlink_to("100000")
    cfg = {"skillvla_backbone": "groot_integrate"}
    key = "ft_pretrained_model_path" if component == "pi05" else component + "_checkpoint_path"
    MODULE.pin_checkpoint(component, cfg, {key: str(checkpoints / "last/pretrained_model")})
    if component == "pi05":
        assert cfg["ft_pretrained_run_name"] == "pt_run"
        assert cfg["ft_pretrained_checkpoint"] == "100000"
    else:
        assert cfg["warm_start"]["backend_sources"]["groot_integrate"][component + "_checkpoint"] == {
            "run": "pt_run", "checkpoint": "100000"}


def _frames(root, *, delta=0, reverse=False):
    root = root / "data"
    root.mkdir(parents=True)
    rows = [{"episode_index": ep, "frame_index": frame, "task_index": ep // 2,
             "action": np.array([float(ep) + delta, frame]), "observation.state": np.array([frame, 2.])}
            for ep in range(4) for frame in range(ep + 2)]
    pd.DataFrame(rows[::-1] if reverse else rows).to_parquet(root / "file.parquet")


def test_preflight_compares_real_signals_and_ignores_unselected_episodes(tmp_path):
    raw, built = tmp_path / "raw", tmp_path / "built"
    _frames(raw)
    _frames(built, reverse=True)
    expected = MODULE.selected_frames(raw, [1, 3])
    assert MODULE.selected_frames(built, [1, 3]) == expected
    assert expected["episodes"] == [1, 3] and expected["frames"] == 8
    file = built / "data/file.parquet"
    df = pd.read_parquet(file)
    df.loc[df.episode_index == 0, "task_index"] = 99
    df.to_parquet(file)
    assert MODULE.selected_frames(built, [1, 3]) == expected
    df.loc[df.episode_index == 1, "task_index"] = 99
    df.to_parquet(file)
    assert MODULE.selected_frames(built, [1, 3]) != expected
    with pytest.raises(ValueError, match="Missing"):
        MODULE.selected_frames(raw, [99])


def test_grounded_skillvla_signals_match_the_same_raw_recording(tmp_path):
    raw, built = tmp_path / "raw", tmp_path / "built"
    _frames(raw)
    _frames(built)
    data = built / "data/file.parquet"
    df = pd.read_parquet(data)
    for episode in df.episode_index.unique():
        mask = df.episode_index == episode
        states = np.stack(df.loc[mask, "observation.state"].to_numpy()).astype(np.float32)
        states[:, :3] -= states[0, :3].copy()
        df.loc[mask, "observation.state"] = pd.Series(list(states), index=df.index[mask])
    df.to_parquet(data)
    (built / "meta").mkdir()
    (built / "meta/info.json").write_text(json.dumps({"proprio_grounding": "episode_start_xyz"}))
    assert MODULE.selected_frames(raw, [1, 3]) == MODULE.selected_frames(built, [1, 3])


def test_pi05_normalization_does_not_leak_unselected_ft_episodes(tmp_path):
    entry = CONFIGS / "train_pi05/FT/src/train.py"
    spec = importlib.util.spec_from_file_location("parallel_pi05_train", entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _frames(tmp_path)
    stats = module.selected_episode_stats(tmp_path, [1], "none")
    assert stats["action"]["count"].tolist() == [3]
    assert stats["action"]["min"].tolist() == [1., 0.]
    assert stats["action"]["max"].tolist() == [1., 2.]
    assert stats["observation.state"]["q01"].tolist() == pytest.approx([0.02, 2.])
    grounded = module.selected_episode_stats(tmp_path, [1], "episode_start_xyz")
    assert grounded["observation.state"]["q01"].tolist() == pytest.approx([0.02, 0.])


def test_three_submitters_start_together_and_report_partial_failure(tmp_path, monkeypatch):
    barrier = threading.Barrier(3)
    calls = []
    def fake_run(command, **kwargs):
        calls.append((command, kwargs["env"]))
        barrier.wait(timeout=5)
        return subprocess.CompletedProcess(command, 1 if command[-1] == "--75615" else 0)
    monkeypatch.setattr(MODULE.subprocess, "run", fake_run)
    jobs = [{"component": name, "script": str(tmp_path / name / "submit_train.sh"),
             "args": ["--75615" if name == "vsa" else "--yonsei"],
             "target": "yonsei",
             "config_variable": spec[2], "config": name + ".yaml"}
            for name, spec in MODULE.COMPONENTS.items()]
    assert MODULE.submit({"jobs": jobs}, tmp_path, {}) == 1
    assert len(calls) == 3
    for command, env in calls:
        name = Path(command[1]).parent.name
        assert env[MODULE.COMPONENTS[name][2]] == name + ".yaml"
    results = json.loads((tmp_path / "submission_results.json").read_text())
    assert {r["component"]: r["returncode"] for r in results} == {"pi05": 0, "vsa": 1, "predictor": 0}


def test_plan_never_submits_and_failed_preflight_starts_no_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, "FT", tmp_path)
    (tmp_path / 'newtask_ft_common_config.yaml').write_text('dataset: {prepare_selected: false}\n')
    calls = []
    monkeypatch.setattr(MODULE, "submit", lambda *args: calls.append(args))
    monkeypatch.setattr(MODULE.sys, "argv", [str(SCRIPT), "--plan"])
    def valid_prepare(common, bundle, env):
        bundle.mkdir(parents=True)
        return {"selection": {"episodes": [1, 4], "frames": 10},
                "proprio_grounding": "episode_start_xyz", "jobs": []}
    monkeypatch.setattr(MODULE, "prepare", valid_prepare)
    assert MODULE.main() == 0
    assert calls == []
    assert len(list(tmp_path.glob(".parallel_runs/*/manifest.json"))) == 1
    def invalid_prepare(*args):
        raise ValueError("different training episodes")
    monkeypatch.setattr(MODULE, "prepare", invalid_prepare)
    monkeypatch.setattr(MODULE.sys, "argv", [str(SCRIPT)])
    assert MODULE.main() == 1
    assert calls == []


@pytest.mark.parametrize('role,value', [
    ('pi05', True), ('vsa', False), ('predictor', True),
    ('pi05', {'llm': True, 'expert': False, 'vision': False}),
    ('vsa', {'vlm': True, 'vision': False, 'action_expert': False, 'skill_planner': False}),
    ('predictor', {'llm': True, 'vision': False}),
])
def test_common_checkpointing_wins_over_component_defaults_without_mutation(role, value):
    common = {'parallel_training': {name: {'target': 'yonsei'} for name in MODULE.COMPONENTS}}
    common['parallel_training'][role]['gradient_checkpointing'] = deepcopy(value)
    component = {'training': {'gradient_checkpointing': {'old': True},
                             'schedule': {'steps': 10000}, 'dataloader': {'batch_size': 16}}}
    saved = deepcopy(component)
    MODULE.training_destinations(common)
    result = MODULE.apply_training_overrides(common, role, component)
    assert result['training']['gradient_checkpointing'] == value
    assert result['training']['schedule'] == saved['training']['schedule']
    assert result['training']['dataloader'] == saved['training']['dataloader']
    assert component == saved
    # The queued recipe is a snapshot, even for nested per-stream settings.
    if isinstance(value, dict):
        flag = next(iter(value))
        common['parallel_training'][role]['gradient_checkpointing'][flag] = not value[flag]
    else:
        common['parallel_training'][role]['gradient_checkpointing'] = not value
    assert result['training']['gradient_checkpointing'] == value


def test_omitted_common_checkpointing_keeps_component_choice():
    common = {'parallel_training': {name: {'target': 'yonsei'} for name in MODULE.COMPONENTS}}
    component = {'training': {'gradient_checkpointing': {'vlm': True, 'vision': False}}}
    assert MODULE.apply_training_overrides(common, 'vsa', component)['training'] == component['training']


@pytest.mark.parametrize('role,value', [
    ('pi05', None), ('vsa', 'false'), ('predictor', 0),
    ('pi05', {'vlm': True}), ('vsa', {'llm': True}),
    ('predictor', {'action_expert': True}), ('predictor', {'llm': 'true'}),
])
def test_invalid_common_checkpointing_fails_before_preflight_or_build(tmp_path, monkeypatch, role, value):
    common = {'parallel_training': {name: {'target': 'yonsei'} for name in MODULE.COMPONENTS}}
    common['parallel_training'][role]['gradient_checkpointing'] = value
    path = tmp_path / 'common.yaml'
    path.write_text(yaml.safe_dump(common))
    destination = tmp_path / 'normal'
    with pytest.raises(ValueError, match='gradient_checkpointing'):
        MODULE.prepare(path, destination, {})
    assert not destination.exists()
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import selected_ft_data
    destination = tmp_path / 'selected'
    with pytest.raises(ValueError, match='gradient_checkpointing'):
        selected_ft_data.plan(path, destination, {})
    assert not destination.exists()


@pytest.mark.parametrize('active', [
    ('pi05',), ('vsa',), ('predictor',), ('pi05', 'vsa'),
    ('pi05', 'predictor'), ('vsa', 'predictor'), ('pi05', 'vsa', 'predictor'),
])
def test_only_enabled_components_are_read_resolved_validated_and_submitted(tmp_path, monkeypatch, active):
    common = {'dataset': {'source': 'selected', 'episode_selection': 'per_task', 'n_episodes': 1},
              'warm_start': {'pi05_checkpoint': {'run': 'pi05_pt', 'checkpoint': '100000'}},
              'parallel_training': {name: {'enabled': name in active, 'target': 'slurm'}
                                    for name in MODULE.COMPONENTS}}
    path = tmp_path / 'common.yaml'
    path.write_text(yaml.safe_dump(common))
    raw, built = tmp_path / 'raw', tmp_path / 'built'
    _frames(raw)
    _frames(built)
    (built / 'meta').mkdir()
    (built / 'meta/info.json').write_text(json.dumps({'proprio_grounding': 'none'}))
    components, rows = {}, {}
    for name, (_, filename, variable, resolver) in MODULE.COMPONENTS.items():
        directory = tmp_path / name
        components[name] = (directory, filename, variable, resolver)
        if name not in active:
            continue  # Disabled recipes and PT checkpoints deliberately do not exist.
        directory.mkdir()
        (directory / filename).write_text('{}')
        pt = tmp_path / (name + '_pt/checkpoints/100000/pretrained_model')
        pt.mkdir(parents=True)
        (pt / 'config.json').write_text(json.dumps({'type': 'pi05' if name == 'pi05' else 'skill_expert',
                                                   'proprio_grounding': 'none'}))
        for required in ['model.safetensors', 'policy_preprocessor.json']:
            (pt / required).touch()
        rows[name] = ({'ft_dataset_episodes': [1, 3], 'ft_dataset_dir': str(raw),
                       'ft_proprio_grounding': 'none', 'ft_pretrained_model_path': str(pt),
                       'ft_pretrained_checkpoint': '100000', 'ft_output_dir': str(tmp_path / 'output_pi05')}
                      if name == 'pi05' else
                      {'dataset_episodes': [1, 3], 'skillvla_dataset_dir': str(built),
                       name + '_checkpoint_path': str(pt), 'output_dir': str(tmp_path / ('output_' + name))})
    monkeypatch.setattr(MODULE, 'COMPONENTS', components)
    monkeypatch.setattr(MODULE, 'freeze_layers', lambda *a: None)
    resolved = []
    def resolve(name, *args):
        assert name in active
        resolved.append(name)
        return rows[name]
    monkeypatch.setattr(MODULE, 'resolve', resolve)
    bundle = tmp_path / 'bundle'
    manifest = MODULE.prepare(path, bundle, {})
    assert resolved == list(active)
    assert [job['component'] for job in manifest['jobs']] == list(active)
    assert manifest['selection']['episodes'] == [1, 3]
    for name, (_, filename, _, _) in components.items():
        assert (bundle / filename).exists() == (name in active)
    submitted = []
    def launch(command, **kwargs):
        submitted.append(Path(command[1]).parent.name)
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(MODULE.subprocess, 'run', launch)
    assert MODULE.submit(manifest, bundle, {}) == 0
    assert set(submitted) == set(active)


def test_enabled_defaults_to_all_and_disabled_settings_are_not_required():
    common = {'parallel_training': {name: {'target': 'slurm'} for name in MODULE.COMPONENTS}}
    assert set(MODULE.training_destinations(common)) == set(MODULE.COMPONENTS)
    common['parallel_training']['pi05'] = {'enabled': False}
    common['parallel_training']['predictor'] = {'enabled': False}
    assert list(MODULE.training_destinations(common)) == ['vsa']


@pytest.mark.parametrize('value', ['false', 0, None])
def test_enabled_requires_a_yaml_boolean(value):
    common = {'parallel_training': {name: {'target': 'slurm'} for name in MODULE.COMPONENTS}}
    common['parallel_training']['vsa']['enabled'] = value
    with pytest.raises(ValueError, match='enabled must be true or false'):
        MODULE.training_destinations(common)


def test_disabling_every_component_stops_before_writing_or_building(tmp_path, monkeypatch):
    common = {'parallel_training': {name: {'enabled': False} for name in MODULE.COMPONENTS}}
    path = tmp_path / 'common.yaml'
    path.write_text(yaml.safe_dump(common))
    with pytest.raises(ValueError, match='enable at least one'):
        MODULE.prepare(path, tmp_path / 'normal', {})
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import selected_ft_data
    with pytest.raises(ValueError, match='enable at least one'):
        selected_ft_data.plan(path, tmp_path / 'selected', {})
    assert not (tmp_path / 'normal').exists() and not (tmp_path / 'selected').exists()
