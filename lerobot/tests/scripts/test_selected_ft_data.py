from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest
import yaml


SCRIPT = Path(__file__).resolve().parents[2] / 'skillVLA/libero/configs/train_skillVLA/FT/src/selected_ft_data.py'
SPEC = importlib.util.spec_from_file_location('selected_ft_data_test', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def config(tmp_path):
    source = tmp_path / 'dataset/libero_10_full_full'
    (source / 'data/chunk-000').mkdir(parents=True)
    (source / 'meta/episodes/chunk-000').mkdir(parents=True)
    rows = [{'episode_index': ep, 'frame_index': frame, 'task_index': ep // 2,
             'action': np.array([ep, frame, 0, 0, 0, 0, -1], dtype=np.float32),
             'observation.state': np.array([ep + frame, ep, 1, 0, 0, 0, .04, -.04], dtype=np.float32)}
            for ep in range(4) for frame in range(ep + 2)]
    data = pd.DataFrame(rows)
    data.to_parquet(source / 'data/chunk-000/file-000.parquet')
    pd.DataFrame({'episode_index': range(4), 'length': [2, 3, 4, 5],
                  'stats/task_index/min': [[0], [0], [1], [1]],
                  'stats/task_index/max': [[0], [0], [1], [1]]}).to_parquet(
                      source / 'meta/episodes/chunk-000/file-000.parquet')
    pd.DataFrame({'task_index': [0, 1], 'task': ['task a', 'task b']}).to_parquet(source / 'meta/tasks.parquet')
    (source / 'meta/info.json').write_text(json.dumps({'total_episodes': 4, 'total_tasks': 2,
        'total_frames': len(data), 'fps': 20, 'features': {
            'observation.state': {'dtype': 'float32', 'shape': [8]},
            'action': {'dtype': 'float32', 'shape': [7]}}}))
    (source / 'meta/stats.json').write_text('{}')
    recipe = MODULE.parallel.read_yaml(MODULE.BUILD / 'train_skillVLA_config.yaml')
    meta = tmp_path / 'outputs/FSQ' / recipe['fsq_run_name'] / 'fsq_meta.json'
    meta.parent.mkdir(parents=True)
    meta.write_text('{"fsq_levels": [3, 3, 3]}')
    return {'project_root': str(tmp_path), 'dataset_root': 'dataset', 'outputs_root': 'outputs',
            'dataset': {'source': source.name, 'skillvla_root': 'skillvla',
                        'run': 'FSQ333_contrastive_2000_ft_grounded', 'prepare_selected': True,
                        'episode_selection': 'per_task', 'n_episodes': 1, 'episode_ids': [[1], [0]]}}


def test_selected_episode_identity_pca_and_cache_separation(config):
    spec = MODULE.selection_spec(config)
    assert spec['source_episode_ids'] == [1, 2]
    assert spec['task_episodes'] == {'0': 1, '1': 2}
    assert spec['build_recipe']['PCA'] == 'ft'
    assert spec['build_recipe']['skillvla_data_mode'] == 'ft'
    assert spec['build_recipe']['source_dataset'] == spec['subset_name']
    assert 'selected_ep1_' in spec['subset_name']
    assert MODULE.selection_spec(config)['identity'] == spec['identity']
    config['dataset']['episode_ids'] = [[0], [1]]
    other = MODULE.selection_spec(config)
    assert other['source_episode_ids'] == [0, 3]
    assert other['identity'] != spec['identity']
    assert other['subset_dir'] != spec['subset_dir']


def test_combination_id_and_explicit_episodes_share_exact_same_training_build(config):
    from episode_combinations import catalogue
    config['dataset'].update(combination_seed=42, n_combinations=3, combination_id=[2])
    row = catalogue(config)['combinations'][1]
    selected = MODULE.selection_spec(config)
    config['dataset'].update(combination_id=[], episode_ids=row['episode_ids'])
    manual = MODULE.selection_spec(config)
    assert selected['source_episode_ids'] == manual['source_episode_ids']
    assert selected['identity'] == manual['identity']
    assert selected['subset_name'] == manual['subset_name']
    assert selected['combination']['id'] == 2


@pytest.mark.parametrize('pca_source,mean_source,run', [
    ('ft', 'pt', 'FSQ333_contrastive_2000_ft_grounded'),
    ('pt', 'pt', 'FSQ333_contrastive_2000_ft_grounded_pcapt'),
    ('ft', 'ft', 'FSQ333_contrastive_2000_ft_own_grounded'),
    ('pt', 'ft', 'FSQ333_contrastive_2000_ft_own_grounded_pcapt'),
])
def test_pca_and_mean_choices_independently_select_recipe_cache_and_individual_run(
        config, pca_source, mean_source, run):
    default = MODULE.selection_spec(config)
    config['dataset'].update(pca_source=pca_source, mean_source=mean_source)
    spec = MODULE.selection_spec(config)
    assert spec['build_recipe']['PCA'] == pca_source
    assert spec['build_recipe']['skillvla_data_mode'] == ('ft' if mean_source == 'pt' else 'ft_own')
    assert spec['run_tag'] == run
    assert (spec['identity'] == default['identity']) == ((pca_source, mean_source) == ('ft', 'pt'))
    actual = MODULE.materialized_config(config, require_ready=False)
    assert actual['dataset']['run'] == run
    assert actual['dataset']['source'] == spec['subset_name']
    # A previously selected suffix must not survive a changed source switch.
    config['dataset']['run'] = 'FSQ333_contrastive_2000_ft_own_grounded_pcapt'
    assert MODULE.selection_spec(config)['run_tag'] == run


@pytest.mark.parametrize('key', ['pca_source', 'mean_source'])
@pytest.mark.parametrize('invalid', ['', 'both', True])
def test_invalid_pca_or_mean_source_stops_before_build(config, key, invalid):
    config['dataset'][key] = invalid
    with pytest.raises(ValueError, match=key + ' must be pt'):
        MODULE.selection_spec(config)


@pytest.mark.parametrize('ids', [[[0, 1], [0]], [[7], [0]]])
def test_invalid_or_multiple_episode_selection_stops_before_build(config, ids):
    config['dataset']['episode_ids'] = ids
    with pytest.raises(ValueError):
        MODULE.selection_spec(config)


def test_native_subset_contains_only_chosen_records_and_statistics(config):
    spec = MODULE.selection_spec(config)
    MODULE.materialize_raw(spec)
    root = Path(spec['subset_dir'])
    info = json.loads((root / 'meta/info.json').read_text())
    assert info['total_episodes'] == 2 and info['total_frames'] == 7
    assert info['source_episode_indices'] == [1, 2]
    frames = pd.read_parquet(root / 'data/chunk-000/file-000.parquet')
    assert sorted(frames.episode_index.unique()) == [0, 1]
    assert sorted(frames.task_index.unique()) == [0, 1]
    actions = np.stack(frames.action.to_numpy())
    assert set(actions[:, 0]) == {1., 2.}
    stats = json.loads((root / 'meta/stats.json').read_text())
    assert np.allclose(stats['action']['q01'], np.quantile(actions.astype(np.float64), .01, axis=0))
    before = (root / 'data/chunk-000/file-000.parquet').stat().st_mtime_ns
    MODULE.materialize_raw(spec)
    assert (root / 'data/chunk-000/file-000.parquet').stat().st_mtime_ns == before
    frames.loc[frames.index[0], 'task_index'] = 99
    frames.to_parquet(root / 'data/chunk-000/file-000.parquet')
    with pytest.raises(ValueError, match='modified or is incomplete'):
        MODULE.materialize_raw(spec)


def test_individual_submitter_uses_prepared_alias_without_reselecting_ordinals(config):
    spec = MODULE.selection_spec(config)
    with pytest.raises(FileNotFoundError, match='not prepared'):
        MODULE.materialized_config(config)
    MODULE.materialize_raw(spec)
    with pytest.raises(FileNotFoundError, match='not ready'):
        MODULE.materialized_config(config)
    ready = Path(config['project_root']) / 'dataset/skillvla' / spec['subset_name'] / config['dataset']['run']
    ready.mkdir(parents=True)
    (ready / 'selected_ft_build.json').write_text(json.dumps({'identity': spec['identity']}))
    actual = MODULE.materialized_config(config)
    assert actual['dataset']['source'] == spec['subset_name']
    assert actual['dataset']['episode_ids'] == []
    assert actual['dataset']['n_episodes'] == 1
    assert actual['dataset']['prepare_selected'] is False
    assert config['dataset']['source'] == 'libero_10_full_full'


def test_individual_snapshot_pins_dataset_before_queued_job_starts(config, tmp_path, monkeypatch):
    spec = MODULE.selection_spec(config)
    MODULE.materialize_raw(spec)
    ready = Path(config['project_root']) / 'dataset/skillvla' / spec['subset_name'] / config['dataset']['run']
    ready.mkdir(parents=True)
    (ready / 'selected_ft_build.json').write_text(json.dumps({'identity': spec['identity']}))
    snapshot = tmp_path / 'frozen.yaml'
    snapshot.write_text(yaml.safe_dump(config))
    MODULE.freeze_config(snapshot)
    frozen = yaml.safe_load(snapshot.read_text())
    assert frozen['dataset']['source'] == spec['subset_name']
    assert frozen['dataset']['prepare_selected'] is False
    def forbid_reselection(*args):
        raise AssertionError('Queued jobs must not recompute selection from live settings')
    monkeypatch.setattr(MODULE, 'selection_spec', forbid_reselection)
    assert MODULE.materialized_config(frozen) == frozen


def test_evaluation_snapshot_does_not_freeze_training_dataset(tmp_path, monkeypatch):
    snapshot = tmp_path / 'ft_eval_config.yaml'
    snapshot.write_text('models: []\ngt_dataset: {source: selected_ep1}\n')
    before = snapshot.read_bytes()
    import train_skills_config
    monkeypatch.setattr(train_skills_config, 'load_stage1_component_config',
                        lambda path: yaml.safe_load(path.read_text()))
    def forbid_training_selection(*args):
        raise AssertionError('Evaluation must not reselect training data')
    monkeypatch.setattr(MODULE, 'materialized_config', forbid_training_selection)
    MODULE.freeze_config(snapshot)
    assert snapshot.read_bytes() == before


def test_inherited_build_allocation_does_not_route_all_ft_jobs_to_the_same_gpu(monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', '12345')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
    monkeypatch.setenv('SBD_SRUN_SESSION', '1')
    monkeypatch.setenv('SBD_SRUN_JOB_ID', '12345')
    monkeypatch.setenv('SOURCE_DATA', 'stale_droid_corpus')
    env = MODULE.parallel.launch_environment()
    assert not any(k.startswith(('SLURM_', 'SBD_SRUN_')) for k in env)
    assert 'CUDA_VISIBLE_DEVICES' not in env and 'SOURCE_DATA' not in env


def test_failed_label_build_never_submits_training(config, tmp_path, monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', '12345')
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    spec = MODULE.selection_spec(config)
    spec.update(build_config=str(bundle / 'build.yaml'), prepared_common=str(bundle / 'common.yaml'))
    MODULE.write_json(bundle / 'preparation.json', spec)
    calls = []
    monkeypatch.setattr(MODULE.parallel, 'submit', lambda *a: calls.append(a))
    def fail(*a, **kw):
        raise subprocess.CalledProcessError(1, a[0])
    monkeypatch.setattr(MODULE.subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        MODULE.run(bundle)
    assert calls == []
    assert json.loads((bundle / 'preparation_status.json').read_text())['training_submitted'] is False


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('pca_source', ['pt', 'ft'])
@pytest.mark.parametrize('mean_source', ['pt', 'ft'])
def test_build_preflight_and_training_follow_in_order(config, tmp_path, monkeypatch, only,
                                                     pca_source, mean_source):
    monkeypatch.setenv('SLURM_JOB_ID', '12345')
    monkeypatch.setenv('SOURCE_DATA', 'stale_other_dataset')
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    config['dataset'].update(pca_source=pca_source, mean_source=mean_source)
    spec = MODULE.selection_spec(config)
    reference = 'abc123' if pca_source == 'pt' else ''
    output, pca_file = tmp_path / 'built', tmp_path / 'pca.npz'
    spec.update(build_config=str(bundle / 'build.yaml'), prepared_common=str(bundle / 'common.yaml'),
                build_run=str(output), pca_file=str(pca_file), prepare_only=only,
                pca_reference_sha256=reference)
    MODULE.write_json(bundle / 'preparation.json', spec)
    order = []
    def build(*a, **kw):
        assert 'SOURCE_DATA' not in kw['env']
        assert (Path(spec['subset_dir']) / 'selected_ft_manifest.json').is_file()
        order.append('build')
        for name in ['skillvla/meta/info.json', 'skill_initial_state.npz', 'skill_focus_uv.npz',
                     'FSQ.pt', 'fsq_source.json', 'segmentation_contract.json']:
            p = output / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        metadata = {'dataset': spec['subset_name']}
        if reference:
            metadata['pca_reference_sha256'] = reference
        np.savez(pca_file, metadata=json.dumps(metadata), sample_count=2)
        return subprocess.CompletedProcess(a[0], 0)
    def preflight(common, destination, env, component_configs):
        assert order == ['build']
        assert (output / 'selected_ft_build.json').is_file()
        order.append('preflight')
        destination.mkdir()
        assert set(component_configs) == {'pi05', 'vsa', 'predictor'}
        return {'jobs': []}
    def submit(*a):
        order.append('submit')
        return 0
    monkeypatch.setattr(MODULE.subprocess, 'run', build)
    monkeypatch.setattr(MODULE.parallel, 'prepare', preflight)
    monkeypatch.setattr(MODULE.parallel, 'submit', submit)
    assert MODULE.run(bundle) == 0
    assert order == ['build', 'preflight'] + ([] if only else ['submit'])
    proof = json.loads((output / 'selected_ft_build.json').read_text())
    assert proof['PCA'] == pca_source and proof['mean_source'] == mean_source
    assert proof['pca_reference_sha256'] == reference


@pytest.fixture
def cached_bundle(config, tmp_path):
    bundle = tmp_path / 'cached_bundle'
    bundle.mkdir()
    spec = MODULE.selection_spec(config)
    spec.update(build_run=str(tmp_path / 'labels'), pca_file=str(tmp_path / 'pca.npz'),
                prepared_common=str(bundle / 'prepared_common.yaml'),
                pca_reference_sha256='', mean_reference='pt_threshold.json')
    MODULE.materialize_raw(spec)
    for name in ['skillvla/meta/info.json', 'skill_initial_state.npz', 'skill_focus_uv.npz',
                 'FSQ.pt', 'fsq_source.json', 'segmentation_contract.json']:
        path = Path(spec['build_run']) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    np.savez(spec['pca_file'], metadata=json.dumps({'dataset': spec['subset_name']}), sample_count=7)
    MODULE.verify_build(spec)
    MODULE.write_json(bundle / 'preparation.json', spec)
    return bundle, spec


@pytest.mark.parametrize('only', [False, True])
def test_cached_data_skips_gpu_and_build_but_keeps_frozen_training_preflight(
        cached_bundle, monkeypatch, only):
    bundle, spec = cached_bundle
    spec['prepare_only'] = only
    MODULE.write_json(bundle / 'preparation.json', spec)
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    proof = Path(spec['build_run']) / 'selected_ft_build.json'
    before = proof.stat().st_mtime_ns
    def forbid(*a, **kw):
        raise AssertionError('A ready cache must not request a GPU or build data')
    monkeypatch.setattr(MODULE, 'submit_preparation', forbid)
    monkeypatch.setattr(MODULE.subprocess, 'run', forbid)
    monkeypatch.setattr(MODULE, 'materialize_raw', forbid)
    calls = []
    def preflight(common, destination, env, component_configs):
        assert common == Path(spec['prepared_common'])
        assert component_configs == {role: bundle / filename for role, (_, filename, _, _)
                                     in MODULE.parallel.COMPONENTS.items()}
        calls.append('preflight')
        destination.mkdir()
        return {'jobs': []}
    monkeypatch.setattr(MODULE.parallel, 'prepare', preflight)
    monkeypatch.setattr(MODULE.parallel, 'submit', lambda *a: calls.append('submit') or 0)
    assert MODULE.start(spec, bundle, {}) == 0
    assert calls == ['preflight'] + ([] if only else ['submit'])
    assert proof.stat().st_mtime_ns == before
    status = json.loads((bundle / 'preparation_status.json').read_text())
    assert status['state'] == ('PREPARED' if only else 'FT_SUBMITTED')


@pytest.mark.parametrize('missing', ['FSQ.pt', 'selected_ft_build.json', 'pca'])
def test_incomplete_cache_still_requests_preparation_gpu(cached_bundle, monkeypatch, missing):
    bundle, spec = cached_bundle
    path = Path(spec['pca_file']) if missing == 'pca' else Path(spec['build_run']) / missing
    path.unlink()
    calls = []
    monkeypatch.setattr(MODULE, 'submit_preparation', lambda *args: calls.append(args) or 0)
    assert MODULE.start(spec, bundle, {}) == 0
    assert len(calls) == 1
    assert calls[0][:2] == (spec, bundle)


@pytest.mark.parametrize('field', ['identity', 'PCA', 'mean_source', 'mean_reference'])
def test_mismatched_cache_provenance_never_submits(cached_bundle, monkeypatch, field):
    bundle, spec = cached_bundle
    proof = Path(spec['build_run']) / 'selected_ft_build.json'
    saved = json.loads(proof.read_text())
    saved[field] = 'wrong_source'
    MODULE.write_json(proof, saved)
    def forbid(*a, **kw):
        raise AssertionError('Mismatched cache must not submit training or overwrite data')
    monkeypatch.setattr(MODULE, 'submit_preparation', forbid)
    monkeypatch.setattr(MODULE.parallel, 'submit', forbid)
    with pytest.raises(ValueError, match='Cached PCA/labels do not match'):
        MODULE.start(spec, bundle, {})


def test_modified_raw_cache_never_submits(cached_bundle, monkeypatch):
    bundle, spec = cached_bundle
    path = Path(spec['subset_dir']) / 'data/chunk-000/file-000.parquet'
    frames = pd.read_parquet(path)
    frames.loc[frames.index[0], 'task_index'] = 99
    frames.to_parquet(path)
    with pytest.raises(ValueError, match='modified or is incomplete'):
        MODULE.start(spec, bundle, {})


def test_cached_preflight_failure_never_submits(cached_bundle, monkeypatch):
    bundle, spec = cached_bundle
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    def fail(*a, **kw):
        raise ValueError('Native FT contract mismatch')
    monkeypatch.setattr(MODULE.parallel, 'prepare', fail)
    monkeypatch.setattr(MODULE.parallel, 'submit', lambda *args: pytest.fail('No FT jobs allowed'))
    with pytest.raises(ValueError, match='Native FT contract mismatch'):
        MODULE.start(spec, bundle, {})
    assert json.loads((bundle / 'preparation_status.json').read_text())['training_submitted'] is False
