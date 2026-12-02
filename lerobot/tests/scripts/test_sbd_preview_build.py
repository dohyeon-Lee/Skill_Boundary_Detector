"""Preview preparation is build -> HTML, independent of FT submission."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

PATH = Path(__file__).resolve().parents[2] / 'skillVLA/libero/configs/train_skillVLA/FT/src/preview_build.py'
SPEC = importlib.util.spec_from_file_location('sbd_preview_build', PATH)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


@pytest.mark.parametrize('target', [False, True])
@pytest.mark.parametrize('fails', [False, True])
def test_worker_only_builds_and_renders_and_stops_after_failure(tmp_path, monkeypatch, target, fails):
    monkeypatch.setenv('SLURM_JOB_ID', '12345')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3')
    monkeypatch.setenv('SOURCE_DATA', 'stale_other_dataset')
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    spec = dict(build_config=str(bundle / 'build.yaml'), preview_config=str(bundle / 'preview.yaml'),
                build_run=str(tmp_path / 'data/skillvla/source/run'),
                selected_episodes=target, compare_builds=False)
    if target:
        spec['subset_dir'] = str(tmp_path / 'data/selected')
    M.selected.write_json(bundle / 'preparation.json', spec)
    order = []
    monkeypatch.setattr(M.selected, 'materialize_raw', lambda *a: order.append('raw'))
    monkeypatch.setattr(M.selected, 'verify_build', lambda *a: order.append('verify'))
    def build(command, **kwargs):
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '3'
        assert 'SOURCE_DATA' not in kwargs['env']
        assert command[-1].endswith('submit_build_all.sh')
        order.append('build')
        if fails:
            raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(M.subprocess, 'run', build)
    monkeypatch.setattr(M.preview, 'selection', lambda *a, **k:
                        ({'output': str(tmp_path / 'html')}, {}, [], []))
    monkeypatch.setattr(M.preview, 'render', lambda *a: order.append('render'))
    def forbid_training(*a, **k):
        raise AssertionError('SBD preview must never submit FT training')
    monkeypatch.setattr(M.parallel, 'submit', forbid_training)
    if fails:
        with pytest.raises(subprocess.CalledProcessError):
            M.run(bundle)
        assert order == (['raw'] if target else []) + ['build']
    else:
        assert M.run(bundle) == 0
        assert order == (['raw'] if target else []) + ['build'] + (['verify'] if target else []) + ['render']
    state = json.loads((bundle / 'preparation_status.json').read_text())
    assert state['state'] == ('FAILED' if fails else 'COMPLETED')
    assert state['training_submitted'] is False


def test_default_source_and_target_have_different_pca_corpora(tmp_path, monkeypatch):
    config = {'project_root': str(tmp_path), 'dataset_root': 'dataset', 'outputs_root': 'outputs',
              'dataset': {'source': 'full', 'run': 'FSQ333_2000_ft_grounded',
                          'prepare_selected': True, 'n_episodes': 1, 'episode_ids': [[2]]}}
    monkeypatch.setattr(M.parallel, 'read_yaml', lambda *a: config)
    monkeypatch.setattr(M.preview, '_merge_global', lambda *a: config)
    recipe = {'source_dataset': 'chosen', 'PCA': 'ft', 'skillvla_data_mode': 'ft'}
    monkeypatch.setattr(M.selected, 'selection_spec', lambda *a:
                        {'subset_name': 'chosen', 'source_episode_ids': [2], 'build_recipe': recipe})
    target = M.description(tmp_path / 'common.yaml', target=True)
    assert target['data']['source'] == 'chosen'
    assert target['data']['episode_ids'] == []
    source = M.description(tmp_path / 'common.yaml')
    assert source['data']['source'] == 'full'
    assert source['data']['n_episodes'] == 'all'
    assert source['recipe']['source_dataset'] == 'full'


@pytest.mark.parametrize('remote,job,expected', [(False, '34345', '34345'),
                                               (True, None, 'slurm'),
                                               (False, None, '12345')])
def test_preview_build_routes_to_requested_gpu_without_submitting_training(
        tmp_path, monkeypatch, remote, job, expected):
    monkeypatch.setattr(M.parallel, 'FT', tmp_path)
    monkeypatch.setenv('SBD_REMOTE_ACTIVE', '1' if remote else '0')
    if job:
        monkeypatch.setenv('SBD_SRUN_JOB_ID', job)
    else:
        monkeypatch.delenv('SBD_SRUN_JOB_ID', raising=False)
    desc = dict(raw={'selected_data_build': {'target': '12345'}},
                data={'source': 'full', 'run': 'FSQ333_2000_ft_grounded', 'n_episodes': 'all'},
                recipe={'PCA': 'ft'}, subset=None, choices={'pca_source': 'ft', 'mean_source': 'pt'})
    monkeypatch.setattr(M, 'description', lambda *a, **k: desc)
    monkeypatch.setattr(M.parallel, 'freeze_layers', lambda *a: None)
    native = {f'skillvla_{key}': '' for key in
              ['partition', 'qos', 'gres', 'cpus_per_task', 'mem', 'time', 'nodelist', 'exclude_nodes']}
    native.update(run_tag=desc['data']['run'], skillvla_run_dir=str(tmp_path / 'build'),
                  skillset_dir=str(tmp_path / 'curves'), skillset_pca_reference_sha256='',
                  skillset_global_threshold_source='/pt/threshold.json')
    monkeypatch.setattr(M.parallel, 'resolve_script', lambda *a: native)
    captured = []
    def submit(spec, bundle, env):
        captured.append(spec)
        assert env['FT_PREPARATION_KIND'] == 'preview'
        assert spec['target'] == expected
        assert spec['args'] == ([] if expected == 'slurm' else ['--' + expected])
        return 0
    monkeypatch.setattr(M.selected, 'submit_preparation', submit)
    assert M.submit(tmp_path / 'common.yaml') == 0
    assert len(captured) == 1


@pytest.mark.parametrize('flags,submitted', [([], True), (['--dry-run'], False), (['--no-build'], False)])
def test_missing_target_build_is_prepared_automatically_except_for_read_only_modes(monkeypatch, flags, submitted):
    import preview_build
    calls = []
    monkeypatch.setattr(sys, 'argv', ['visualize_sbd.py', '--target', *flags])
    def missing(*a, **k):
        raise FileNotFoundError('target labels missing')
    monkeypatch.setattr(M.preview, 'selection', missing)
    monkeypatch.setattr(preview_build, 'submit', lambda *a, **k: calls.append(k) or 0)
    with pytest.raises(SystemExit) as exit:
        M.preview.main()
    assert exit.value.code == (0 if submitted else 2)
    assert bool(calls) == submitted
    if calls:
        assert calls[0]['target'] is True

