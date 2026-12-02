import hashlib
import json
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.remote import runpod, runpod_assets as assets

BACKEND = runpy.run_path(str(ROOT / 'lerobot/skillVLA/libero/configs/train_skills/src/skillvla_backend.py'))


@pytest.mark.parametrize('source_gpus,target_gpus,per_gpu', [(1, 1, 16), (1, 2, 8), (1, 4, 4), (2, 4, 8)])
def test_distribution_keeps_global_batch_lr_identity_and_schedule(tmp_path, source_gpus, target_gpus, per_gpu):
    import yaml
    source = tmp_path / 'source.yaml'
    source.write_text(yaml.safe_dump(dict(server='runpod', stage1_component='VSA',
        skillvla_backbone='pi05', training=dict(dataloader=dict(batch_size=16, gpus=source_gpus),
        optimizer=dict(base_lr=2.5e-5), schedule=dict(steps=150000, warmup_steps=1000)))))
    original = source.read_bytes()
    frozen = tmp_path / 'frozen.yaml'
    frozen.write_bytes(original)
    distribution = runpod.training_distribution(Path('train_skillVLA/PT/VSA/submit_train.sh'),
        dict(batch_size=16, num_gpus=source_gpus, lr=2.5e-5 * source_gpus), target_gpus)
    runpod.configure_training_snapshot(frozen, target_gpus, distribution)
    recipe = yaml.safe_load(frozen.read_text())
    # Native name resolution still uses the original batch; execution geometry
    # is applied afterwards so resume, input discovery and HF retention agree.
    settings = dict(batch_size=16, num_gpus=target_gpus, lr=2.5e-5 * target_gpus,
        pt_run_name='bs16_original', pt_output_dir=tmp_path / 'bs16_original')
    actual = BACKEND['finalize'](recipe, settings, run_key='pt_run_name', output_key='pt_output_dir')
    assert actual['batch_size'] == per_gpu
    assert actual['batch_size'] * actual['num_gpus'] == 16 * source_gpus
    assert actual['lr'] == 2.5e-5 * source_gpus
    assert actual['pt_run_name'] == 'bs16_original'
    assert actual['pt_output_dir'] == tmp_path / 'bs16_original'
    assert recipe['training']['schedule'] == dict(steps=150000, warmup_steps=1000)
    assert recipe['slurm']['gres'] == f'gpu:{target_gpus}'
    assert source.read_bytes() == original


def test_bad_distribution_fails_before_uploads_or_pod_creation():
    with pytest.raises(ValueError, match='not divisible'):
        runpod.training_distribution(Path('train_skillVLA/PT/VSA/submit_train.sh'),
            dict(batch_size=15, num_gpus=1, lr=2.5e-5), 2)
    with pytest.raises(ValueError, match='concurrent VSA'):
        runpod.training_distribution(Path('train_skillVLA/PT/VSA/submit_train.sh'),
            dict(batch_size=16, num_gpus=1, lr=2.5e-5, stage1_group_runs_json='[{"model":1}]'), 2)


@pytest.mark.parametrize('backbone', ['groot_integrate', 'groot_seperate'])
def test_groot_redistribution_does_not_divide_its_native_unscaled_lr(tmp_path, backbone):
    source = dict(batch_size=16, num_gpus=1, lr=1.6e-5)
    distribution = runpod.training_distribution(Path('train_skillVLA/PT/VSA/submit_train.sh'), source, 2)
    recipe = dict(server='runpod', skillvla_backbone=backbone,
        groot_training_revision='legacy_v0', _runpod_training=distribution)
    settings = dict(batch_size=16, num_gpus=2, lr=3.2e-5, run_name='bs16_pi05vlm_9_9',
                    output_dir=tmp_path / 'bs16_pi05vlm_9_9', pi_base=str(tmp_path))
    actual = BACKEND['finalize'](recipe, settings)
    assert actual['batch_size'] == 8 and actual['lr'] == 1.6e-5
    assert actual['num_gpus'] == 2


def test_two_gpu_launcher_is_explicit_and_single_gpu_stays_direct():
    helper = ROOT / 'lerobot/skillVLA/libero/configs/src/stage1_runtime.sh'
    script = 'source "$1"; stage1_configure_launcher "$2" /trainer; printf "%s\\n" "${TRAIN_LAUNCH[@]}"'
    def launch(count):
        return subprocess.check_output(['bash', '-c', script, 'bash', str(helper), str(count)], text=True).splitlines()
    assert launch(1) == ['/trainer']
    assert launch(2) == ['accelerate', 'launch', '--multi_gpu', '--num_machines=1', '--num_processes=2', '/trainer']


def test_flags_are_separate_from_setup_and_preserve_native_options():
    assert runpod.parse_flags(['--runpod', '--config', 'config.yaml']) == ['--config', 'config.yaml']
    assert runpod.parse_flags(['--runpod_submit', '--', '--runpod']) == ['--', '--runpod']
    for arg in ('--yonsei', '--75610'):
        with pytest.raises(ValueError):
            runpod.parse_flags(['--runpod', arg])
    profile = dict(template_id='bdp37qb1ma', gpu_type='NVIDIA B200', gpu_count=1, disk_gb=200)
    assert runpod.resources(profile) == profile
    with pytest.raises(ValueError):
        runpod.resources({**profile, 'gpu_count': 0})
    with pytest.raises(ValueError, match='inside a Pod'):
        runpod.plan(ROOT / 'unused.sh', ['--runpod'], env={'RUNPOD_POD_ID': 'running'})


def test_lost_creation_response_recovers_without_another_paid_request(tmp_path, monkeypatch):
    body = dict(name='unique-new-pod')
    calls = []
    def lost(*args):
        calls.append(args)
        raise TimeoutError()
    monkeypatch.setattr(runpod, 'request', lost)
    monkeypatch.setattr(runpod.api, 'fetch_pods', lambda key: [dict(id='one', name=body['name'])])
    monkeypatch.setattr(runpod.api, 'fetch_pod', lambda key, identifier: dict(id=identifier))
    assert runpod.create_once(tmp_path, 'secret', body)['id'] == 'one'
    assert runpod.create_once(tmp_path, 'secret', body)['id'] == 'one'
    assert len(calls) == 1
    monkeypatch.setattr(runpod.api, 'fetch_pods', lambda key: [])
    with pytest.raises(RuntimeError, match='unconfirmed'):
        runpod.create_once(tmp_path, 'secret', body)
    assert len(calls) == 1
    assert 'secret' not in (tmp_path / 'create-request.json').read_text()


def test_collect_follows_dataset_links_but_excludes_hf_cache(tmp_path):
    data = tmp_path / 'dataset_filtered'
    data.mkdir()
    (data / 'video.mp4').write_bytes(b'frames')
    (data / '.cache').mkdir()
    (data / '.cache/secret').write_bytes(b'ignore')
    cache = SimpleNamespace(hash=lambda path: (assets.sha256(path), 'unused'), save=lambda: None)
    files = assets.collect([data], tmp_path, cache)
    assert [row['path'] for row in files] == ['dataset_filtered/video.mp4']
    (data / 'cycle').symlink_to(data, target_is_directory=True)
    with pytest.raises(ValueError, match='Cyclic'):
        assets.collect([data], tmp_path, cache)


def test_code_manifest_accepts_hidden_build_files_without_allowing_path_escape():
    assert str(assets.logical_path('.python-version', allow_hidden=True)) == '.python-version'
    with pytest.raises(ValueError):
        assets.logical_path('.cache/private')
    with pytest.raises(ValueError):
        assets.logical_path('../outside', allow_hidden=True)


def test_download_is_atomic_verified_and_reuses_matching_bytes(tmp_path, monkeypatch):
    payload = b'correct bytes'
    calls = []
    def download(repo, *, local_dir, filename, **kwargs):
        calls.append(filename)
        path = Path(local_dir) / 'downloaded'
        path.write_bytes(payload)
        return str(path)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=download))
    row = dict(path='dataset_filtered/data.bin', size=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
               hf=dict(repo='private/data', repo_type='dataset', revision='0' * 40, filename='file'))
    assets.consume(tmp_path, [row])
    assets.consume(tmp_path, [row])
    assert len(calls) == 1
    assert (tmp_path / row['path']).read_bytes() == payload
    bad = {**row, 'sha256': 'f' * 64}
    with pytest.raises(ValueError, match='mismatch'):
        assets.consume(tmp_path, [bad])
    assert (tmp_path / row['path']).read_bytes() == payload
    with pytest.raises(ValueError):
        assets.consume(tmp_path, [{**row, 'path': '../escape'}])


def test_missing_checkpoints_upload_only_privately_and_deduplicate_content(tmp_path, monkeypatch):
    for name in ('outputs_a/weights.bin', 'outputs_b/weights.bin'):
        path = tmp_path / name
        path.parent.mkdir()
        path.write_bytes(b'weights')
    commits, stored = [], {}
    class API:
        def get_paths_info(self, repo, *, paths, **kwargs):
            return [SimpleNamespace(path=p, digest=stored[p]) for p in paths if p in stored]
        def create_commit(self, **kwargs):
            commits.append(kwargs)
            for op in kwargs['operations']:
                stored[op.path_in_repo] = assets.sha256(Path(op.path_or_fileobj))
            return SimpleNamespace(oid='1' * 40)
    class Cache:
        def __init__(self, path): pass
        def hash(self, path): return assets.sha256(path), 'git'
        def save(self): pass
    helper = SimpleNamespace(HashCache=Cache, require_private=lambda *a: '0' * 40,
        refs_for_files=lambda *a: {}, same=lambda entry, row: entry is not None and entry.digest == row['sha256'])
    monkeypatch.setitem(sys.modules, 'prepare_eval', helper)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(HfApi=API,
        CommitOperationAdd=lambda **kw: SimpleNamespace(**kw)))
    files = assets.prepare(tmp_path, [tmp_path / 'outputs_a', tmp_path / 'outputs_b'],
                           dict(hf_dataset_repo='private/data', hf_checkpoint_repo='public/checkpoints'))
    assert len(commits) == 1 and len(commits[0]['operations']) == 1
    assert commits[0]['repo_id'] == 'private/data' and commits[0]['repo_type'] == 'dataset'
    assert len(files) == 2 and all(row['hf']['repo'] == 'private/data' for row in files)


def test_portability_preserves_runpod_scheduler_and_private_start_flag():
    from tools.remote.yonsei import portable
    value = dict(server='rllab', scheduler='slurm', vlm_termination=dict(start_proprio=True))
    result = portable(value, ROOT, '/workspace/project', dict(server='runpod', scheduler='local'))
    assert result == dict(server='runpod', scheduler='local', vlm_termination=dict(start_proprio=True))


def test_network_setup_drops_inherited_proxy_for_imported_hf_transfers(monkeypatch):
    import os
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        monkeypatch.setenv(key, 'http://blocked.invalid:1234')
    assets.configure_network()
    assert not any(os.environ.get(key) for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'))


@pytest.mark.parametrize('exit_code,watcher_alive', [('95', True), (None, False)])
def test_lab_guard_stops_owned_pod_if_remote_training_or_watchdog_exits(tmp_path, monkeypatch, exit_code, watcher_alive):
    import subprocess
    monkeypatch.setattr(runpod.api, 'fetch_pod', lambda *args: {'id': 'owned', 'status': 'RUNNING'})
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(
        returncode=0, stdout=json.dumps({'exit': exit_code, 'watcher_alive': watcher_alive})))
    calls = []
    monkeypatch.setattr(runpod, 'request', lambda key, route, body: calls.append((route, body)))
    runpod.watch_training(tmp_path, 'secret', 'owned', ['ssh'], {'job_id': '123', 'lifecycle_pid': 456})
    assert calls == [('/pods/owned/action', {'action': 'stop'})]
