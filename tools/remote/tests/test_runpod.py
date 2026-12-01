import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.remote import runpod, runpod_assets as assets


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
