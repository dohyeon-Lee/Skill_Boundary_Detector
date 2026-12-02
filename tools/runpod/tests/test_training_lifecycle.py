import json
from pathlib import Path
from types import SimpleNamespace
import threading

import pytest

from tools.runpod import training_lifecycle as life


def test_policy_uses_training_yaml_retention_without_own_defaults(tmp_path):
    settings = dict(keep_checkpoints=1, protect_checkpoints='[50000,100000,150000]',
        steps=150000, pt_output_dir=str(tmp_path / 'outputs_filtered/skillVLA_PT/VSA/new'),
        hf_checkpoint_repo='me/checkpoints')
    plan = life.policy(settings, tmp_path, '/workspace/project')
    assert plan['keep'] == 1 and plan['protect'] == [50000, 100000, 150000]
    assert plan['project'] == '/workspace/project'
    settings.update(keep_checkpoints=2, protect_checkpoints=[20000], steps=30000)
    assert life.policy(settings, tmp_path, '/workspace/project')['protect'] == [20000]


@pytest.fixture
def run(tmp_path):
    output = 'outputs_filtered/skillVLA_PT/VSA/new'
    root = tmp_path / output / 'checkpoints'
    root.mkdir(parents=True)
    for number in (10000, 50000, 60000):
        path = root / f'{number:06d}'
        path.mkdir()
        (path / 'model.bin').write_bytes(f'weights-{number}'.encode())
    (root / 'last').symlink_to('060000')
    plan = dict(project=str(tmp_path), output=output, keep=1, protect=[50000, 100000, 150000],
                steps=150000, repo='me/checkpoints')
    return plan, root


class Hub:
    def __init__(self, corrupt=False):
        self.uploads, self.files, self.revisions = [], {}, []
        self.corrupt = corrupt

    def upload_folder(self, **kwargs):
        self.uploads.append(kwargs['path_in_repo'])
        for path in Path(kwargs['folder_path']).rglob('*'):
            if path.is_file():
                self.files[kwargs['path_in_repo'] + '/' + path.relative_to(kwargs['folder_path']).as_posix()] = life.digest(path)
        return SimpleNamespace(oid='a' * 40)

    def get_paths_info(self, repo, *, paths, revision, **kwargs):
        self.revisions.append(revision)
        return [SimpleNamespace(path=name, size=self.files[name][0],
            lfs=SimpleNamespace(sha256='bad' if self.corrupt else self.files[name][1])) for name in paths]


def test_hf_uploads_only_protected_and_local_keeps_only_latest_after_verification(run):
    plan, root = run
    hub = Hub()
    verified = life.sync_once(plan, hub, set())
    assert verified == {50000}
    assert len(hub.uploads) == 1 and hub.uploads[0].endswith('/050000')
    assert hub.revisions == ['a' * 40]
    assert sorted(path.name for path in root.iterdir()) == ['060000', 'last']
    life.sync_once(plan, hub, verified)
    assert len(hub.uploads) == 1


def test_failed_hf_verification_preserves_protected_local_copy(run):
    plan, root = run
    with pytest.raises(ValueError, match='digest mismatch'):
        life.sync_once(plan, Hub(corrupt=True), set())
    assert (root / '050000/model.bin').is_file()
    assert (root / 'last').resolve() == root / '060000'


def test_latest_protected_checkpoint_stays_local_and_partial_future_save_is_ignored(run):
    plan, root = run
    (root / 'last').unlink()
    (root / 'last').symlink_to('050000')
    life.sync_once(plan, Hub(), set())
    assert (root / '050000/model.bin').is_file()
    assert (root / '060000/model.bin').is_file()  # above last, still being written


def test_training_failure_stops_without_waiting_for_hf_upload(run, monkeypatch):
    plan, root = run
    folder = root.parent / 'watch'
    folder.mkdir()
    uploading, release, stopped = threading.Event(), threading.Event(), threading.Event()
    def sync(*args):
        uploading.set()
        release.wait(3)
    monkeypatch.setattr(life, 'sync_once', sync)
    try:
        life.supervise(plan, '123', folder, api=Hub(), stop=stopped.set,
                       state=lambda: 'failed', interval=.001)
        assert stopped.is_set()
        assert not release.is_set()
        assert json.loads((folder / 'status.json').read_text())['state'] == 'FAILED_STOP_REQUESTED'
        assert (root / '060000/model.bin').is_file()
    finally:
        release.set()


def test_job_exit_and_crashed_launcher_are_detected(tmp_path):
    base = tmp_path / '.cache/local_jobs/123'
    base.parent.mkdir(parents=True)
    assert life.job_state(tmp_path, '123') == 'failed'
    base.with_suffix('.exit').write_text('95')
    assert life.job_state(tmp_path, '123') == 'failed'
    base.with_suffix('.exit').write_text('0')
    assert life.job_state(tmp_path, '123') == 'completed'


def test_normal_completion_waits_for_final_hf_sync_then_stops(run, monkeypatch):
    plan, root = run
    folder = root.parent / 'watch'
    folder.mkdir()
    finished_sync, stopped = threading.Event(), threading.Event()
    calls = []
    def sync(plan, api, verified):
        calls.append(1)
        verified.update(plan['protect'])
        finished_sync.set()
    def stop():
        assert finished_sync.is_set()
        stopped.set()
    monkeypatch.setattr(life, 'sync_once', sync)
    life.supervise(plan, '123', folder, api=Hub(), stop=stop, state=lambda: 'completed', interval=.001)
    assert stopped.is_set() and len(calls) >= 2
    record = json.loads((folder / 'status.json').read_text())
    assert record['state'] == 'COMPLETED_STOP_REQUESTED' and record['missing_protected'] == []
