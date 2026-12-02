"""Checkpoint transfer failures and retention; no actual Hub writes or GPUs."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from tools.server_sync import hf_training_checkpoints as sync
from tools.server_sync.hf_checkpoint_files import digest


def checkpoint(run, step):
    path = run / 'checkpoints' / f'{step:06d}'
    model, state = path / 'pretrained_model', path / 'training_state'
    model.mkdir(parents=True)
    state.mkdir()
    for file, value in (
        (model / 'config.json', {'type': 'skill_aux'}),
        (model / 'train_config.json', {'scheduler': None}),
        (model / 'policy_preprocessor.json', {'steps': []}),
        (model / 'policy_postprocessor.json', {'steps': []}),
        (state / 'training_step.json', {'step': step}),
        (state / 'optimizer_param_groups.json', []),
    ):
        file.write_text(json.dumps(value))
    for file in (model / 'model.safetensors', state / 'optimizer_state.safetensors', state / 'rng_state.safetensors'):
        save_file({'weights': np.asarray([step], dtype=np.float32)}, file)
    last = path.parent / 'last'
    last.unlink(missing_ok=True)
    last.symlink_to(path.name)
    return path


class Hub:
    def __init__(self):
        self.files, self.events = {}, []
        self.fail = self.corrupt = False
        self.after_upload = None

    def list_repo_tree(self, repo, *, path_in_repo, **kwargs):
        names = {name[len(path_in_repo) + 1:].split('/')[0] for name in self.files
                 if name.startswith(path_in_repo + '/')}
        return [SimpleNamespace(path=f'{path_in_repo}/{name}') for name in names]

    def upload_folder(self, **kwargs):
        if self.fail:
            raise RuntimeError('Simulated network failure')
        prefix = kwargs['path_in_repo']
        self.events.append(('upload', prefix))
        for path in Path(kwargs['folder_path']).rglob('*'):
            if path.is_file():
                self.files[f'{prefix}/{path.relative_to(kwargs["folder_path"]).as_posix()}'] = digest(path)
        if self.after_upload:
            callback, self.after_upload = self.after_upload, None
            callback()
        return SimpleNamespace(oid='a' * 40)

    def get_paths_info(self, repo, *, paths, revision, **kwargs):
        assert revision == 'a' * 40
        return [SimpleNamespace(path=name, size=self.files[name][0],
                                lfs=SimpleNamespace(sha256='bad' if self.corrupt else self.files[name][1]))
                for name in paths if name in self.files]

    def delete_folder(self, **kwargs):
        prefix = kwargs['path_in_repo']
        self.events.append(('delete', prefix))
        self.files = {name: value for name, value in self.files.items() if not name.startswith(prefix + '/')}


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, 'ROOT', tmp_path)
    run = tmp_path / 'outputs_DROID/skillVLA_PT/Predictor/run'
    (run / '.hf_checkpoint_sync').mkdir(parents=True)
    return dict(run=str(run), repo='me/checkpoints', keep=1, protect=[50000, 100000])


def local_steps(plan):
    return {int(path.name) for path in (Path(plan['run']) / 'checkpoints').iterdir() if path.name.isdigit()}


def hub_steps(plan, hub):
    prefix = Path(plan['run']).relative_to(sync.ROOT).as_posix() + '/checkpoints'
    return {int(name) for name in sync.remote_steps(hub, plan['repo'], prefix)}


def test_latest_replaced_and_protected_only_remain_on_hf(plan):
    hub = Hub()
    for step in (10000, 20000, 50000, 60000, 100000, 110000):
        checkpoint(Path(plan['run']), step)
        sync.sync_once(plan, hub)
        assert local_steps(plan) == {step}
        assert hub_steps(plan, hub) == {step} | {p for p in plan['protect'] if p <= step}
    assert not any(event == 'delete' and path.endswith(('/050000', '/100000')) for event, path in hub.events)
    before = list(hub.events)
    sync.sync_once(plan, hub)
    assert hub.events == before


@pytest.mark.parametrize('failure', ['network', 'digest'])
def test_upload_failure_keeps_previous_hf_and_all_local_recovery_copies(plan, failure):
    hub = Hub()
    checkpoint(Path(plan['run']), 10000)
    sync.sync_once(plan, hub)
    checkpoint(Path(plan['run']), 50000)
    hub.fail, hub.corrupt = failure == 'network', failure == 'digest'
    with pytest.raises((RuntimeError, ValueError)):
        sync.sync_once(plan, hub)
    assert local_steps(plan) == {10000, 50000}
    assert 10000 in hub_steps(plan, hub)
    assert not any(event == 'delete' for event, _ in hub.events)
    hub.fail = hub.corrupt = False
    sync.sync_once(plan, hub)
    assert local_steps(plan) == {50000}
    assert hub_steps(plan, hub) == {50000}


def test_new_save_during_transfer_is_not_pruned_before_it_reaches_hf(plan):
    hub = Hub()
    run = Path(plan['run'])
    checkpoint(run, 10000)
    sync.sync_once(plan, hub)
    checkpoint(run, 20000)
    hub.after_upload = lambda: checkpoint(run, 30000)
    sync.sync_once(plan, hub)
    assert local_steps(plan) == {10000, 20000, 30000}
    sync.sync_once(plan, hub)
    assert local_steps(plan) == hub_steps(plan, hub) == {30000}


def test_partial_save_pulled_checkpoints_and_other_runs_are_untouched(plan):
    hub = Hub()
    run = Path(plan['run'])
    checkpoint(run, 10000)
    checkpoint(run, 20000)
    (run / 'checkpoints/last').unlink()
    (run / 'checkpoints/last').symlink_to('010000')
    hub.files['outputs_DROID/other/checkpoints/000001/model.bin'] = (1, 'a', 'b')
    sync.sync_once(plan, hub)
    assert local_steps(plan) == {10000, 20000}
    assert hub_steps(plan, hub) == {10000}
    assert 'outputs_DROID/other/checkpoints/000001/model.bin' in hub.files
    (run / 'checkpoints/last').unlink()
    (run / 'checkpoints/last').symlink_to('020000')
    (run / 'checkpoints/.hf_pulled').write_text('010000\n')
    sync.sync_once(plan, hub)
    assert local_steps(plan) == {10000, 20000}


def test_linked_or_outside_output_is_rejected_before_cleanup(plan, tmp_path):
    with pytest.raises(ValueError):
        sync.validate_run(tmp_path.parent / 'outside')
    linked = tmp_path / 'outputs_DROID/link'
    linked.symlink_to(Path(plan['run']), target_is_directory=True)
    with pytest.raises(ValueError, match='linked'):
        sync.validate_run(linked)


def test_native_retention_defers_to_hf_verification(plan):
    from lerobot.utils.checkpoint_archive import queue_checkpoint_archive
    from lerobot.utils.checkpoint_retention import prune_local_checkpoints
    from unittest.mock import patch
    run = Path(plan['run'])
    checkpoint(run, 10000)
    latest = checkpoint(run, 20000)
    cfg = SimpleNamespace(output_dir=run, keep_checkpoints=1, protect_checkpoints=[50000, 100000],
                          checkpoint_archive='', checkpoint_hf_repo='me/checkpoints')
    assert prune_local_checkpoints(cfg, latest) == []
    with patch('lerobot.utils.checkpoint_archive.subprocess.run') as call:
        queue_checkpoint_archive(cfg, latest)
    command = call.call_args.args[0]
    assert command[2] == 'register'
    assert command[command.index('--repo') + 1] == 'me/checkpoints'
    assert command[command.index('--protect') + 1] == '[50000, 100000]'


def test_native_training_preflight_checks_hf_access_before_loading_cuda():
    root = Path(__file__).resolve().parents[3]
    script = root / 'lerobot/skillVLA/libero/configs/train_skillVLA/PT/src/auxiliary/train.sbatch'
    source = script.read_text()
    assert source.index('check --repo') < source.index('require_cuda_or_requeue')
    assert '--checkpoint_hf_repo="${CHECKPOINT_HF_REPO:-}"' in source


def test_register_persists_one_policy_and_detaches_worker(plan, monkeypatch):
    calls = []
    monkeypatch.setattr(sync.subprocess, 'Popen', lambda *args, **kwargs: calls.append((args, kwargs)))
    sync.register(Path(plan['run']), plan['repo'], 1, [50000, 100000])
    saved = Path(plan['run']) / '.hf_checkpoint_sync/config.json'
    assert json.loads(saved.read_text()) == plan
    assert calls[0][1]['start_new_session'] is True
    assert 'sync' in calls[0][0][0]
    with pytest.raises(ValueError, match='conflicting cleanup'):
        sync.register(Path(plan['run']), 'someone/other-repo', 1, [50000, 100000])
    assert len(calls) == 1


def test_sync_failure_is_retried_then_publishes_success(plan, monkeypatch):
    import huggingface_hub
    folder = Path(plan['run']) / '.hf_checkpoint_sync'
    (folder / 'config.json').write_text(json.dumps(plan))
    calls, sleeps = [], []
    def attempt(*args):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError('Transient failure')
    monkeypatch.setattr(huggingface_hub, 'HfApi', Hub)
    monkeypatch.setattr(sync, 'sync_once', attempt)
    monkeypatch.setattr(sync.time, 'sleep', sleeps.append)
    sync.drain(Path(plan['run']))
    assert len(calls) == 2 and sleeps == [30]
    assert json.loads((folder / 'status.json').read_text())['state'] == 'SYNCED'
