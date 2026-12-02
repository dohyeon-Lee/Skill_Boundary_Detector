"""Async native-training backup: latest N locally, latest N plus protected on HF.

Only the explicitly registered run is managed. Completion is published through
checkpoints/last by the trainer. Failed uploads retain local recovery files and
retry independently of training; this module never stops a server or Pod.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'lerobot/src'))
sys.path.insert(0, str(ROOT / 'lerobot/skillVLA/libero/configs/src'))
from hf_checkpoints import complete_steps, plan_cleanup, pulled_steps
from tools.server_sync.hf_checkpoint_files import verify


def write(path, payload):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def validate_run(run):
    run = Path(os.path.abspath(run))
    relative = run.relative_to(ROOT)
    if not relative.parts or not (relative.parts[0] == 'outputs' or relative.parts[0].startswith('outputs_')):
        raise ValueError('HF checkpoint output must be under this project outputs directory')
    if any(path.is_symlink() for path in [run, *run.parents] if path != ROOT and ROOT in path.parents):
        raise ValueError('Refusing to manage a linked training run')
    if (run / 'checkpoints').is_symlink():
        raise ValueError('Refusing to manage linked checkpoint storage')
    return run


def check_access(repo):
    from huggingface_hub import HfApi, get_token
    if not get_token():
        raise ValueError('HF login is required for automatic checkpoint backup')
    HfApi().auth_check(repo_id=repo, repo_type='model', write=True)


def signature(path):
    entries = []
    for file in sorted(path.rglob('*')):
        if file.is_symlink():
            raise ValueError(f'Refusing a linked checkpoint file: {file}')
        if file.is_file():
            stat = file.stat()
            entries.append([file.relative_to(path).as_posix(), stat.st_size, stat.st_mtime_ns])
    return entries


def remote_steps(api, repo, prefix):
    from huggingface_hub.errors import EntryNotFoundError
    try:
        entries = api.list_repo_tree(repo, path_in_repo=prefix, recursive=False, repo_type='model')
        return {Path(item.path).name for item in entries
                if Path(item.path).parent.as_posix() == prefix and Path(item.path).name.isdigit()}
    except EntryNotFoundError:
        return set()


def sync_once(plan, api):
    """Upload+verify first, then prune this run only; caller holds worker.lock."""
    from lerobot.utils.checkpoint_retention import _is_training_checkpoint
    run = validate_run(plan['run'])
    folder = run / '.hf_checkpoint_sync'
    checkpoint_root = run / 'checkpoints'
    paths = complete_steps(run)
    if not paths:
        return
    if not _is_training_checkpoint(paths[-1], policy_type=None):
        raise ValueError('Newest completed checkpoint is not resumable; keeping all local copies')
    try:
        verified = json.loads((folder / 'verified.json').read_text())
    except FileNotFoundError:
        verified = {}
    pulled = pulled_steps(run)
    prefix = checkpoint_root.relative_to(ROOT).as_posix()
    remote = remote_steps(api, plan['repo'], prefix)
    targets = set(paths[-plan['keep']:]) | {path for path in paths if int(path.name) in plan['protect']}
    for path in sorted(targets):
        if path.name in pulled:
            continue
        stamp = signature(path)
        if path.name in remote and verified.get(path.name, {}).get('signature') == stamp:
            continue
        if not _is_training_checkpoint(path, policy_type=None):
            raise ValueError(f'Incomplete checkpoint {path}; retaining local copies')
        destination = f'{prefix}/{path.name}'
        print(f'Uploading checkpoint {path.name} -> {plan["repo"]}:{destination}', flush=True)
        result = api.upload_folder(repo_id=plan['repo'], repo_type='model', folder_path=path,
                                   path_in_repo=destination, commit_message=f'Preserve checkpoint {destination}')
        verify(api, plan['repo'], path, destination, result.oid)
        if signature(path) != stamp:
            raise ValueError(f'Checkpoint changed during upload: {path}')
        verified[path.name] = {'signature': stamp, 'revision': result.oid}
        write(folder / 'verified.json', verified)
        remote.add(path.name)
        print(f'Verified checkpoint {path.name}', flush=True)

    # Publish the new backup before removing any previous Hub recovery copy.
    remote_paths = {f'{prefix}/{name}' for name in remote}
    for destination in plan_cleanup(remote_paths, plan['keep'], set(plan['protect'])):
        name = Path(destination).name
        if name in pulled:
            continue
        api.delete_folder(repo_id=plan['repo'], repo_type='model', path_in_repo=destination,
                          commit_message=f'Remove superseded checkpoint {destination}')
        remote.discard(name)
    # A newer save can finish during an upload. Leave every local recovery copy
    # alone until that new latest save has also reached HF and been verified.
    paths = complete_steps(run)
    recent = set(paths[-plan['keep']:])
    if any(path.name not in remote or verified.get(path.name, {}).get('signature') != signature(path)
           for path in recent if path.name not in pulled):
        return
    for path in paths:
        if path in recent or path.name in pulled or path.is_symlink():
            continue
        if int(path.name) in plan['protect'] and (
            path.name not in remote or verified.get(path.name, {}).get('signature') != signature(path)
        ):
            continue
        if not _is_training_checkpoint(path, policy_type=None):
            continue
        if (checkpoint_root / 'last').resolve() == path.resolve():
            continue
        shutil.rmtree(path)
        print(f'Removed superseded local checkpoint {path.name}', flush=True)


def register(run, repo, keep, protected):
    run = validate_run(run)
    if type(keep) is not int or keep < 1 or any(type(step) is not int or step < 0 for step in protected):
        raise ValueError('HF sync requires a positive keep count and nonnegative protected steps')
    folder = run / '.hf_checkpoint_sync'
    folder.mkdir(exist_ok=True)
    plan = dict(run=str(run), repo=repo, keep=keep, protect=sorted(set(protected)))
    with (folder / 'register.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = folder / 'config.json'
        if target.exists() and json.loads(target.read_text()) != plan:
            raise ValueError('HF sync policy changed for this run; refusing conflicting cleanup')
        write(target, plan)
        with (folder / 'sync.log').open('ab', buffering=0) as log:
            subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'sync', '--run', str(run)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             start_new_session=True, close_fds=True)


def drain(run):
    from huggingface_hub import HfApi
    run = validate_run(run)
    folder = run / '.hf_checkpoint_sync'
    plan = json.loads((folder / 'config.json').read_text())
    with (folder / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        api = HfApi()
        while True:
            try:
                write(folder / 'status.json', {'state': 'SYNCING', 'updated_at': time.time()})
                sync_once(plan, api)
                write(folder / 'status.json', {'state': 'SYNCED', 'updated_at': time.time()})
                return
            except Exception as error:
                # Never retry training or delete unverified recovery files.
                write(folder / 'status.json', {'state': 'RETRY', 'error': str(error), 'updated_at': time.time()})
                print(f'HF checkpoint sync failed; local files retained, retrying in 30s: {error}', flush=True)
                time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('check', 'register', 'sync', 'drain'))
    parser.add_argument('--run', type=Path)
    parser.add_argument('--repo')
    parser.add_argument('--keep', type=int)
    parser.add_argument('--protect', type=json.loads, default=[])
    args = parser.parse_args()
    if args.operation == 'check':
        validate_run(args.run)
        check_access(args.repo)
    elif args.operation == 'register':
        register(args.run, args.repo, args.keep, args.protect)
    else:
        drain(args.run)


if __name__ == '__main__':
    main()
