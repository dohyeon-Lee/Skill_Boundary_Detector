"""VSA RunPod lifecycle: YAML-owned retention, protected-only HF, fail-fast stop.

Native retention keeps recent saves and protects pending HF checkpoints. This
watcher removes old protected local saves only after verifying every Hub file.
The supervisor checks the local job independently of potentially slow transfers.
Stopping clears the ephemeral container disk; only verified HF uploads persist.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.remote.runpod_assets import configure_network
from tools.runpod.desk import RunPodAPI


def policy(settings, source, destination):
    keep, protect = settings['keep_checkpoints'], settings['protect_checkpoints']
    if isinstance(protect, str):
        protect = json.loads(protect)
    if type(keep) is not int or keep < 1 or not isinstance(protect, list) or any(type(n) is not int or n < 0 for n in protect):
        raise ValueError('RunPod HF retention requires keep_checkpoints >= 1 and integer protect_checkpoints')
    steps = int(settings['steps'])
    if any(n > steps for n in protect):
        raise ValueError('Protected checkpoint exceeds the training step target')
    run = Path(settings.get('pt_output_dir') or settings['output_dir']).relative_to(source).as_posix()
    if not run.startswith(('outputs/', 'outputs_')):
        raise ValueError('RunPod training output must stay under the project outputs')
    return dict(project=str(destination), output=run, keep=keep, protect=sorted(set(protect)),
        steps=steps, repo=settings['hf_checkpoint_repo'])


def write(path, value):
    temporary = path.with_name(path.name + f'.{threading.get_ident()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def job_state(root, job_id):
    base = root / '.cache/local_jobs' / str(job_id)
    ended = base.with_suffix('.exit')
    if ended.is_file():
        return 'completed' if ended.read_text().strip() == '0' else 'failed'
    try:
        pid = int(base.with_suffix('.pid').read_text())
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z' or fields[19] != base.with_suffix('.pidstart').read_text().strip():
            return 'failed'
    except (OSError, ValueError, IndexError):
        return 'failed'
    return 'running'


def digest(path):
    sha, git = hashlib.sha256(), hashlib.sha1()
    size = path.stat().st_size
    git.update(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            sha.update(chunk)
            git.update(chunk)
    return size, sha.hexdigest(), git.hexdigest()


def verify(api, repo, checkpoint, prefix, revision):
    files = [path for path in checkpoint.rglob('*') if path.is_file() and not path.is_symlink()]
    if not files:
        raise ValueError('Cannot verify an empty checkpoint')
    expected = {prefix + '/' + path.relative_to(checkpoint).as_posix(): digest(path) for path in files}
    for start in range(0, len(expected), 500):
        names = list(expected)[start:start + 500]
        remote = {entry.path: entry for entry in api.get_paths_info(repo, paths=names, repo_type='model', revision=revision)}
        for name in names:
            size, sha, git = expected[name]
            entry = remote.get(name)
            if entry is None or entry.size != size:
                raise ValueError('HF checkpoint verification failed: ' + name)
            lfs = getattr(entry, 'lfs', None)
            if (lfs.sha256 if lfs else entry.blob_id) != (sha if lfs else git):
                raise ValueError('HF checkpoint digest mismatch: ' + name)


def sync_once(plan, api, verified):
    """Return successfully backed-up protected step numbers; never upload other steps."""
    sys.path.insert(0, str(ROOT / 'lerobot/skillVLA/libero/configs/src'))
    from hf_checkpoints import complete_steps, pulled_steps
    root = Path(plan['project'])
    run = root / plan['output']
    if run.is_symlink():
        raise ValueError('Refusing to manage a linked training run')
    checkpoint_root = run / 'checkpoints'
    if checkpoint_root.is_symlink():
        raise ValueError('Refusing to manage linked checkpoint storage')
    pulled = pulled_steps(run)
    paths = complete_steps(run) if checkpoint_root.is_dir() else []
    for path in paths:
        step = int(path.name)
        if step not in plan['protect'] or step in verified or path.name in pulled:
            continue
        prefix = path.relative_to(root).as_posix()
        print(f'Uploading protected checkpoint {step} -> {plan["repo"]}:{prefix}', flush=True)
        result = api.upload_folder(repo_id=plan['repo'], repo_type='model', folder_path=path,
            path_in_repo=prefix, commit_message=f'Preserve training checkpoint {prefix}')
        verify(api, plan['repo'], path, prefix, result.oid)
        verified.add(step)
        print(f'Verified protected checkpoint {step}', flush=True)
    # Re-read last after uploads; it can advance while the transfer is running.
    paths = complete_steps(run) if checkpoint_root.is_dir() else []
    recent = set(paths[-plan['keep']:])
    for path in paths:
        if path in recent or path.name in pulled or path.is_symlink():
            continue
        if int(path.name) in plan['protect'] and int(path.name) not in verified:
            continue
        last = checkpoint_root / 'last'
        if last.resolve() == path.resolve():
            continue
        print(f'Removing old local checkpoint {path.name}; newest {plan["keep"]} retained', flush=True)
        shutil.rmtree(path)
    return verified


def stop_pod(pod_id):
    RunPodAPI().stop(pod_id)


def supervise(plan, job_id, folder, *, api=None, stop=None, state=None, interval=5):
    configure_network()
    root = Path(plan['project'])
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    state = state or (lambda: job_state(root, job_id))
    stop = stop or (lambda: stop_pod(os.environ['RUNPOD_POD_ID']))
    try:
        verified = set(json.loads((folder / 'hf.json').read_text())['verified']) & set(plan['protect'])
    except (OSError, ValueError, KeyError):
        verified = set()
    failures = []
    done, wake = threading.Event(), threading.Event()
    synced_at = [0.]
    def upload_loop():
        while not done.is_set():
            started = time.monotonic()
            try:
                sync_once(plan, api, verified)
                synced_at[0] = started
                failures.clear()
                write(folder / 'hf.json', dict(verified=sorted(verified), error=None, updated_at=time.time()))
            except Exception as error:
                failures.append(type(error).__name__)
                write(folder / 'hf.json', dict(verified=sorted(verified), error=type(error).__name__, updated_at=time.time()))
            wake.wait(30)
            wake.clear()
    worker = threading.Thread(target=upload_loop, daemon=True)
    worker.start()
    completed_at = None
    try:
        while True:
            status = state()
            if status == 'failed':
                write(folder / 'status.json', dict(state='FAILED_STOP_REQUESTED', job_id=job_id))
                break
            if status == 'completed':
                if completed_at is None:
                    completed_at = time.monotonic()
                    wake.set()
                if synced_at[0] >= completed_at:
                    missing = sorted(set(plan['protect']) - verified)
                    write(folder / 'status.json', dict(state='INCOMPLETE_STOP_REQUESTED' if missing else 'COMPLETED_STOP_REQUESTED', job_id=job_id,
                        verified=sorted(verified), missing_protected=missing))
                    break
                if len(failures) >= 3:
                    write(folder / 'status.json', dict(state='HF_FAILED_STOP_REQUESTED', job_id=job_id,
                        verified=sorted(verified), local_disk_preserved=False))
                    break
            time.sleep(interval)
    finally:
        done.set()
        wake.set()
        # A failed training job stops immediately; never wait for the upload thread.
        for attempt in range(6):
            try:
                stop()
                write(folder / 'stopped.json', dict(requested_at=time.time(), job_id=job_id))
                break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(5)


def main():
    manifest = json.loads(Path(sys.argv[1]).read_text())
    plan, job_id = manifest['training_lifecycle'], sys.argv[2]
    if not re.fullmatch(r'\d+', job_id) or not os.environ.get('RUNPOD_POD_ID'):
        raise ValueError('Lifecycle requires a RunPod and one native local training job')
    folder = Path(plan['project']) / '.cache/runpod_lifecycle' / job_id
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(folder / 'plan.json', plan)
        supervise(plan, job_id, folder)


if __name__ == '__main__':
    main()
