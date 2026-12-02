"""Persistent Yonsei monitoring and verified automatic result collection."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.remote.yonsei import SSH_OPTIONS


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def load(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def ensure_daemon(root=ROOT):
    folder = root / '.cache/yonsei_desk'
    folder.mkdir(parents=True, exist_ok=True)
    # The child owns an exclusive process-lifetime lock; duplicate starts exit.
    with (folder / 'daemon.log').open('ab', buffering=0) as log:
        subprocess.Popen([sys.executable, str(ROOT / 'tools/remote/desk.py'),
                          '--root', str(root), 'daemon'], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=log, start_new_session=True, close_fds=True)


def query(host, base, ids):
    from tools.remote.yonsei import endpoint
    endpoint({'remote_host': host, 'remote_project_root': base}, {})
    code = (ROOT / 'tools/remote/probe.py').read_text()
    try:
        result = subprocess.run(['ssh', *SSH_OPTIONS, host, 'python3 -c ' + shlex.quote(code)],
                                input=json.dumps({'base': base, 'ids': ids}),
                                capture_output=True, text=True, timeout=100)
    except subprocess.TimeoutExpired:
        raise RuntimeError('Yonsei 상태 조회 시간 초과; 다음 조회에서 재시도합니다.') from None
    if result.returncode:
        lines = (result.stderr or '').strip().splitlines()
        detail = lines[-1][:250] if lines else 'SSH 연결 종료'
        raise RuntimeError('Yonsei 상태 조회 실패: ' + detail) from None
    return json.loads(result.stdout)


def destination(root, receipt, manifest):
    spec = manifest.get('evaluation') or manifest['preparation']
    relative = Path(spec['output'])
    if relative.is_absolute() or '..' in relative.parts or relative.name in {'outputs', ''}:
        raise ValueError('Invalid result destination')
    parent = root / relative.parent
    if manifest.get('preparation'):
        if relative.parts[0] != 'dataset_DROID' or len(relative.parts) < 2:
            raise ValueError('Invalid converted dataset destination')
        parent.resolve().relative_to((root / 'dataset_DROID').resolve())
    else:
        parent.resolve().relative_to(root.resolve())
    name = relative.name if manifest.get('preparation') or relative.name.endswith('_yonsei') else relative.name + '_yonsei'
    target = parent / name
    # Existing receipts still describe the original remote source path. Resolve
    # only their local destination after SkillVLA PT/FT results are reorganized.
    parts = relative.parts
    if (not manifest.get('preparation') and 'train_skillVLA' in parts
            and 'libero' in parts and 'outputs' in parts
            and any(stage in parts for stage in ('PT', 'FT'))):
        index = parts.index('outputs')
        output_root = root.joinpath(*parts[:index + 1])
        locations = load(output_root / 'output_locations.json', {}).get('locations', {})
        mapped = locations.get(name)
        if mapped:
            candidate = output_root / mapped
            candidate.resolve().relative_to(output_root.resolve())
            target = candidate
            parent = candidate.parent
        elif len(parts) == index + 2:
            family = spec.get('backbone') or (
                'groot' if 'groot' in relative.name.lower()
                or any('groot' in label.lower() for label in spec.get('labels', [])) else 'pi05')
            if family not in {'groot', 'pi05'}:
                raise ValueError('Invalid SkillVLA evaluation backbone')
            parent = output_root / family
            target = parent / name
    # Keep existing local results, including other Yonsei attempts of the same run.
    owner = load(target / 'yonsei_origin.json', {})
    local_partial = bool(manifest.get('preparation')) and target.with_name('.' + target.name + '.building').exists()
    if local_partial or (target.exists() and owner.get('launch_id') != receipt.name):
        name = relative.name.removesuffix('_yonsei') + '_' + receipt.name + '_yonsei'
        target = parent / name
    return target


def repair_paths(folder, old, new):
    """Move embedded absolute report references without touching video bytes."""
    for base, dirs, files in os.walk(folder, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(base) / d).is_symlink()]
        for name in files:
            p = Path(base) / name
            if p.suffix not in {'.html', '.json', '.js', '.css', '.m3u8'} or p.is_symlink():
                continue
            text = p.read_text(errors='strict')
            if old in text:
                p.write_text(text.replace(old, str(new)))


def collect(root, receipt, manifest):
    """Resume an interrupted transfer; publish only after an rsync checksum check."""
    spec = manifest.get('evaluation') or manifest['preparation']
    relative = Path(spec['output'])
    target = destination(root, receipt, manifest)
    if load(target / 'yonsei_origin.json', {}).get('launch_id') == receipt.name:
        return str(target)  # Recover a daemon restart immediately after publication.
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    stage = parent / ('.yonsei-' + receipt.name + '.partial')
    stage.mkdir(exist_ok=True)
    storage = spec.get('storage_project', manifest['project'])
    remote = str(Path(storage) / relative)
    if not remote.startswith(storage.rstrip('/') + '/'):
        raise ValueError('Invalid remote result path')
    transport = 'ssh ' + shlex.join(SSH_OPTIONS)
    common = ['rsync', '-rlt', '--safe-links', '--protect-args', '--timeout=120',
              '-e', transport]
    source = manifest['host'] + ':' + remote.rstrip('/') + '/'
    with (receipt / 'collection.log').open('ab', buffering=0) as log:
        subprocess.run([*common, '--partial-dir=.yonsei-partial', source, str(stage) + '/'],
                       stdout=log, stderr=log, check=True, timeout=24 * 3600)
        verified = subprocess.run([*common, '--checksum', '--dry-run', '--itemize-changes',
                                   source, str(stage) + '/'],
                                  capture_output=True, text=True, check=True, timeout=24 * 3600)
    if verified.stdout.strip():
        raise RuntimeError('Remote results changed during transfer; retrying next poll')
    if manifest.get('preparation'):
        marker = load(stage / 'conversion_manifest.json', {})
        if marker.get('format') != 'skillvla_realworld/v1' or not marker.get('request_sha256'):
            raise ValueError('Remote conversion has no verified completion manifest')
        verifier = root / 'lerobot/skillVLA/droid/configs/generate_training_dataset/download_dataset/src/prepare_realworld.py'
        # Keep original provenance paths/fingerprints unchanged; only validate
        # the converted tree. Raw HF data is not collected.
        environment = {**os.environ, 'PYTHONPATH': str(root / 'lerobot/src'),
                       'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
                       'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        with (receipt / 'collection.log').open('ab', buffering=0) as log:
            subprocess.run([sys.executable, str(verifier), '--verify-path', str(stage)],
                           env=environment, stdout=log, stderr=log, check=True, timeout=24 * 3600)
    else:
        repair_paths(stage, remote, target)
        if storage != manifest['project']:
            repair_paths(stage, str(Path(manifest['project']) / relative), target)
    atomic(stage / 'yonsei_origin.json', {'launch_id': receipt.name, 'host': manifest['host'],
           'remote_output': remote, 'collected_at': time.time(), 'verified': 'rsync-checksum'})
    # No replacement of an existing result folder. A completed receipt is immutable.
    if target.exists():
        raise FileExistsError('Result destination already exists: ' + str(target))
    stage.rename(target)
    return str(target)


class Worker:
    def __init__(self, root=ROOT, probe=query, collector=collect):
        self.root, self.probe, self.collector = root, probe, collector
        self.folder = root / '.cache/yonsei_desk'
        self.receipts = root / '.cache/yonsei_launches'
        self.inflight = {}
        self.lock = threading.Lock()
        from tools.remote.notifications import Outbox
        self.notifications = Outbox(root)

    def transfer(self, receipt, manifest):
        try:
            atomic(receipt / 'collection.json', {'state': 'TRANSFERRING', 'started_at': time.time()})
            target = self.collector(self.root, receipt, manifest)
            atomic(receipt / 'collection.json', {'state': 'COLLECTED', 'path': target,
                                                'finished_at': time.time()})
        except Exception as error:
            atomic(receipt / 'collection.json', {'state': 'RETRY', 'error': str(error)[:1000],
                                                'retry_after': time.time() + 120})
        finally:
            with self.lock:
                self.inflight.pop(receipt.name, None)

    def transfer_checkpoints(self, receipt, manifest, events):
        from tools.remote.checkpoints import collect_one, acknowledge
        path = receipt / 'checkpoint_sync.json'
        value = load(path, {'completed': {}})
        try:
            for event in sorted(events, key=lambda e: (e['output'], e['step'])):
                value.update(state='TRANSFERRING', current_step=event['step'], updated_at=time.time())
                atomic(path, value)
                target = collect_one(self.root, receipt, manifest, event)
                acknowledge(manifest, receipt, event)
                value.setdefault('completed', {})[event['id']] = {'step': event['step'], 'path': target}
                value.pop('error', None)
                value.pop('retry_after', None)
                atomic(path, value)
            value.update(state='WATCHING', updated_at=time.time())
            atomic(path, value)
        except Exception as error:
            value.update(state='RETRY', error=str(error)[:1000], retry_after=time.time()+120)
            atomic(path, value)
        finally:
            with self.lock:
                self.inflight.pop(receipt.name + ':checkpoints', None)

    def poll(self):
        manifests, groups, rows = {}, {}, {}
        for path in sorted(self.receipts.glob('*/launch.json'), reverse=True)[:200]:
            manifest = load(path)
            if not manifest or not (path.parent / 'remote.json').is_file():
                continue
            identifier = path.parent.name
            manifests[identifier] = manifest
            collection = load(path.parent / 'collection.json', {})
            cached = load(path.parent / 'desk_status.json', {})
            rows[identifier] = {'id': identifier, 'script': manifest.get('script', ''),
                'created_at': manifest.get('created_at') or path.stat().st_mtime,
                'host': manifest['host'], 'evaluation': manifest.get('evaluation'),
                'training': manifest.get('training'),
                'preparation': manifest.get('preparation'),
                'collection': collection, **cached}
            if collection.get('state') == 'COLLECTED' or (cached.get('state') in {'FAILED', 'CANCELLED'} and not manifest.get('training')):
                continue
            if cached.get('state') == 'COMPLETED' and not (manifest.get('evaluation') or manifest.get('training') or manifest.get('preparation')):
                continue
            if manifest.get('dry_run'):
                rows[identifier]['state'] = 'DRY_RUN'
                continue
            key = (manifest['host'], manifest['profile']['project'])
            groups.setdefault(key, []).append(identifier)
        errors = []
        for (host, base), ids in groups.items():
            try:
                snapshots = self.probe(host, base, ids)
                for row in snapshots:
                    identifier = row['id']
                    receipt = self.receipts / identifier
                    atomic(receipt / 'desk_status.json', row)
                    rows[identifier].update(row)
                    rows[identifier].pop('connection_error', None)
                    collection = load(receipt / 'collection.json', {})
                    if row.get('checkpoints') and manifests[identifier].get('training'):
                        sync = load(receipt / 'checkpoint_sync.json', {})
                        if sync.get('retry_after', 0) <= time.time():
                            with self.lock:
                                key = identifier + ':checkpoints'
                                if key not in self.inflight and len(self.inflight) < 2:
                                    thread = threading.Thread(target=self.transfer_checkpoints,
                                        args=(receipt, manifests[identifier], row['checkpoints']), daemon=True)
                                    self.inflight[key] = thread
                                    thread.start()
                    if row['state'] == 'COMPLETED' and (manifests[identifier].get('evaluation') or manifests[identifier].get('preparation')):
                        if (collection.get('state') != 'COLLECTED' and
                                collection.get('retry_after', 0) <= time.time()):
                            with self.lock:
                                if identifier not in self.inflight and len(self.inflight) < 2:
                                    thread = threading.Thread(target=self.transfer,
                                        args=(receipt, manifests[identifier]), daemon=True)
                                    self.inflight[identifier] = thread
                                    thread.start()
            except Exception as error:
                detail = str(error)[:500]
                errors.append({'host': host, 'error': detail})
                for identifier in ids:
                    rows[identifier]['connection_error'] = detail
        for identifier, row in rows.items():
            row['collection'] = load(self.receipts / identifier / 'collection.json', row['collection'])
            if row.get('training'):
                row['checkpoint_sync'] = load(self.receipts / identifier / 'checkpoint_sync.json', {'state': 'WATCHING', 'completed': {}})
        self.notifications.poll(rows, manifests)
        value = {'updated_at': time.time(), 'jobs': list(rows.values()), 'errors': errors,
                 'interval': 30, 'automatic_collection': True}
        atomic(self.folder / 'state.json', value)
        return value


class Refresh:
    def __init__(self, folder):
        self.folder = folder

    def set(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / 'refresh').touch()


class Monitor:
    """Desk adapter. The collector keeps running when this UI closes."""
    def __init__(self, root=ROOT):
        self.root = root
        self.folder = root / '.cache/yonsei_desk'
        self.refresh = Refresh(self.folder)

    def start(self):
        ensure_daemon(self.root)

    def close(self):
        pass

    def snapshot(self):
        state = load(self.folder / 'state.json', {'jobs': [], 'errors': [], 'updated_at': None})
        for row in state.get('jobs', []):
            row['cancel'] = load(self.root / '.cache/yonsei_launches' / row['id'] / 'cancel.json', {})
            row['can_cancel'] = bool(row.get('job_ids') and not row.get('existing_allocation') and
                                     row.get('state') in {'PENDING', 'RUNNING', 'ACCOUNTING', 'FINALIZING'})
        return {**state, 'stale': not state.get('updated_at') or time.time() - state['updated_at'] > 150}

    def cancel(self, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', identifier):
            raise ValueError('Invalid launch identity')
        row = next((r for r in self.snapshot().get('jobs', []) if r['id'] == identifier), None)
        if not row or not row.get('can_cancel'):
            raise ValueError('실행 중이거나 대기 중인 Yonsei batch 잡만 취소할 수 있습니다.')
        receipt = self.root / '.cache/yonsei_launches' / identifier
        manifest = load(receipt / 'launch.json')
        from tools.remote.yonsei import endpoint
        host, base = endpoint({'remote_host': manifest['host'],
                               'remote_project_root': manifest['profile']['project']}, {})
        with (receipt / 'cancel.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if load(receipt / 'cancel.json', {}).get('status') == 'requested':
                raise ValueError('이미 취소를 요청했습니다. 상태 확인을 기다리세요.')
            code = (ROOT / 'tools/remote/cancel.py').read_text()
            try:
                result = subprocess.run(['ssh', *SSH_OPTIONS, host, 'python3 -c ' + shlex.quote(code)],
                    input=json.dumps({'base': base, 'id': identifier}),
                    capture_output=True, text=True, timeout=60)
                if result.returncode:
                    raise ValueError((result.stderr.strip().splitlines() or ['취소 요청 실패'])[-1][:500])
                value = json.loads(result.stdout)
                atomic(receipt / 'cancel.json', value)
            except (ValueError, OSError, subprocess.TimeoutExpired) as error:
                atomic(receipt / 'cancel.json', {'status': 'uncertain', 'error': str(error)[:500]})
                raise ValueError(str(error)) from None
        self.refresh.set()
        return value


def daemon(root):
    folder = root / '.cache/yonsei_desk'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'daemon.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        atomic(folder / 'daemon.json', {'pid': os.getpid(), 'started_at': time.time()})
        worker = Worker(root)
        while True:
            try:
                (folder / 'refresh').unlink(missing_ok=True)
                worker.poll()
            except Exception as error:
                print('Yonsei monitor: ' + str(error), flush=True)
            for _ in range(30):
                if (folder / 'refresh').exists():
                    break
                time.sleep(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('action', choices=['daemon', 'once'])
    options = parser.parse_args()
    if options.action == 'daemon':
        daemon(options.root)
    else:
        print(json.dumps(Worker(options.root).poll(), ensure_ascii=False))
