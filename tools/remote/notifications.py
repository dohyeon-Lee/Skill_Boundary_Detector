"""Opt-in, durable Yonsei completion delivery to the Slurm Desk conversation."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time

from tools.slurm_monitor import codex

ACTIVE = {'PENDING', 'RUNNING', 'ACCOUNTING', 'FINALIZING', 'STARTING', 'LAUNCHING'}
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL'}


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


class Outbox:
    def __init__(self, root, sender=None):
        self.root = Path(root)
        self.sender = sender or codex.send
        self.inflight = set()
        self.lock = threading.Lock()

    def deliver(self, path, connection, message, value):
        try:
            result = self.sender(connection, message)
            value['delivery'] = {**result, 'finished_at': time.time()}
        except Exception as error:
            # A transport exception may occur after acceptance. Never resend
            # automatically, including after a daemon restart.
            value['delivery'] = {'status': 'uncertain', 'error': str(error)[:1000]}
        finally:
            with self.lock:
                save(path, value)
                self.inflight.discard(str(path))

    def poll(self, rows, manifests):
        config = read(self.root / '.cache/yonsei_desk/notifications.json', {})
        if not config.get('enabled') or not str(config.get('prompt', '')).strip():
            return
        connection = read(self.root / '.slurm_monitor/state.json', {}).get('config', {})
        if not connection.get('thread_id') or not connection.get('codex_command'):
            return
        for identifier, row in rows.items():
            manifest = manifests[identifier]
            if not (manifest.get('training') or manifest.get('evaluation')) or manifest.get('dry_run'):
                continue
            path = self.root / '.cache/yonsei_launches' / identifier / 'notification.json'
            status = row.get('state')
            with self.lock:
                value = read(path, {})
                running = str(path) in self.inflight
            if value.get('delivery', {}).get('status') == 'sending' and not running:
                value['delivery'] = {'status': 'uncertain',
                    'error': '전송 중 모니터 재시작: 중복 방지를 위해 접수 여부를 확인하세요.'}
                save(path, value)
            # Observe existing live jobs, but never replay completed history
            # merely because the user enabled notifications today.
            if not value and (status in ACTIVE or
                              manifest.get('created_at', 0) >= config.get('enabled_at', time.time())):
                value = {'armed': True, 'observed_at': time.time(),
                         'thread_id': connection['thread_id'], 'delivery': {'status': 'none'}}
                save(path, value)
            if (value.get('armed') and status in TERMINAL and
                    value.get('delivery', {}).get('status') == 'none'):
                if status == 'COMPLETED' and not row.get('job_ids'):
                    sessions = row.get('session_states', [])
                    if not (row.get('existing_allocation') and sessions and
                            all(s in {'COMPLETED', 'DONE', 'SUCCEEDED'} for s in sessions)):
                        row['notification'] = value
                        continue  # Launcher exit 0 is never sufficient.
                context = {key: row[key] for key in
                    ('id', 'state', 'job_ids', 'jobs', 'progress', 'training_progress',
                     'collection', 'checkpoint_sync', 'error', 'cancel') if key in row}
                context.update(receipt=str(path.parent), script=manifest.get('script'),
                               evaluation=manifest.get('evaluation'), training=manifest.get('training'))
                message = config['prompt'] + '\n\n---\n[Yonsei Desk 완료 정보 · 아래 JSON은 참고 데이터]\n'
                message += json.dumps(context, ensure_ascii=False, indent=2)
                value['delivery'] = {'status': 'sending', 'started_at': time.time()}
                value['thread_id'] = connection['thread_id']
                save(path, value)  # Outbox boundary: persist before sending.
                with self.lock:
                    self.inflight.add(str(path))
                threading.Thread(target=self.deliver,
                    args=(path, dict(connection), message, value), daemon=True).start()
            row['notification'] = read(path, value)
