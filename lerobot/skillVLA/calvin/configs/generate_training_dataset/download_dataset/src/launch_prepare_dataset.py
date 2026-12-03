#!/usr/bin/env python3
"""Prepare locally or on a CPU-only Yonsei job; return only verified output.

The --yonsei launcher downloads no raw data on the lab server. A local detached
receiver waits for the remote verification marker, transfers to a hidden staging
folder, checks every output SHA256 and atomically publishes the converted data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid

import yaml

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'lerobot/src/lerobot').is_dir())
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=15']
HOST = os.environ.get('YONSEI_HOST', 'mdorazi@165.132.142.208')
REMOTE = os.environ.get('YONSEI_PROJECT_ROOT', '/scratch2/mdorazi/Skill_Boundary_Detector')


def run(command, **kwargs):
    return subprocess.run(command, check=True, text=True, **kwargs)


def ssh(command):
    return run([*SSH, HOST, command], capture_output=True).stdout.strip()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(2**20):
            h.update(block)
    return h.hexdigest()


def receive(receipt):
    from remote_zip import atomic_json
    record = json.loads(receipt.read_text())
    target = ROOT / record['output_relative']
    stage = target.with_name('.' + target.name + '.receiving')
    remote_output = REMOTE + '/' + record['output_relative']
    connection_failures = 0
    while True:
        try:
            status = ssh('squeue -h -j ' + shlex.quote(record['job_id']) + ' -o %T')
            ready = ssh('test -f ' + shlex.quote(remote_output + '/verification.json') + ' && echo READY || true')
            connection_failures = 0
        except subprocess.CalledProcessError:
            connection_failures += 1
            if connection_failures >= 12:
                raise
            time.sleep(30)
            continue
        if ready == 'READY':
            break
        if not status:
            record['receiver_state'] = 'REMOTE_ENDED_WITHOUT_VERIFIED_OUTPUT'
            atomic_json(receipt, record)
            return 1
        time.sleep(30)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f'Preserve existing local dataset: {target}')
    checks = json.loads(ssh('cat ' + shlex.quote(remote_output + '/checksums.json')))
    needed = sum(item['size'] for item in checks.values())
    if shutil.disk_usage(target.parent).free < needed + 40 * 2**30:
        raise OSError(28, 'Insufficient lab space for converted CALVIN; no return transfer started')
    stage.mkdir(exist_ok=True)
    run(['rsync', '-az', '--partial', '--exclude=.episodes/', '-e', shlex.join(SSH),
         f'{HOST}:{remote_output}/', str(stage) + '/'])
    checks = json.loads((stage / 'checksums.json').read_text())
    for name, item in checks.items():
        path = stage / name
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe checksum path')
        if path.stat().st_size != item['size'] or digest(path) != item['sha256']:
            raise ValueError(f'Return transfer checksum mismatch: {name}')
    (stage / 'transfer_verified.json').write_text(json.dumps({'source_host': HOST, 'job_id': record['job_id'],
        'files_verified': len(checks), 'verified_at': time.time()}, indent=2) + '\n')
    stage.rename(target)
    record.update(receiver_state='COMPLETED', local_output=str(target))
    atomic_json(receipt, record)
    print(f'CALVIN verified dataset returned: {target}', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE.parent / 'dataset_config.yaml')
    parser.add_argument('--yonsei', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--receive', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.receive:
        try:
            return receive(args.receive)
        except BaseException as error:
            from remote_zip import atomic_json
            record = json.loads(args.receive.read_text())
            record.update(receiver_state='FAILED', receiver_error=str(error),
                storage_failure=isinstance(error, OSError) and error.errno == 28,
                automatic_resubmit=False)
            atomic_json(args.receive, record)
            raise
    forwarded = ['--config', str(args.config.resolve())]
    if args.dry_run:
        forwarded.append('--dry-run')
    if args.verify:
        forwarded.append('--verify')
    if not args.yonsei:
        os.execv(sys.executable, [sys.executable, str(HERE / 'prepare_dataset.py'), *forwarded])
    cfg = yaml.safe_load(args.config.read_text())
    identifier = time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
    relative = '.cache/calvin_prepare/' + identifier
    capsule = ROOT / relative
    capsule.mkdir(parents=True)
    remote_capsule = REMOTE + '/' + relative
    remote_python = REMOTE + '/.venv/bin/python'
    # Source files/config are a private launch snapshot; live YAML edits cannot
    # change the active transfer or its selection hash.
    for path in HERE.glob('*.py'):
        (capsule / path.name).write_bytes(path.read_bytes())
    (capsule / 'dataset_config.yaml').write_bytes(args.config.read_bytes())
    ssh('mkdir -p ' + shlex.quote(remote_capsule))
    run(['rsync', '-az', '-e', shlex.join(SSH), str(capsule) + '/', HOST + ':' + remote_capsule + '/'])
    command = [remote_python, '-u', remote_capsule + '/prepare_dataset.py', '--config', remote_capsule + '/dataset_config.yaml']
    if args.dry_run or args.verify:
        print(ssh(shlex.join(command + (['--verify'] if args.verify else ['--dry-run']))))
        return 0
    cpu_script = capsule / 'prepare.sbatch'
    cpu_script.write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
        'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'
        'export PYTHONUNBUFFERED=1\n' + shlex.join(command) + '\n')
    run(['rsync', '-az', '-e', shlex.join(SSH), str(cpu_script), HOST + ':' + remote_capsule + '/prepare.sbatch'])
    # Standard CPU profile. No training process or GPU allocation is created.
    submit = ['sbatch', '--parsable', '--partition=dell_cpu', '--qos=cpu_qos', '--account=ys_ms',
        '--job-name=CALVIN_prepare_ABC_third', f'--cpus-per-task={cfg.get("cpus_per_task", cfg["workers"] * 4)}',
        '--mem=64G', '--time=24:00:00', '--output=' + remote_capsule + '/prepare_%j.out',
        '--error=' + remote_capsule + '/prepare_%j.err', remote_capsule + '/prepare.sbatch']
    job = ssh(shlex.join(submit)).split(';')[0]
    if not job.isdigit():
        raise ValueError(f'Unexpected Slurm job ID: {job!r}')
    from remote_zip import atomic_json
    receipt = capsule / 'receipt.json'
    atomic_json(receipt, {'job_id': job, 'remote_host': HOST, 'remote_capsule': remote_capsule,
        'output_relative': str(Path(cfg['dataset_root']) / cfg['output_name']),
        'receiver_state': 'WAITING_FOR_REMOTE_VERIFICATION', 'raw_data_on_lab': False})
    with (capsule / 'receive.log').open('a') as stream:
        child = subprocess.Popen([sys.executable, str(capsule / 'launch_prepare_dataset.py'), '--receive', str(receipt)],
            stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    record = json.loads(receipt.read_text()); record['receiver_pid'] = child.pid
    atomic_json(receipt, record)
    print(json.dumps(record, indent=2), flush=True)
    print(f'Receipt: {receipt}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
