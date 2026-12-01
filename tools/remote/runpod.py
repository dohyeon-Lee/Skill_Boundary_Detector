#!/usr/bin/env python3
"""Rent one new Pod, prepare verified HF inputs, and submit the frozen training recipe."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.remote import runpod_assets
from tools.runpod import update_ssh_config as api

BASE = 'https://api.runpod.io/v2'
FLAGS = {'--runpod', '--runpod_submit', '--runpod-plan', '--runpod-check'}


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def parse_flags(args):
    forwarded, enabled = [], True
    for arg in args:
        if enabled and arg == '--':
            enabled = False
        if enabled and arg in FLAGS:
            continue
        if enabled and (arg.startswith('--yonsei') or re.fullmatch(r'--\d+', arg)):
            raise ValueError('RunPod cannot be combined with Yonsei or a Slurm allocation')
        forwarded.append(arg)
    return forwarded


def resources(profile):
    result = {key: profile.get(key) for key in ('template_id', 'gpu_type', 'gpu_count', 'disk_gb')}
    for key in ('template_id', 'gpu_type'):
        if not isinstance(result[key], str) or not result[key].strip():
            raise ValueError('Set ' + key + ' in lerobot/skillVLA/servers/runpod.yaml')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', result['template_id']):
        raise ValueError('Invalid RunPod template ID')
    for key in ('gpu_count', 'disk_gb'):
        if type(result[key]) is not int or result[key] <= 0:
            raise ValueError(key + ' must be a positive integer')
    return result


def request(key, route, body=None):
    if body is None:
        return api._api_json(key, BASE + route)
    req = urllib.request.Request(BASE + route, data=json.dumps(body).encode(), method='POST',
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    try:
        with api.api_opener().open(req, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        # Pod/template responses can contain secret environment variables.
        raise ValueError(f'RunPod API HTTP {error.code}: {route}') from None


def plan(script, args, root=ROOT, env=None):
    from tools.remote import yonsei
    env = dict(os.environ if env is None else env)
    if env.get('RUNPOD_POD_ID') or env.get('SBD_REMOTE_ACTIVE'):
        raise ValueError('--runpod rents a new Pod from the lab; inside a Pod run submit_train.sh without that flag')
    if '--runpod-plan' in args and '--runpod-check' in args:
        raise ValueError('Choose --runpod-plan or --runpod-check, not both')
    script = Path(script).absolute()
    relative = script.relative_to(root)
    if script.name != 'submit_train.sh' or not any(part in relative.parts for part in ('train_skillVLA', 'train_pi05')):
        raise ValueError('--runpod currently supports SkillVLA/pi05 submit_train.sh training workflows')
    loader = runpy.run_path(str(root / yonsei.SHARED / 'src/global_config_loader.py'))
    profile = loader['load_global_config'](root / yonsei.SHARED / 'global_config.yaml', server='runpod')
    chosen = resources(profile)
    profile.update(server='runpod', scheduler='local', train_gres='gpu:' + str(chosen['gpu_count']))
    selected = yonsei.selectors(env)
    forwarded = parse_flags(args)
    config, settings = yonsei.resolve_settings(script, forwarded, selected, root)
    inputs = yonsei.input_paths(settings, root) + list(yonsei.configured_file_inputs(config, root))
    inputs = sorted(set(inputs), key=str)
    inputs = [p for p in inputs if not any(p != q and q.is_dir() and p.is_relative_to(q) for q in inputs)]
    # Native launchers resume from last; move that complete training state too.
    output = settings.get('pt_output_dir', settings.get('output_dir'))
    if output and (Path(output) / 'checkpoints/last').is_dir():
        inputs.append(Path(output) / 'checkpoints/last')
    return dict(script=relative.as_posix(), args=forwarded, config=str(config),
        inputs=[str(p) for p in inputs], environment=selected, settings=settings,
        profile=profile, resources=chosen)


def public_plan(value):
    return {key: value[key] for key in ('script', 'args', 'config', 'inputs', 'resources')}


def create_once(audit, key, body):
    """A lost response must never trigger a second paid deployment."""
    if (audit / 'pod.json').is_file():
        return api.fetch_pod(key, json.loads((audit / 'pod.json').read_text())['id'])
    attempted = audit / 'create-request.json'
    if attempted.exists():
        matches = [pod for pod in api.fetch_pods(key) if pod.get('name') == body['name']]
        if len(matches) != 1:
            raise RuntimeError('Previous Pod creation is unconfirmed; inspect the unique Pod name before retrying')
        return api.fetch_pod(key, matches[0]['id'])
    atomic(attempted, body)
    try:
        return request(key, '/pods', body)
    except (OSError, TimeoutError, ValueError):
        matches = [pod for pod in api.fetch_pods(key) if pod.get('name') == body['name']]
        if len(matches) != 1:
            raise RuntimeError('Pod creation unconfirmed; no duplicate request was sent. Inspect ' + body['name']) from None
        return api.fetch_pod(key, matches[0]['id'])


def ssh_options(audit):
    return ['-i', str(Path.home() / '.ssh/id_ed25519'), '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes',
            '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
            '-o', 'StrictHostKeyChecking=accept-new', '-o', 'UserKnownHostsFile=' + str(audit / 'known_hosts')]


def controller(path):
    from tools.remote import yonsei
    audit = path.parent
    with (audit / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        value = json.loads(path.read_text())
        stage = lambda name, **fields: atomic(audit / 'state.json', dict(stage=name, time=time.time(), **fields))
        key = api.load_key(api.KEY_FILE)
        pod_id, ssh = None, None
        try:
            if (audit / 'submitted.json').exists():
                return 0
            stage('preparing_hf_inputs')
            source = Path(value['source'])
            settings = {**value['profile'], **value['settings']}
            inputs = runpod_assets.prepare(source, [Path(p) for p in value['inputs']], settings)
            # Fail before renting a GPU if the configured disk cannot hold even
            # the inputs and a base installation. Training retention stays YAML-owned.
            if sum(row['size'] for row in inputs) + 25 * 2**30 > value['resources']['disk_gb'] * 10**9:
                raise ValueError('Configured disk is too small for inputs + environment; increase disk_gb')
            template = request(key, '/templates/' + value['resources']['template_id'])
            if not isinstance(template, dict):
                raise ValueError('RunPod template is unavailable')
            r = value['resources']
            catalog = request(key, '/catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count=' + str(r['gpu_count']))
            gpu = next((g for g in catalog.get('gpus', []) if g['id'] == r['gpu_type']), None)
            if gpu is None or gpu.get('availability') == 'NONE':
                raise ValueError('Requested GPU is unavailable; no Pod created')
            destination = '/workspace/Skill_Boundary_Detector'
            def relocate(value):
                if value == str(source) or value.startswith(str(source) + '/'):
                    return destination + value[len(str(source)):]
                return value
            forwarded = [arg.split('=', 1)[0] + '=' + relocate(arg.split('=', 1)[1])
                         if arg.startswith('--') and '=' in arg else relocate(arg) for arg in value['args']]
            manifest = dict(project=destination, source=str(source), script=value['script'], args=forwarded,
                environment={k: relocate(v) for k, v in value['environment'].items()}, inputs=inputs,
                groot=str(settings.get('skillvla_backbone', '')).startswith('groot_'),
                gpu_count=r['gpu_count'])
            with (audit / 'manifest.json').open('w') as stream:
                json.dump(manifest, stream)
            packet = audit / 'code'
            packet.mkdir(exist_ok=True)
            yonsei.freeze(source, destination, value['profile'], packet, Path(value['config']),
                          {Path(value['script'])}, settings=value['settings'])
            # The Pod GPU count owns this remote launch's data-parallel world size.
            import yaml
            config = packet / Path(value['config']).relative_to(source)
            recipe = yaml.safe_load(config.read_text())
            recipe.setdefault('training', {}).setdefault('dataloader', {})['gpus'] = r['gpu_count']
            config.write_text(yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True))
            hashes = {}
            with tarfile.open(audit / 'code.tar.gz', 'w:gz') as archive:
                for file in packet.rglob('*'):
                    if file.is_file():
                        relative = file.relative_to(packet).as_posix()
                        hashes[relative] = runpod_assets.sha256(file)
                        archive.add(file, arcname=relative, recursive=False)
            manifest['code_hashes'] = hashes
            atomic(audit / 'manifest.json', manifest)
            body = dict(name=value['name'], templateId=r['template_id'], cloud='SECURE',
                        gpu=dict(id=r['gpu_type'], count=r['gpu_count'], minCudaVersion='12.8'),
                        disk=r['disk_gb'], ports=['22/tcp'], startSsh=True)
            stage('creating_pod')
            pod = create_once(audit, key, body)
            pod_id = pod['id']
            atomic(audit / 'pod.json', dict(id=pod_id, name=value['name'], disk=r['disk_gb']))
            stage('waiting_for_ssh', pod_id=pod_id)
            deadline = time.monotonic() + 1800
            while time.monotonic() < deadline:
                try:
                    host, port = api.endpoint(api.fetch_pod(key, pod_id))
                    ssh = ['ssh', *ssh_options(audit), '-p', str(port), 'root@' + host]
                    if subprocess.run([*ssh, 'true'], capture_output=True, timeout=25).returncode == 0:
                        break
                except (ValueError, OSError, subprocess.TimeoutExpired):
                    pass
                time.sleep(5)
            else:
                raise TimeoutError('Pod SSH did not become ready')
            stage('uploading_code', pod_id=pod_id)
            scp = ['scp', *ssh_options(audit), '-P', str(port)]
            for name in ('code.tar.gz', 'manifest.json'):
                subprocess.run([*scp, str(audit / name), f'root@{host}:/workspace/sbd-{name}'], check=True)
            # Safe data-only extraction, then detach a controller on the Pod.
            bootstrap = (
                "import tarfile,subprocess,os; from pathlib import Path; "
                f"r=Path({destination!r}); r.mkdir(parents=True,exist_ok=True); "
                "tarfile.open('/workspace/sbd-code.tar.gz').extractall(r,filter='data'); "
                "p=r/'tools/remote/runpod.py'; "
                "log=open('/workspace/sbd-training-bootstrap.log','ab'); "
                "subprocess.Popen(['python3','-u',str(p),'bootstrap','/workspace/sbd-manifest.json'],"
                "stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)"
            )
            subprocess.run([*ssh, 'python3 -c ' + shlex.quote(bootstrap)], check=True)
            stage('setting_up', pod_id=pod_id)
            while True:
                result = subprocess.run([*ssh, 'cat /workspace/sbd-training-state.json'], capture_output=True, text=True, timeout=35)
                if result.returncode == 0:
                    state = json.loads(result.stdout)
                    stage(state['stage'], pod_id=pod_id)
                    if state['stage'] == 'submitted':
                        atomic(audit / 'submitted.json', dict(pod_id=pod_id, **state))
                        return 0
                    if state['stage'] == 'failed':
                        raise RuntimeError('Pod bootstrap failed; see /workspace/sbd-training-bootstrap.log')
                time.sleep(10)
        except Exception as error:
            stage('failed', pod_id=pod_id, error=str(error))
            # Stop only a positively failed bootstrap. An ambiguous SSH result
            # must never interrupt a training job which may already be running.
            if pod_id and ssh:
                try:
                    result = subprocess.run([*ssh, 'cat /workspace/sbd-training-state.json'], capture_output=True, text=True, timeout=30)
                    if result.returncode == 0 and json.loads(result.stdout).get('stage') == 'failed':
                        request(key, '/pods/' + pod_id + '/action', {'action': 'stop'})
                        stage('bootstrap_failed_pod_stopped', pod_id=pod_id, error=str(error))
                except Exception:
                    pass
            raise


def bootstrap(path):
    """Executed in the new Pod; use only stdlib until setup_env.sh finishes."""
    manifest = json.loads(path.read_text())
    root = Path(manifest['project'])
    state_path = Path('/workspace/sbd-training-state.json')
    with Path('/workspace/sbd-training-bootstrap.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state_path.is_file() and json.loads(state_path.read_text()).get('stage') == 'submitted':
            return 0
        def stage(name):
            atomic(state_path, dict(stage=name, time=time.time()))
        try:
            # Template secrets are injected into PID 1; SSH may not inherit them.
            for field in Path('/proc/1/environ').read_bytes().split(b'\0'):
                if b'=' in field:
                    key, value = field.split(b'=', 1)
                    if key.decode() in {'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'WANDB_API_KEY'}:
                        os.environ[key.decode()] = value.decode()
            environment = {k: v for k, v in os.environ.items()
                           if not k.startswith(('SLURM_', 'SBD_')) and k not in {'CUDA_VISIBLE_DEVICES', 'VIRTUAL_ENV', 'PYTHONPATH'}}
            environment.update(SBD_SERVER='runpod', SBD_SCHEDULER='local', SBD_REMOTE_ACTIVE='1',
                DEBIAN_FRONTEND='noninteractive', HF_XET_HIGH_PERFORMANCE='1',
                SSL_CERT_FILE='/etc/ssl/certs/ca-certificates.crt')
            for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
                environment.pop(key, None)
            for relative, digest in manifest['code_hashes'].items():
                runpod_assets.logical_path(relative, allow_hidden=True)
                if runpod_assets.sha256(root / relative) != digest:
                    raise ValueError('Transferred code hash mismatch: ' + relative)
            stage('installing_environment')
            subprocess.run(['apt-get', 'update', '-qq'], check=True, env=environment)
            subprocess.run(['apt-get', 'install', '-y', '--no-install-recommends', 'git', 'curl', 'rsync', 'ffmpeg',
                'libegl1', 'libgles2', 'libgl1', 'libglx-mesa0', 'libosmesa6', 'libglib2.0-0',
                'libsm6', 'libxext6', 'libxrender1'], check=True, env=environment)
            subprocess.run(['bash', 'setup_env.sh', '--runpod'], cwd=root, env=environment, check=True)
            stage('downloading_inputs')
            subprocess.run([str(root / '.venv/bin/python'), str(root / 'tools/remote/runpod_assets.py'), str(path)],
                           cwd=root, env=environment, check=True)
            if manifest['groot']:
                subprocess.run(['bash', 'setup_env.sh', '--groot-only'], cwd=root, env=environment, check=True)
            environment.update(manifest['environment'])
            environment['PYTHONPATH'] = str(root / 'lerobot/src')
            stage('submitting')
            result = subprocess.run(['bash', str(root / manifest['script']), *manifest['args']],
                                    cwd=root / Path(manifest['script']).parent, env=environment,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(result.stdout, flush=True)
            if result.returncode:
                raise RuntimeError('Native training launcher failed')
            atomic(state_path, dict(stage='submitted', time=time.time(), launch_output=result.stdout))
            return 0
        except Exception:
            stage('failed')
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('launch'); p.add_argument('--script', required=True); p.add_argument('args', nargs=argparse.REMAINDER)
    p = sub.add_parser('controller'); p.add_argument('plan', type=Path)
    p = sub.add_parser('bootstrap'); p.add_argument('manifest', type=Path)
    args = parser.parse_args()
    if args.action == 'controller':
        return controller(args.plan)
    if args.action == 'bootstrap':
        return bootstrap(args.manifest)
    forwarded = args.args[1:] if args.args[:1] == ['--'] else args.args
    value = plan(args.script, forwarded)
    print(json.dumps(public_plan(value), indent=2, ensure_ascii=False), flush=True)
    if '--runpod-plan' in forwarded:
        print('Plan only: no Pod, uploads, or training submission.')
        return 0
    if '--runpod-check' in forwarded:
        key = api.load_key(api.KEY_FILE)
        template = request(key, '/templates/' + value['resources']['template_id'])
        if not isinstance(template, dict) or not template.get('id'):
            raise ValueError('RunPod template could not be verified')
        catalog = request(key, '/catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count=' + str(value['resources']['gpu_count']))
        gpu = next((g for g in catalog.get('gpus', []) if g['id'] == value['resources']['gpu_type']), None)
        if gpu is None:
            raise ValueError('Requested GPU type is not in the RunPod catalog')
        print('Template and GPU type verified. Availability:', gpu.get('availability', 'unknown'))
        print('Check only: no Pod, uploads, or training submission.')
        return 0
    api.load_key(api.KEY_FILE)
    identifier = time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:10]
    audit = ROOT / '.cache/runpod_launches' / identifier
    audit.mkdir(parents=True)
    value.update(source=str(ROOT), name='sbd-train-' + identifier)
    atomic(audit / 'plan.json', value)
    atomic(audit / 'state.json', dict(stage='queued'))
    with (audit / 'controller.log').open('ab') as log:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), 'controller', str(audit / 'plan.json')],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True)
    (audit / 'controller.pid').write_text(str(child.pid))
    print('RunPod preparation queued: ' + str(audit))
    print('Progress: tail -f ' + shlex.quote(str(audit / 'controller.log')))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print('RunPod dispatch failed: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
