#!/usr/bin/env python3
"""Rent one new Pod, prepare verified HF inputs, and submit the frozen training recipe."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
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


def training_distribution(script, settings, gpu_count):
    """Keep the source SkillVLA effective batch and LR when changing GPU count."""
    if 'train_skillVLA' not in Path(script).parts:
        if gpu_count > 1:
            raise ValueError('Automatic RunPod batch/LR redistribution currently supports SkillVLA training only')
        return None
    source_gpus = int(settings['num_gpus'])
    source_batch = int(settings['batch_size'])
    global_batch = source_batch * source_gpus
    lr = float(settings['lr'])
    if min(source_gpus, source_batch, gpu_count) <= 0 or not math.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid source GPU count, batch size or learning rate')
    if global_batch % gpu_count:
        raise ValueError(f'Global batch {global_batch} is not divisible by RunPod gpu_count={gpu_count}; '
                         'choose a GPU count that preserves the original batch exactly')
    if settings.get('stage1_group_runs_json', '[]') not in ('[]', [], None):
        if source_gpus != gpu_count:
            raise ValueError('RunPod redistribution requires one training model, not a concurrent VSA group')
        return None
    return dict(source_gpu_count=source_gpus, source_batch_size=source_batch,
                gpu_count=gpu_count, global_batch_size=global_batch,
                batch_size=global_batch // gpu_count, lr=lr)


def configure_training_snapshot(path, gpu_count, distribution):
    """Only the frozen copy changes; native run naming still uses the source batch."""
    import yaml
    recipe = yaml.safe_load(path.read_text())
    recipe.setdefault('training', {}).setdefault('dataloader', {})['gpus'] = gpu_count
    recipe.setdefault('slurm', {})['gres'] = f'gpu:{gpu_count}'
    if distribution:
        recipe['_runpod_training'] = distribution
    path.write_text(yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True))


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
    distribution = training_distribution(relative, settings, chosen['gpu_count'])
    inputs = yonsei.input_paths(settings, root) + list(yonsei.configured_file_inputs(config, root))
    inputs = sorted(set(inputs), key=str)
    inputs = [p for p in inputs if not any(p != q and q.is_dir() and p.is_relative_to(q) for q in inputs)]
    # Native launchers resume from last; move that complete training state too.
    output = settings.get('pt_output_dir', settings.get('output_dir'))
    if output and (Path(output) / 'checkpoints/last').is_dir():
        inputs.append(Path(output) / 'checkpoints/last')
    lifecycle = None
    if 'train_skillVLA' in relative.parts and relative.parent.name == 'VSA':
        from tools.runpod.training_lifecycle import policy
        lifecycle = policy({**profile, **settings}, root, '/workspace/Skill_Boundary_Detector')
    return dict(script=relative.as_posix(), args=forwarded, config=str(config),
        inputs=[str(p) for p in inputs], environment=selected, settings=settings,
        profile=profile, resources=chosen, training_lifecycle=lifecycle,
        training_distribution=distribution)


def public_plan(value):
    return {key: value.get(key) for key in ('script', 'args', 'config', 'inputs', 'resources',
                                          'training_lifecycle', 'training_distribution')}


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
    runpod_assets.configure_network()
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
            if value.get('training_lifecycle'):
                from huggingface_hub import HfApi
                HfApi().auth_check(value['training_lifecycle']['repo'], repo_type='model', write=True)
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
                gpu_count=r['gpu_count'], training_lifecycle=value.get('training_lifecycle'))
            with (audit / 'manifest.json').open('w') as stream:
                json.dump(manifest, stream)
            packet = audit / 'code'
            packet.mkdir(exist_ok=True)
            if not value.get('code_frozen'):
                yonsei.freeze(source, destination, value['profile'], packet, Path(value['config']),
                              {Path(value['script'])}, settings=value['settings'])
            config = packet / Path(value['config']).relative_to(source)
            configure_training_snapshot(config, r['gpu_count'], value.get('training_distribution'))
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
                "child=subprocess.Popen(['python3','-u',str(p),'bootstrap','/workspace/sbd-manifest.json'],"
                "stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(child.pid)"
            )
            started = subprocess.run([*ssh, 'python3 -c ' + shlex.quote(bootstrap)],
                                     check=True, capture_output=True, text=True)
            bootstrap_pid = int(started.stdout.strip())
            stage('setting_up', pod_id=pod_id)
            setup_probe = (
                "import json;from pathlib import Path;"
                "s=Path('/workspace/sbd-training-state.json');"
                "v=json.loads(s.read_text()) if s.exists() else {'stage':'starting'};"
                f"p=Path('/proc/{bootstrap_pid}/stat');"
                "v['bootstrap_alive']=p.exists() and p.read_text().rsplit(')',1)[1].split()[0]!='Z';"
                "print(json.dumps(v))"
            )
            setup_deadline = time.monotonic() + 3600
            disconnected = 0
            while time.monotonic() < setup_deadline:
                result = subprocess.run([*ssh, 'python3 -c ' + shlex.quote(setup_probe)],
                                        capture_output=True, text=True, timeout=35)
                if result.returncode == 0:
                    disconnected = 0
                    state = json.loads(result.stdout)
                    stage(state['stage'], pod_id=pod_id)
                    if state['stage'] == 'submitted':
                        atomic(audit / 'submitted.json', dict(pod_id=pod_id, **state))
                        if manifest.get('training_lifecycle'):
                            stage('watching_training', pod_id=pod_id, job_id=state['job_id'])
                            watch_training(audit, key, pod_id, ssh, state)
                        return 0
                    if state['stage'] == 'failed':
                        raise RuntimeError('Pod bootstrap failed; see /workspace/sbd-training-bootstrap.log')
                    if not state['bootstrap_alive']:
                        raise RuntimeError('Pod environment/bootstrap process exited before training submission')
                else:
                    disconnected += 1
                    if disconnected >= 10:
                        raise RuntimeError('Lost contact with the Pod during training setup')
                time.sleep(10)
            raise TimeoutError('Pod training setup did not finish within one hour')
        except Exception as error:
            stage('failed', pod_id=pod_id, error=str(error))
            # This controller owns a newly created Pod. The requested lifecycle
            # stops it on any startup/submission/monitoring error, keeping disk.
            if pod_id:
                try:
                    request(key, '/pods/' + pod_id + '/action', {'action': 'stop'})
                    stage('failed_pod_stop_requested', pod_id=pod_id, error=str(error))
                except Exception:
                    pass
            raise


def watch_training(audit, key, pod_id, ssh, receipt):
    """Lab-side guard also covers a remote lifecycle process crashing at startup."""
    root = '/workspace/Skill_Boundary_Detector'
    job, watcher = str(receipt['job_id']), int(receipt['lifecycle_pid'])
    if not job.isdigit():
        raise ValueError('Invalid submitted local job ID')
    probe = (
        "import json,os;from pathlib import Path;"
        f"p=Path({root!r})/'.cache/local_jobs'/{job!r};"
        "e=p.with_suffix('.exit');"
        f"w=Path('/proc/{watcher}/stat');"
        "print(json.dumps({'exit':e.read_text().strip() if e.exists() else None,"
        "'watcher_alive':w.exists() and w.read_text().rsplit(')',1)[1].split()[0]!='Z'}))"
    )
    failures = 0
    while True:
        pod = api.fetch_pod(key, pod_id)
        if pod.get('status') in {'EXITED', 'STOPPED', 'TERMINATED'}:
            atomic(audit / 'state.json', dict(stage='pod_stopped', pod_id=pod_id, time=time.time()))
            return
        result = subprocess.run([*ssh, 'python3 -c ' + shlex.quote(probe)],
                                capture_output=True, text=True, timeout=35)
        if result.returncode:
            failures += 1
            if failures >= 10:
                raise RuntimeError('Training monitoring lost contact with the owned Pod')
        else:
            failures = 0
            state = json.loads(result.stdout)
            if state['exit'] not in (None, '0') or not state['watcher_alive']:
                request(key, '/pods/' + pod_id + '/action', {'action': 'stop'})
                atomic(audit / 'state.json', dict(stage='training_error_stop_requested',
                    pod_id=pod_id, exit_code=state['exit'], time=time.time()))
                return
        time.sleep(10)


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
                    if key.decode() in {'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'WANDB_API_KEY', 'RUNPOD_API_KEY', 'RUNPOD_POD_ID'}:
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
            if manifest.get('training_lifecycle'):
                environment['SBD_GPU_GUARD_TERMINAL_ON_OOM'] = '1'
                if not environment.get('RUNPOD_API_KEY') or not environment.get('RUNPOD_POD_ID'):
                    raise ValueError('RunPod automatic stop requires the Pod scoped API key and ID')
                subprocess.run([str(root / '.venv/bin/python'), '-c',
                    'from huggingface_hub import HfApi;import sys;HfApi().auth_check(sys.argv[1],repo_type="model",write=True)',
                    manifest['training_lifecycle']['repo']], env=environment, check=True)
            stage('submitting')
            result = subprocess.run(['bash', str(root / manifest['script']), *manifest['args']],
                                    cwd=root / Path(manifest['script']).parent, env=environment,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(result.stdout, flush=True)
            if result.returncode:
                raise RuntimeError('Native training launcher failed')
            receipt = dict(stage='submitted', time=time.time(), launch_output=result.stdout)
            if manifest.get('training_lifecycle'):
                jobs = re.findall(r'Submitted local job (\d+)', result.stdout)
                if len(jobs) != 1:
                    raise ValueError('Expected exactly one submitted VSA local job')
                with Path('/workspace/sbd-training-lifecycle.log').open('ab') as log:
                    child = subprocess.Popen([str(root / '.venv/bin/python'), '-u',
                        str(root / 'tools/runpod/training_lifecycle.py'), str(path), jobs[0]],
                        cwd=root, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True)
                receipt.update(job_id=jobs[0], lifecycle_pid=child.pid)
            atomic(state_path, receipt)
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
    # Freeze before returning the shell prompt. Long HF preparation must not
    # pick up YAML/code edits made for the user's next experiment.
    from tools.remote import yonsei
    packet = audit / 'code'
    packet.mkdir()
    print('Freezing training code and YAML...', flush=True)
    yonsei.freeze(ROOT, '/workspace/Skill_Boundary_Detector', value['profile'], packet,
                  Path(value['config']), {Path(value['script'])}, settings=value['settings'])
    value['code_frozen'] = True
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
