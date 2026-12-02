#!/usr/bin/env python3
"""Local CPU conversion or execution inside an existing managed Slurm allocation.

Example: ./prepare_dataset.sh --75000 --16
The first numeric selector is the existing job, the second the episode workers.
No new GPU allocation, Slurm step or direct compute-node SSH is requested.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys
import uuid

import yaml

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'lerobot/src/lerobot').is_dir())


def load_settings(path):
    # Help and argument errors should not initialize video/HDF5/numerical libs.
    from prepare_dataset import load_settings as load_raw
    return load_raw(path)

RUNNER = ROOT / 'lerobot/skillVLA/libero/configs/src/srun_session.py'
GLOBAL_CONFIG_PATH = ROOT / 'lerobot/skillVLA/droid/configs/global_config.yaml'


def positive(value):
    if not re.fullmatch(r'[1-9][0-9]*', str(value)):
        raise argparse.ArgumentTypeError('Use a positive integer without leading zeroes')
    return int(value)


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f'{option_string} was specified more than once')
        setattr(namespace, self.dest, values)


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-id', type=positive, action=Once, help='Existing RUNNING managed Slurm job; never creates a new allocation')
    parser.add_argument('--workers', type=positive, action=Once, help='Episode workers; overrides the YAML')
    parser.add_argument('--config', type=Path, default=HERE.parent / 'dataset_config.yaml')
    parser.add_argument('--dataset', help='Named source from DROID global_config.yaml; does not edit the active selection')
    parser.add_argument('--group', help='Group for an explicitly selected source (conversion preserves complete trajectories)')
    parser.add_argument('--download', action='store_true', help='Download the selected realworld HF folder, verify it, then convert')
    parser.add_argument('--shell', action='store_true', help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Validate and print the plan without enqueueing anything')
    mode.add_argument('--verify', action='store_true', help='Decode and verify an existing completed dataset')
    expanded, numeric, value_next = [], 0, False
    for token in argv:
        if value_next:
            expanded.append(token)
            value_next = False
        elif re.fullmatch(r'--[0-9]+', token):
            numeric += 1
            if numeric > 2:
                parser.error('Use at most --JOB_ID --WORKERS')
            expanded.extend(['--job-id' if numeric == 1 else '--workers', token[2:]])
        else:
            expanded.append(token)
            value_next = token in ('--config', '--job-id', '--workers', '--dataset', '--group')
    return parser.parse_args(expanded)


def shared_runner():
    return runpy.run_path(str(RUNNER))


def load_configuration(args):
    local = yaml.safe_load(args.config.read_text()) or {}
    global_config = yaml.safe_load(GLOBAL_CONFIG_PATH.read_text())
    selected = global_config['droid_dataset']
    registry = runpy.run_path(str(ROOT / 'lerobot/skillVLA/droid/configs/src/dataset_registry.py'))
    source = registry['source_definition'](selected['sources'], args.dataset or selected['name'])
    if local.get('source_format', source.get('source_format')) == 'realworld_lerobot':
        from prepare_realworld import load_settings as load_realworld
        return load_realworld(args.config, args.dataset, args.group)
    if args.dataset and args.dataset != selected['name']:
        raise ValueError(f'Unknown or unsupported preparation dataset: {args.dataset}')
    if args.download:
        raise ValueError('--download requires a registered realworld HF source, e.g. --dataset coffee_making')
    return load_settings(args.config.expanduser().resolve())


def build_plan(args, cfg, allocation=None):
    workers = args.workers if args.workers is not None else cfg['workers']
    cpus = workers * cfg['encoder_threads']
    if allocation and cpus > int(allocation['NumCPUs']):
        raise ValueError(f'{workers} workers x {cfg["encoder_threads"]} encoder threads need {cpus} CPUs; '
                         f'job {args.job_id} has only {allocation["NumCPUs"]}. Nothing was submitted.')
    return {'mode': 'existing_allocation_cpu' if allocation else 'local_cpu',
            'job_id': str(args.job_id) if args.job_id is not None else None,
            'node': allocation.get('NodeList') if allocation else os.uname().nodename,
            'allocation_submit_time': allocation.get('SubmitTime') if allocation else None,
            'workers': workers, 'encoder_threads': cfg['encoder_threads'], 'cpu_budget': cpus,
            'image_transform': cfg['image_transform'], 'image_size': cfg['image_size'],
            'output': cfg['output_path'], 'config': str(args.config.expanduser().resolve()),
            'gpu_compute': False, 'new_allocation': False, 'new_slurm_step': False}


def snapshot_settings(cfg, workers):
    # Freeze the resolved conversion inputs, independent of future live YAML edits.
    keys = ('raw_root', 'calibration_root', 'annotations_path', 'dataset_root', 'output_name',
            'max_episodes', 'episode_ids', 'success_only', 'missing_calibration', 'cameras',
            'image_size', 'image_transform', 'fps', 'remove_skipped_steps', 'video_tail_policy', 'action_mode',
            'external_extrinsics', 'encoder_threads', 'video_crf')
    frozen = {key: cfg[key] for key in keys}
    for key in ('recording_timestamps_root', 'empty_episode_policy', 'realworld_action_mode'):
        if key in cfg:
            frozen[key] = cfg[key]
    frozen['workers'] = workers
    for key in ('source_format', 'hf_source', 'recorded_action_space', 'camera_mapping', 'source_dataset', 'target_dataset'):
        if key in cfg:
            frozen[key] = cfg[key]
    # Conversion children receive this YAML without the parent's --dataset.
    # Explicit paths alone cannot stop registry.configure() inheriting a live
    # filtered_from selection such as play_data_noops.
    if isinstance(cfg.get('droid_dataset'), dict):
        frozen['droid_dataset'] = cfg['droid_dataset']
    return frozen


def write_snapshot(path, cfg, workers):
    frozen = snapshot_settings(cfg, workers)
    with path.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(frozen, stream, sort_keys=False)
    path.chmod(0o600)


def queue(args, cfg, plan, runner):
    # Shared runner validates owner, RUNNING state and exact allocation identity
    # again, then asks the original srun shell's worker to launch this child.
    capsule = ROOT / '.cache/droid_conversions' / uuid.uuid4().hex
    capsule.mkdir(parents=True, mode=0o700)
    config = capsule / 'dataset_config.yaml'
    write_snapshot(config, cfg, plan['workers'])
    runner['private_json'](capsule / 'plan.json', plan)
    options = [f'--job-name=DROID_prepare_{plan["workers"]}workers',
               f'--cpus-per-task={plan["cpu_budget"]}',
               f'--output={capsule}/convert_%j.out', f'--error={capsule}/convert_%j.err',
               str(HERE / 'prepare_in_allocation.sh'), str(args.job_id), str(config),
               str(plan['cpu_budget'])]
    if args.verify:
        options.append('--verify')
    if args.download:
        options.append('--download')
    print(json.dumps(plan, indent=2), flush=True)
    code = runner['submit'](options, existing_job_id=str(args.job_id))
    print(f'Frozen conversion settings / logs: {capsule}', flush=True)
    return code


def download_on_login(cfg, workers):
    """Finish and verify HF input before requesting conversion resources."""
    from hf_source import HubSource
    print(f'Yonsei login-host HF download (no Slurm job): {cfg["raw_root"]}', flush=True)
    manifest = HubSource(cfg['hf_source']).download(cfg['raw_root'], workers=workers)
    size = sum(entry['size'] for entry in manifest['files'])
    print(f'HF download verified: {len(manifest["files"])} files / {size} bytes; '
          'requesting a CPU job for conversion only.', flush=True)


def queue_yonsei(args, cfg, plan):
    """Download on login first, then submit only conversion as one CPU job."""
    # A timeout, checksum error or ENOSPC must fail before any job is submitted.
    # HubSource retains its pinned revision, completed files and Range partials.
    if args.download and not args.verify:
        download_on_login(cfg, plan['workers'])
    capsule = ROOT / '.cache/droid_conversions' / uuid.uuid4().hex
    capsule.mkdir(parents=True, mode=0o700)
    config = capsule / 'dataset_config.yaml'
    write_snapshot(config, cfg, plan['workers'])
    command = ['sbatch', '--parsable', '--job-name=DROID_prepare',
               '--partition=' + str(cfg['cpu_partition']), '--qos=' + str(cfg['cpu_qos']),
               '--cpus-per-task=' + str(plan['cpu_budget']),
               '--mem=' + str(max(16, 2 * plan['workers'])) + 'G', '--time=08:00:00',
               '--output=' + str(capsule / 'convert_%j.out'),
               '--error=' + str(capsule / 'convert_%j.err')]
    if cfg.get('cpu_account'):
        command.append('--account=' + str(cfg['cpu_account']))
    excluded = cfg.get('cpu_exclude_nodes', [])
    if excluded:
        command.append('--exclude=' + (','.join(excluded) if isinstance(excluded, list) else str(excluded)))
    command.extend([str(HERE / 'prepare_cpu_job.sh'), str(config), str(plan['cpu_budget'])])
    if args.verify:
        command.append('--verify')
    # The shared Yonsei sbatch recorder tracks this actual job through completion.
    print(json.dumps({**plan, 'command': command}, indent=2), flush=True)
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    job = result.stdout.strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected sbatch job identity: ' + result.stdout.strip())
    (capsule / 'submitted.json').write_text(json.dumps({**plan, 'job_id': job, 'command': command}, indent=2))
    print(f'Yonsei CPU job {job}; {plan["workers"]} workers; no GPU requested', flush=True)
    print(f'Logs: {capsule}/convert_{job}.out and .err', flush=True)
    return 0


def main(argv=None):
    args = arguments(sys.argv[1:] if argv is None else argv)
    if args.shell and args.job_id is not None:
        raise ValueError('A lab allocation ID cannot be forwarded to Yonsei. Use --workers N instead.')
    cfg = load_configuration(args)
    if args.shell:
        if cfg.get('source_format') != 'realworld_lerobot':
            raise ValueError('Yonsei preparation currently supports registered realworld HF sources; select coffee_making')
        frozen = snapshot_settings(cfg, args.workers or cfg['workers'])
        print('export DROID_PREPARE_SETTINGS=' + shlex.quote(json.dumps(frozen)))
        return 0
    runner, allocation = None, None
    if args.job_id is not None:
        runner = shared_runner()
        allocation = runner['existing_allocation'](str(args.job_id))
    plan = build_plan(args, cfg, allocation)
    remote_cpu = os.environ.get('SBD_REMOTE_ACTIVE') == '1' and os.environ.get('SBD_SERVER') == 'yonsei'
    if remote_cpu:
        if args.job_id is not None:
            raise ValueError('Existing lab allocation IDs cannot be used on Yonsei')
        plan.update(mode='yonsei_cpu_sbatch', new_allocation=True,
                    partition=cfg['cpu_partition'], qos=cfg['cpu_qos'])
    script = 'prepare_realworld.py' if cfg.get('source_format') == 'realworld_lerobot' else 'prepare_dataset.py'
    command = [sys.executable, str(HERE / script), '--config', str(args.config.expanduser().resolve()),
               '--workers', str(plan['workers'])]
    if cfg.get('source_format') == 'realworld_lerobot':
        for option, value in [('--dataset', args.dataset), ('--group', args.group)]:
            if value: command.extend([option, value])
    if args.download:
        command.append('--download')
    if args.dry_run:
        print(json.dumps(plan, indent=2), flush=True)
        # Selection and calibration checks happen locally, without a worker request.
        return subprocess.call([*command, '--dry-run'])
    if allocation:
        return queue(args, cfg, plan, runner)
    if remote_cpu:
        return queue_yonsei(args, cfg, plan)
    if args.verify:
        command.append('--verify')
    return subprocess.call(command)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f'DROID preparation: {error}', file=sys.stderr)
        raise SystemExit(1)
