"""Encode a selected DROID FSQ and attach calibrated SkillVLA training targets.

Controller action/state stay joint-velocity8/joint-position8. Spatial targets
use pose6 at the user-defined TCP, independently of the FSQ representation.
Original images, calibration, frame IDs and episode IDs are never rewritten.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import sys

import numpy as np
from lerobot.policies.skillVLA.calibrated_targets import (
    GEOMETRY_VERSION, tcp_pose, project_native_points, legacy_focus_matrix,
)

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'lerobot/src/lerobot').is_dir())
CONFIGS = ROOT / 'lerobot/skillVLA/droid/configs'
SHARED = ROOT / 'lerobot/skillVLA/libero/configs/train_skillVLA/build_data/src'
FSQ_PLAN = runpy.run_path(str(CONFIGS / 'train_skills/FSQ/eval/src/config.py'))


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def settings(config):
    stage = str(config.get('mode', 'pt')).lower()
    if stage not in {'pt', 'ft'}:
        raise ValueError('SkillVLA build mode must be pt or ft')
    if stage == 'ft' and not config.get('build'):
        helper = runpy.run_path(str(CONFIGS/'train_skillVLA/FT/src/data.py'))
        config = helper['encoding_config'](config,helper['plan'](config))
    build_config = config.get('build', {}) if stage == 'ft' else config
    requested = str(build_config.get('fsq_checkpoint', '')).strip()
    if not requested:
        raise ValueError('Select fsq_checkpoint in train_skillVLA/build_data/train_skillVLA_config.yaml first')
    project = Path(config.get('project_root', ROOT))
    checkpoint = Path(requested).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = project / checkpoint
    match = re.fullmatch(r'FSQ_epoch(\d+)\.pt', checkpoint.name)
    if not match:
        raise ValueError('fsq_checkpoint must name a numeric FSQ_epochXXXX.pt checkpoint')
    expected = project / config['outputs_root'] / 'FSQ' / checkpoint.parent.name / checkpoint.name
    if checkpoint.resolve() != expected.resolve():
        raise ValueError(f'FSQ checkpoint must be under configured outputs_root/FSQ: {expected}')
    prior_config = dict(config)
    if stage == 'ft':
        # Validate the original FSQ weights/training provenance independently of
        # the new corpus. Its labels must remain in the PT codebook.
        saved = json.loads((checkpoint.parent.parent / '.contracts' / (checkpoint.parent.name+'.json')).read_text())
        prior_config.update(target_dataset=Path(saved['dataset']).name,
            droid_dataset={**config.get('droid_dataset', {}), 'group': 'all'})
    plan = FSQ_PLAN['build_settings'](dict(prior_config, models=[checkpoint.parent.name],
        checkpoint=int(match[1]), camera='exterior_1', output_name='build_preflight', device='cpu'))
    row = plan['models'][0]
    if stage == 'ft':
        target = project / config['dataset_root'] / config['target_dataset']
        requested_skillset = str(build_config.get('skillset', '')).strip()
        if not requested_skillset:
            raise ValueError('Select build.skillset: a completed SBD skillset for the FT dataset')
        skillset = Path(requested_skillset).expanduser()
        if not skillset.is_absolute():
            skillset = project / skillset
        expected_root = project / config['dataset_root'] / 'FSQ_dataset' / target.name
        if not skillset.resolve().is_relative_to(expected_root.resolve()):
            raise ValueError(f'FT skillset must belong to the selected dataset under {expected_root}')
        if not ((skillset/'.complete').is_file() and (skillset/'skillset_manifest.json').is_file()
                and (skillset/'skills').is_dir()):
            raise FileNotFoundError(f'Completed FT skillset required: {skillset}')
        shared = runpy.run_path(str(CONFIGS.parents[1] / 'libero/configs/train_skills/src/train_skills_config.py'))
        if build_config.get('reference_checkpoint'):
            role = {'vsa':'VSA','predictor':'Predictor'}[str(build_config['reference_component']).lower()]
            selector = build_config['reference_checkpoint']
        else:
            role = 'VSA' if config.get('warm_start', {}).get('vsa_checkpoint') else 'Predictor'
            selector = config.get('warm_start', {}).get(role.lower()+'_checkpoint')
        if isinstance(selector, dict):
            prior = shared['resolve_run_checkpoint'](project / config['outputs_root'], role,
                selector, field='warm_start.'+role.lower()+'_checkpoint')
        elif isinstance(selector, str) and selector.strip():
            prior = Path(selector).expanduser()
            if not prior.is_absolute():
                prior = project / prior
        else:
            prior = None
        if prior is None:
            raise ValueError('Select a PT warm_start checkpoint to verify the FT codebook')
        prior = Path(prior)
        source = json.loads((prior/'config.json').read_text())
        if source.get('skill_code_space_id') != sha(checkpoint):
            raise ValueError('FT FSQ weights differ from the selected VSA PT codebook')
        if source.get('skill_fsq_levels') != row['levels']:
            raise ValueError('FT FSQ levels differ from the selected VSA PT checkpoint')
        ids = shared['resolve_training_episodes'](config, target)
        FSQ_PLAN['TRAIN']['FSQ_ACTION']['validate_pose_source'](target, row['action_space'])
        row.update(dataset_dir=str(target), skillset=str(skillset), episode_ids=ids, fk_review=None,
                   build_stage='ft', prior_policy_checkpoint=str(prior),prior_policy_component=role)
    levels = ''.join(map(str, row['levels']))
    group = config.get('droid_dataset', {}).get('group', 'all')
    suffix = '' if group == 'all' else '_' + group
    offset = np.asarray(config.get('tcp_offset_m', [0.,0.,.150]),dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError('tcp_offset_m must contain three finite metre values')
    tcp_tag = 'tcp150' if np.array_equal(offset,[0.,0.,.150]) else 'tcp_'+'_'.join(f'{v*1000:g}' for v in offset)
    name = config.get('output_name') or f'FSQ{levels}_{row["action_space"]}_{int(match[1])}_{stage}{suffix}_{tcp_tag}'
    if stage == 'ft':
        name = config.get('dataset', {}).get('run') or name
        if row['episode_ids'] is not None and not config.get('dataset', {}).get('run'):
            selection = hashlib.sha256(json.dumps(row['episode_ids']).encode()).hexdigest()[:10]
            name += '_sel' + selection
    name = FSQ_PLAN['folder'](name)
    output = project / config['dataset_root'] / 'skillvla' / config['target_dataset'] / name
    return dict(row, output=str(output), output_name=name, tcp_offset_m=offset.tolist(), target_image_size=224,
        cpus=plan['cpus'], memory=plan['memory'], time=plan['time'],
        partition=plan['partition'], qos=plan['qos'], nodelist=plan['nodelist'], exclude=plan['exclude'])


def camera_matrix(dataset, episode):
    """Compatibility matrix yielding edge-normalized 224-input UV, without mirroring."""
    native, height, width = native_camera_matrix(dataset,episode,'exterior_1','observation.images.image')
    return legacy_focus_matrix(native[0],height=height,width=width,size=224),224,224


def native_camera_matrix(dataset, episode, camera, image_key):
    """Rectified world/base -> stored native-video pixels, for every observation."""
    with np.load(dataset / f'meta/droid/episodes/{episode:06d}.npz', allow_pickle=False) as calibration:
        intrinsics = np.asarray(calibration[camera+'.intrinsics'], dtype=np.float64)
        poses = np.asarray(calibration[camera+'.camera_to_base'], dtype=np.float64)
    if poses.ndim == 2:
        poses = poses[None]
    if not np.isfinite(poses).all() or (camera=='exterior_1' and not np.allclose(poses, poses[0], atol=1e-6)):
        raise ValueError(f'DROID primary exterior camera must be static within episode {episode}')
    info = json.loads((dataset / 'meta/info.json').read_text())
    shape = info['features'][image_key]['shape']
    height, width = (shape[:2] if shape[-1] == 3 else shape[-2:])
    if intrinsics.ndim != 2 or intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError(f'Invalid resized DROID intrinsics: episode={episode}')
    return intrinsics @ np.linalg.inv(poses)[:,:3,:], int(height), int(width)


def projection_diagnostics(xyz, matrix, height, width):
    """Unclipped native pixels and an explicit nearest-border clipping flag."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    projected = np.c_[xyz, np.ones(len(xyz))] @ matrix.T
    front = np.isfinite(projected).all(axis=1) & (projected[:, 2] > 1e-8)
    depth = np.where(front, projected[:, 2], 1.)
    pixels = np.c_[width - 1 - projected[:, 0]/depth, projected[:, 1]/depth]
    pixels[~front] = 0
    clipped = front & ((pixels < 0).any(axis=1) | (pixels > [width-1, height-1]).any(axis=1))
    return pixels.astype(np.float32), clipped


def build(plan, *, device='cuda'):
    import torch
    from lerobot.utils import gpu_memory_guard as guard
    torch.set_num_threads(min(int(plan['cpus']), 8))
    output = Path(plan['output'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name('.' + output.name + '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This SkillVLA build is already running; no duplicate started') from None
        return _build(plan, device, guard)


def _build(plan, device, guard):
    import pandas as pd
    import torch
    source, output = Path(plan['dataset_dir']), Path(plan['output'])
    contract = dict(format='droid_skillvla_v2', fsq_sha256=sha(plan['model_path']),
        fsq_training_contract_sha256=sha(plan['contract_path']),
        skillset_sha256=sha(Path(plan['skillset']) / 'skillset_manifest.json'),
        source_info_sha256=sha(source / 'meta/info.json'),
        source_stats_sha256=sha(source / 'meta/stats.json'),
        action_space=plan['action_space'], levels=plan['levels'], episode_ids=plan['episode_ids'],
        controller_action='joint_velocity7_absolute_gripper1', controller_state='joint_position7_gripper_state1',
        spatial_state='observation.states.ee_state', spatial_rotation='rotvec',
        spatial_frame='tcp', tcp_offset_m=plan['tcp_offset_m'], geometry=GEOMETRY_VERSION,
        target_image_size=plan['target_image_size'], uv_normalization='image_edges_after_letterbox',
        calibration_sha256={str(p.relative_to(source)):sha(p) for p in sorted((source/'meta/droid/episodes').glob('*.npz'))},
        videos_reencoded=False, gripper_switch_threshold=0.5)
    if plan.get('build_stage') == 'ft':
        contract.update(stage='ft', prior_policy_checkpoint=plan['prior_policy_checkpoint'],
                        prior_policy_component=plan['prior_policy_component'])
    def check_owner(folder):
        owner = folder / 'build_contract.json'
        if not owner.is_file() or json.loads(owner.read_text()) != contract:
            raise FileExistsError(f'Output has another or unknown owner; preserve and inspect: {folder}')
    if output.exists():
        check_owner(output)
        verify(output)
        return output
    work = output.with_name('.' + output.name + '.building')
    if work.exists():
        check_owner(work)
    work.mkdir(exist_ok=True)
    atomic_json(work / 'build_contract.json', contract)
    shared_fsq = ROOT / 'lerobot/skillVLA/libero/configs/train_skills/FSQ/src'
    sys.path.insert(0, str(shared_fsq))
    encoder = module(SHARED / 'encode_FSQ_skills.py', 'droid_skillvla_encode')
    attach = module(SHARED / 'add_skill_latents_to_dataset.py', 'droid_skillvla_attach')
    from FSQ import load_fsq_encoder
    from train_FSQ import load_skill_files
    from action_representation import prepare_fsq_actions
    latents_path = work / 'skill_latents.npz'
    if not latents_path.is_file():
        print(f'Loading FSQ {plan["model_path"]}; source skills={plan["skillset"]}', flush=True)
        if FSQ_PLAN['TRAIN']['FSQ_ACTION']['pose_source'](plan['action_space']):
            adapter = runpy.run_path(str(CONFIGS / 'src/fsq_action_data.py'))
            _, states, actions, metadata = adapter['load_pose_skills'](
                Path(plan['skillset']) / 'skills', source, episode_ids=plan['episode_ids'],
                action_space=plan['action_space'], fk_review=plan.get('fk_review'))
            trajectories = [prepare_fsq_actions(a, s, 'delta_pose', [6]) for a, s in zip(actions, states, strict=True)]
        else:
            _, states, trajectories, metadata = load_skill_files(
                Path(plan['skillset']) / 'skills', episode_ids=plan['episode_ids'])
        if not metadata:
            raise ValueError('No selected DROID skills')
        model, cfg = load_fsq_encoder(plan['model_path'], device)
        expected_mode = 'delta_pose' if FSQ_PLAN['TRAIN']['FSQ_ACTION']['pose_source'](plan['action_space']) else 'dataset'
        if (cfg.action_space != expected_mode or list(cfg.fsq_levels) != plan['levels']
                or cfg.action_dim != (7 if expected_mode == 'delta_pose' else 8)):
            raise ValueError('FSQ weights and saved action/level contract disagree')
        with torch.inference_mode():
            latents, tokens = encoder._encode_trajectory_batch(model, trajectories, device=device, batch_size=256)
        guard.mark_ready()
        arrays = dict(latents=latents, tokens=tokens,
            skill_order=np.asarray(encoder._compute_skill_orders(metadata), dtype=np.float32))
        for key in ('episode_id', 'task_id', 'skill_index', 'frame_start', 'frame_end', 'length'):
            arrays[key] = np.asarray([m[key] for m in metadata])
        temporary = latents_path.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, **arrays)
        temporary.replace(latents_path)
        del model
        print(f'Encoded {len(metadata)} skills into {latents_path}', flush=True)
    guard.mark_ready()
    skill_map = attach.load_skill_map(latents_path)
    max_order = max(map(len, skill_map.values()))
    observed_length = max(fe - fs for skills in skill_map.values() for fs, fe, _ in skills)
    max_length, code_count = max(500, observed_length), int(np.prod(plan['levels']))
    pmax = int(np.ceil(max_length * .30))
    dataset = work / 'skillvla'
    dataset.mkdir(exist_ok=True)
    # Copy metadata, never hardlink writable files into the source.
    shutil.copytree(source / 'meta', dataset / 'meta', dirs_exist_ok=True)
    if not (dataset / 'videos').exists():
        (dataset / 'videos').symlink_to(os.path.relpath(source / 'videos', output / 'skillvla'), target_is_directory=True)
    info = json.loads((source / 'meta/info.json').read_text())
    if (info['fps'] != 15 or info['features']['observation.state']['shape'] != [8]
            or info['features']['action']['shape'] != [8]):
        raise ValueError('DROID SkillVLA requires the 15Hz joint-velocity8/joint-position8 view')
    states, actions_for_jitter, numeric, idle_rows, focus, cameras, native_cameras = {}, {}, {}, [], [], [], []
    idle = runpy.run_path(str(CONFIGS / 'src/training_filter.py'))
    count = 0
    source_files = sorted((source / 'data').rglob('*.parquet'))
    print(f'Annotating {len(source_files)} source parquet files; only selected episodes train', flush=True)
    for file_number, file in enumerate(source_files, 1):
        frame = pd.read_parquet(file)
        parts = []
        for ep, rows in frame.groupby('episode_index', sort=False):
            ep = int(ep)
            if not np.array_equal(rows['frame_index'], np.arange(len(rows))):
                raise ValueError(f'Expected one complete, ordered episode per parquet: {file}')
            cols = attach.compute_skill_columns(rows, skill_map.get(ep, []), max_order, max_length, code_count, code_count + 1)
            primary = np.stack(rows['observation.state']).astype(np.float32)
            for key, value in cols.items():
                rows[key] = list(value)
            rows['skill_decoder_state'] = list(primary)
            flange = np.stack(rows['observation.states.ee_state']).astype(np.float32)
            eef = tcp_pose(flange,plan['tcp_offset_m']).astype(np.float32)
            rows['source.observation.states.ee_state'] = list(flange)
            rows['observation.states.ee_state'] = list(eef)
            wrist, wrist_h, wrist_w = native_camera_matrix(source,ep,'wrist','observation.images.wrist_image')
            if len(wrist)==1:
                wrist = np.broadcast_to(wrist,(len(rows),3,4))
            if wrist.shape!=(len(rows),3,4):
                raise ValueError(f'Wrist camera and episode frames differ: episode={ep}')
            rows['skill_wrist_camera_matrix'] = list(wrist.astype(np.float32).reshape(len(rows),12))
            rows['skill_patch_image_hw'] = list(np.tile([wrist_h,wrist_w],(len(rows),1)).astype(np.float32))
            rows['skill_patch_current_xyz'] = list(eef[:,:3])
            parts.append(rows)
            if ep not in skill_map:
                continue
            commands = np.stack(rows['action']).astype(np.float32)
            if eef.shape != (len(rows), 6) or not np.isfinite(eef).all():
                raise ValueError(f'DROID EEF pose6 unavailable: episode={ep}')
            for fs, fe, _ in skill_map[ep]:
                if not 0 <= fs < fe <= len(rows):
                    raise ValueError(f'Skill outside source episode: episode={ep}, {fs}:{fe}')
            states[ep] = eef
            actions_for_jitter[ep] = commands.copy()
            actions_for_jitter[ep][:, -1] = 2 * commands[:, -1] - 1  # comparison only; controllers stay [0,1]
            for key in ('action', 'observation.state', 'observation.states.ee_state'):
                numeric.setdefault(key, []).append(np.stack(rows[key]))
            keep = idle['raw_episode_mask'](source, ep)
            if keep.shape != (len(rows),):
                raise ValueError(f'Idle frame mapping differs from episode {ep}')
            idle_rows.append((ep, keep))
            matrix, height, width = camera_matrix(source, ep)
            cameras.append((ep, matrix))
            native, native_h, native_w = native_camera_matrix(source,ep,'exterior_1','observation.images.image')
            native_cameras.append((ep,native[0],native_h,native_w))
            for rank, (fs, fe, _) in enumerate(skill_map[ep]):
                start_uv, start_valid, _ = project_native_points(eef[fs:fs+1,:3],native[0],
                    height=native_h,width=native_w,size=height)
                endpoint = min(fe, len(rows) - 1)
                end_uv, end_valid, raw_pixels = project_native_points(eef[endpoint:endpoint+1,:3],native[0],
                    height=native_h,width=native_w,size=height)
                depth = np.r_[eef[endpoint,:3],1.] @ native[0][2]
                clipped = (~end_valid) & (depth>1e-5)
                focus.append((ep, rank, fs, fe, start_uv[0], start_valid[0], end_uv[0], end_valid[0], raw_pixels[0], clipped[0]))
        target = dataset / file.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.tmp.parquet')
        pd.concat(parts).to_parquet(temporary, index=False)
        temporary.replace(target)
        count += len(frame)
        if file_number % 100 == 0:
            print(f'DROID SkillVLA annotation: {file_number}/{len(source_files)} files, {len(states)} selected episodes', flush=True)
    if set(states) != set(skill_map) or count != info['total_frames']:
        raise ValueError('Selected skill episodes or source frames are missing')
    print(f'Preparing EEF skill-start windows and gripper-safe jitter: pmax={pmax}', flush=True)
    attach.build_skill_initial_state_npz(skill_map, states, actions_for_jitter, pmax, 6,
        work / 'skill_initial_state.npz', 'half_normal', 30., True, 'none')
    np.savez_compressed(work / 'nonidle_frames.npz',
        episode_id=np.concatenate([np.full(len(m), ep, dtype=np.int32) for ep, m in idle_rows]),
        frame_index=np.concatenate([np.arange(len(m), dtype=np.int32) for _, m in idle_rows]),
        keep=np.concatenate([m for _, m in idle_rows]))
    uv = np.stack([r[6] for r in focus])
    pixels = (uv + 1) / 2 * [width, height] - .5
    np.savez_compressed(work / 'skill_focus_uv.npz',
        episode_id=np.array([r[0] for r in focus], dtype=np.int32),
        skill_index=np.array([r[1] for r in focus], dtype=np.int32),
        frame_start=np.array([r[2] for r in focus], dtype=np.int32),
        frame_end=np.array([r[3] for r in focus], dtype=np.int32),
        focus_uv=uv, focus_uv_pixels=pixels, focus_uv_raw_pixels=np.stack([r[8] for r in focus]),
        focus_valid=np.array([r[7] for r in focus]), focus_clipped=np.array([r[9] for r in focus]),
        start_focus_uv=np.stack([r[4] for r in focus]),
        start_focus_valid=np.array([r[5] for r in focus]),
        camera=np.str_('exterior_1'), image_height=height, image_width=width,
        camera_episode_id=np.array([r[0] for r in cameras], dtype=np.int32),
        camera_grounded_transform=np.stack([r[1] for r in cameras]),
        projection_format=np.str_(GEOMETRY_VERSION),
        camera_native_transform=np.stack([r[1] for r in native_cameras]),
        camera_native_hw=np.array([[r[2],r[3]] for r in native_cameras]),
        tcp_offset_m=np.asarray(plan['tcp_offset_m']))
    stats = json.loads((source / 'meta/stats.json').read_text())
    for key, arrays in numeric.items():
        stats[key] = attach.exact_vector_stats(np.concatenate(arrays))
    stats['skill_decoder_state'] = stats['observation.state']
    stats['source.observation.states.ee_state'] = json.loads((source/'meta/stats.json').read_text())['observation.states.ee_state']
    atomic_json(dataset / 'meta/stats.json', stats)
    # Decode only the training exterior + wrist, retaining the third source camera on disk.
    info['features'].pop('observation.images.image2', None)
    for key, values in cols.items():
        dim = np.asarray(values).shape[1:] or (1,)
        info['features'][key] = dict(dtype=str(np.asarray(values).dtype), shape=list(dim), names=None)
    info['features']['skill_decoder_state'] = dict(dtype='float32', shape=[8], names=None)
    for key,shape in [('source.observation.states.ee_state',[6]), ('skill_wrist_camera_matrix',[12]),
                      ('skill_patch_image_hw',[2]),('skill_patch_current_xyz',[3])]:
        info['features'][key] = dict(dtype='float32',shape=shape,names=None)
    info.update(repo_id=f'droid/{output.name}', environment_type='droid',
        skill_fsq_levels=plan['levels'], skill_num_embeddings=code_count, skill_code_space_id=contract['fsq_sha256'],
        skill_eos_token_id=code_count, skill_pad_token_id=code_count+1, skill_vocab_size=code_count+2,
        skill_output_vocab_size=code_count+1, skill_max_order=max_order, skill_observed_max_order=max_order,
        skill_max_length=max_length, skill_observed_max_length=observed_length, skill_sequence_size=max_order+1,
        skill_pmax=pmax, skill_jitter_max_percent=30., skill_jitter_gripper_validity=True,
        skill_jitter_distribution='half_normal', skill_initial_state_path='skill_initial_state.npz',
        skill_initial_state_window=2*pmax+1, skill_focus_uv_path='skill_focus_uv.npz',
        skill_focus_uv_camera='exterior_1', skill_focus_uv_normalization='minus_one_to_one',
        skill_focus_uv_pixel_convention='image_edges_after_letterbox',
        skill_spatial_state_key='observation.states.ee_state', skill_gripper_action_index=7,
        skill_gripper_action_range=[0., 1.], wrist_camera_mirror_x=False, proprio_grounding='none',
        skill_patch_geometry=GEOMETRY_VERSION, skill_spatial_frame='tcp',
        skill_tcp_offset_m=plan['tcp_offset_m'], skill_target_image_size=224,
        droid_nonidle_path='nonidle_frames.npz', droid_nonidle_sha256=sha(work/'nonidle_frames.npz'),
        training_excluded_episode_ids=sorted(set(range(info['total_episodes'])) - set(states)),
        training_total_episodes=len(states), training_total_frames=sum(len(v) for v in states.values()))
    atomic_json(dataset / 'meta/info.json', info)
    shutil.copy2(plan['model_path'], work / 'FSQ.pt')
    # Auxiliary resolver uses the same token artifact under this historical name.
    shutil.copy2(latents_path, work / 'skill_code_freq_source.npz')
    marker = dict(verified=True, episode_count=len(states), skill_count=len(focus), total_frames=count,
        fsq_sha256=contract['fsq_sha256'], contract_sha256=sha(work / 'build_contract.json'),
        artifacts={str(p.relative_to(work)): sha(p) for p in
            (work/'skill_latents.npz', work/'skill_initial_state.npz', work/'skill_focus_uv.npz',
             work/'nonidle_frames.npz', work/'FSQ.pt', dataset/'meta/info.json', dataset/'meta/stats.json',
             *sorted((dataset/'data').rglob('*.parquet')))})
    atomic_json(work / 'build_verified.json', marker)
    work.replace(output)
    verify(output)
    print(f'DROID SkillVLA build verified: {output} ({len(states)} episodes, {len(focus)} skills)', flush=True)
    return output


def verify(output):
    output = Path(output)
    saved = json.loads((output / 'build_verified.json').read_text())
    if not saved.get('verified') or saved['contract_sha256'] != sha(output / 'build_contract.json'):
        raise ValueError('Invalid DROID SkillVLA completion contract')
    for name, digest in saved['artifacts'].items():
        if sha(output / name) != digest:
            raise ValueError(f'DROID SkillVLA artifact changed: {output / name}')
    if not (output/'skillvla/videos').is_dir():
        raise FileNotFoundError('Source video link is unavailable')
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    config = FSQ_PLAN['load_config'](args.config)
    automatic_ft = config.get('mode') == 'ft' and not config.get('build')
    if automatic_ft:
        helper = runpy.run_path(str(CONFIGS/'train_skillVLA/FT/src/data.py'))
        preparation = helper['plan'](config)
        if not args.run:
            print(json.dumps(preparation,indent=2))
            return
    if args.run:
        from types import SimpleNamespace
        from lerobot.utils import gpu_memory_guard as guard
        if args.device == 'cuda':
            exit_code = guard.supervise_if_needed(SimpleNamespace(policy=SimpleNamespace(device='cuda')))
            if exit_code is not None:
                raise SystemExit(exit_code)
            guard.apply_budget()
        if automatic_ft:
            config = helper['prepare'](config,preparation)
        plan = settings(config)
        build(plan, device=args.device)
    else:
        plan = settings(config)
        print(json.dumps(plan, indent=2))


if __name__ == '__main__':
    main()
