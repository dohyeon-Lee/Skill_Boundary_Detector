"""Import recorded LeRobot-v3 realworld demos without changing action semantics.

Recorded actions are absolute joint targets, not DROID velocity commands.
Keep original numeric fields and camera-to-base transforms; letterbox images
and adjust K with the same pixel transform. Never fabricate a second exterior
camera or EEF action targets. Optional DROID controller commands are explicitly
derived from recorded joint targets and same-frame measured joint positions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import runpy
import shutil

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from camera_geometry import pose6_to_rotvec, resize_geometry, resize_rgb
from hf_source import HubSource, safe_child
from prepare_dataset import HERE, ROOT, CAMERAS, write_json, sha256, vector_stats, link

FORMAT = 'skillvla_realworld/v1'
CONFIGS = ROOT / 'lerobot/skillVLA/droid/configs'
# DROID RobotIKSolver.joint_delta_to_velocity; this is not a rad/s conversion.
DROID_MAX_JOINT_DELTA = 0.2


def action_contract(cfg):
    return {'recorded': 'joint_position7_absolute_gripper1', 'selected': cfg['action_mode'],
            'joint_velocity_source': 'derived_from_target_and_same_frame_measured_position',
            'formula': '(recorded_target_joint_position - measured_joint_position) / 0.2',
            'units': 'DROID_normalized_joint_command_not_rad_per_second',
            'max_joint_delta_radians': DROID_MAX_JOINT_DELTA,
            'clipping_applied': False,
            'requires_matching_deployment_controller': True}


def load_settings(path, dataset=None, group=None):
    global_loader = runpy.run_path(str(CONFIGS / 'src/global_config_loader.py'))
    cfg = global_loader['load_global_config'](CONFIGS / 'global_config.yaml', resolve_dataset=False)
    cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    if dataset:
        cfg['droid_dataset'] = {**cfg['droid_dataset'], 'name': dataset, 'group': group or 'all'}
    elif group:
        cfg['droid_dataset'] = {**cfg['droid_dataset'], 'group': group}
    cfg = runpy.run_path(str(CONFIGS / 'src/dataset_registry.py'))['configure'](cfg)
    cfg.setdefault('success_only', True)
    if type(cfg['success_only']) is not bool:
        raise ValueError('success_only must be a YAML boolean')
    if cfg.get('filtered_from'):
        raise ValueError('This dataset is a filtered conversion. Create/verify it with '
                         '../filtering/filter_dataset.sh; do not download or reconvert it from raw data.')
    if cfg.get('source_format') != 'realworld_lerobot':
        raise ValueError('This importer requires source_format: realworld_lerobot')
    if cfg.get('recorded_action_space') != 'joint_position':
        raise ValueError('Declare the actual recorded action space; this importer expects joint_position')
    cfg['action_mode'] = cfg.get('realworld_action_mode', 'joint_position')
    if cfg['action_mode'] not in {'joint_position', 'joint_velocity'}:
        raise ValueError('realworld_action_mode must be joint_position|joint_velocity')
    cfg['output_name'] = cfg.get('output_name') or cfg['source_dataset']
    for key in ['raw_root', 'calibration_root', 'dataset_root']:
        value = Path(cfg[key]).expanduser()
        cfg[key] = str((value if value.is_absolute() else Path(cfg['project_root']) / value).resolve())
    cfg['output_path'] = str(safe_child(cfg['dataset_root'], cfg['output_name']))
    raw, out = Path(cfg['raw_root']), Path(cfg['output_path'])
    if out.is_relative_to(raw) or raw.is_relative_to(out):
        raise ValueError('Converted output and original HF source must be separate trees')
    mapping = cfg.get('camera_mapping')
    if not isinstance(mapping, dict) or set(mapping) - CAMERAS.keys() or not mapping:
        raise ValueError('camera_mapping must map canonical DROID cameras to recorded camera names')
    cfg['cameras'] = [camera for camera in cfg['cameras'] if camera in mapping]
    if not cfg['cameras']:
        raise ValueError('No requested recorded cameras are available')
    cfg['missing_camera_names'] = sorted(set(CAMERAS) - set(mapping))
    if cfg['fps'] != 15:
        raise ValueError('No implicit realworld temporal resampling; expected 15 Hz')
    if cfg.get('image_transform') != 'letterbox':
        raise ValueError('Realworld import preserves aspect ratio with letterbox')
    if len(cfg['image_size']) != 2 or any(type(n) is not int or n < 2 or n % 2 for n in cfg['image_size']):
        raise ValueError('image_size must contain two positive even dimensions')
    for key in ['workers', 'encoder_threads']:
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['max_episodes'] != 'all' and (type(cfg['max_episodes']) is not int or cfg['max_episodes'] < 1):
        raise ValueError('max_episodes must be all or a positive integer')
    return cfg


def numeric(series, shape, dtype=np.float64):
    value = np.asarray([np.asarray(item).tolist() for item in series], dtype=dtype)
    expected = (len(series), *shape)
    if shape == [1]:
        value = value.reshape(len(series), 1)
    if value.shape != expected or not np.isfinite(value).all():
        raise ValueError(f'Invalid numeric column {series.name}: expected {expected}, got {value.shape}')
    return value


def source_frame(root, info, episode):
    path = safe_child(root, info['data_path'].format(chunk_index=int(episode['data/chunk_index']),
                                                   file_index=int(episode['data/file_index'])))
    # HF Array2D/Array3D extensions can produce broken Pandas extension dtypes
    # under concurrent reads (notably Pandas 3). Build ordinary scalar/list
    # columns directly from Arrow, preserving every matrix element and shape.
    frame = pd.DataFrame(pq.read_table(path).to_pydict())
    frame = frame[frame.episode_index == int(episode['episode_index'])].copy()
    length = int(episode['length'])
    if len(frame) != length or not np.array_equal(frame.frame_index, np.arange(length)):
        raise ValueError('Source episode frame indices are missing or reordered')
    if not np.array_equal(frame['index'], np.arange(int(episode['dataset_from_index']), int(episode['dataset_to_index']))):
        raise ValueError('Source global episode indices disagree with metadata')
    if not np.allclose(frame.timestamp, np.arange(length) / info['fps'], atol=1e-4):
        raise ValueError('Source episode timestamps are not dense at the declared frame rate')
    return path, frame


def discover(cfg):
    root = Path(cfg['raw_root'])
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0' or info['fps'] != cfg['fps']:
        raise ValueError('Expected LeRobot v3 at 15 Hz; no implicit dataset migration or resampling')
    if info['features']['action']['shape'] != [8]:
        raise ValueError('Recorded joint-position action must have seven targets plus gripper')
    episode_files = sorted((root / 'meta/episodes').rglob('*.parquet'))
    episodes = pd.concat([pd.read_parquet(path) for path in episode_files], ignore_index=True).sort_values('episode_index')
    if len(episodes) != info['total_episodes'] or episodes.episode_index.duplicated().any():
        raise ValueError('Source episode metadata count differs or contains duplicate IDs')
    task_table = pd.read_parquet(root / 'meta/tasks.parquet')
    tasks = {int(row.task_index): str(name) for name, row in task_table.iterrows()}
    requested = set(map(str, cfg['episode_ids']))
    unknown = requested - set(episodes.episode_index.astype(str))
    if unknown:
        raise ValueError(f'Unknown realworld episode IDs: {sorted(unknown)}')
    signatures = {}
    selected, excluded = [], []
    for episode in episodes.to_dict('records'):
        original = int(episode['episode_index'])
        if requested and str(original) not in requested:
            continue
        data_path, frame = source_frame(root, info, episode)
        if cfg['success_only']:
            if 'success' not in frame:
                raise ValueError('success_only requires recorded success flags')
            if not frame.success.astype(bool).any():
                excluded.append({'episode_id': original, 'reason': 'not_success'}); continue
        cameras = {}
        calibration = Path(cfg['calibration_root']) / f'episode_{original:06d}.json'
        calibration_info = json.loads(calibration.read_text())
        if calibration_info['episode_index'] != original or 'T_base_camera' not in calibration_info['extrinsics']:
            raise ValueError('Camera convention or episode calibration identity differs')
        paths = [data_path, calibration]
        for canonical in cfg['cameras']:
            recorded = cfg['camera_mapping'][canonical]
            key = 'observation.images.' + recorded
            if key not in info['features']:
                raise ValueError(f'Missing recorded camera {recorded}; no substitute image is generated')
            video = safe_child(root, info['video_path'].format(video_key=key,
                chunk_index=int(episode[f'videos/{key}/chunk_index']), file_index=int(episode[f'videos/{key}/file_index'])))
            start = float(episode[f'videos/{key}/from_timestamp'])
            stop = float(episode[f'videos/{key}/to_timestamp'])
            if not np.isclose(stop - start, len(frame) / cfg['fps'], atol=1e-4):
                raise ValueError('Source video interval differs from the episode length')
            cameras[canonical] = {'recorded_name': recorded, 'path': str(video), 'start_frame': int(round(start * cfg['fps']))}
            paths.append(video)
        for path in paths:
            signatures[str(path)] = {'path': str(path), 'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
        task_ids = frame.task_index.unique()
        if len(task_ids) != 1:
            raise ValueError('An episode must have exactly one language task')
        selected.append({'episode_id': f'{cfg["source_dataset"]}:{original:06d}', 'original_episode_index': original,
            'episode': {key: int(episode[key]) for key in ['episode_index', 'length', 'dataset_from_index', 'dataset_to_index', 'data/chunk_index', 'data/file_index']},
            'task': tasks[int(task_ids[0])], 'cameras': cameras, 'calibration': str(calibration)})
        if cfg['max_episodes'] != 'all' and len(selected) >= cfg['max_episodes']:
            break
    if not selected:
        raise ValueError('No eligible realworld episodes')
    hashes = {name: sha256(root / name) for name in ['meta/info.json', 'meta/stats.json', 'meta/tasks.parquet']}
    if (root / 'hf_download_manifest.json').exists():
        hashes['hf_download_manifest.json'] = sha256(root / 'hf_download_manifest.json')
    return info, selected, excluded, {'metadata': hashes, 'files': list(signatures.values())}


def transcode_interval(source, target, start, length, cfg):
    """Decode only the packed-v3 episode interval; preserve all 15-Hz frames."""
    height, width = cfg['image_size']
    sums = np.zeros(3); squares = np.zeros(3); low = np.ones(3); high = np.zeros(3)
    written = 0
    with av.open(source) as reader, av.open(str(target), 'w') as writer:
        video = reader.streams.video[0]
        source_size = (video.width, video.height)
        video.codec_context.thread_count = cfg['encoder_threads']
        if not video.average_rate or not np.isclose(float(video.average_rate), cfg['fps']):
            raise ValueError('Source video FPS differs; refusing implicit frame skipping')
        rh, rw, top, left, transform = resize_geometry(video.width, video.height, cfg['image_size'])
        stream = writer.add_stream('libx264', rate=cfg['fps'])
        stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
        stream.codec_context.thread_count = cfg['encoder_threads']
        stream.options = {'crf': str(cfg['video_crf']), 'preset': 'veryfast'}
        if start:
            reader.seek(int((start / cfg['fps']) / video.time_base), stream=video, backward=True)
        for frame in reader.decode(video):
            position = float(frame.pts * frame.time_base) * cfg['fps']
            index = int(round(position))
            if abs(position - index) > .01:
                raise ValueError('Video PTS are not aligned to the declared 15-Hz frame grid')
            if index < start:
                continue
            if written == length:
                break
            if index != start + written:
                raise ValueError('Episode video frames are missing or duplicated')
            rgb = resize_rgb(frame.to_ndarray(format='rgb24'), cfg['image_size'])
            pixels = rgb.reshape(-1, 3).astype(np.float64) / 255
            sums += pixels.sum(0); squares += np.square(pixels).sum(0)
            low = np.minimum(low, pixels.min(0)); high = np.maximum(high, pixels.max(0))
            encoded = av.VideoFrame.from_ndarray(rgb, format='rgb24'); encoded.pts = written
            for packet in stream.encode(encoded): writer.mux(packet)
            written += 1
        for packet in stream.encode(): writer.mux(packet)
    if written != length:
        raise ValueError(f'Video ended before the selected episode interval: {source}')
    mean = sums / (length * width * height)
    stats = {key: value.reshape(3, 1, 1).tolist() for key, value in
             [('min', low), ('max', high), ('mean', mean), ('std', np.sqrt(np.maximum(squares / (length * width * height) - mean**2, 0)))]}
    stats['count'] = [length]
    return stats, transform, source_size


def episode_arrays(frame, info, cfg):
    arrays = {key: numeric(frame[key], feature['shape'], np.dtype(feature['dtype']))
              for key, feature in info['features'].items() if feature['dtype'] != 'video'}
    arrays['source.observation.state'] = arrays['observation.state'].copy()
    arrays['source.action.recorded'] = arrays['action'].copy()
    for key in ['index', 'episode_index', 'frame_index', 'timestamp']:
        arrays['source.' + key] = arrays[key].copy()
    joints = arrays['observation.joint_positions'][:, :7]
    grip = arrays['observation.gripper_position']
    ee_euler = arrays['observation.cartesian_position'][:, :6]
    arrays['observation.state'] = np.c_[joints, grip].astype(np.float32)
    arrays['observation.states.joint_state'] = joints
    arrays['observation.states.gripper_state'] = grip
    arrays['observation.states.ee_state_euler'] = ee_euler
    arrays['observation.states.ee_state'] = pose6_to_rotvec(ee_euler)
    arrays['source.action.joint_position'] = arrays['action'][:, :7].copy()
    arrays['source.action.gripper_position'] = arrays['action'][:, 7:].copy()
    # Match DROID's position -> normalized velocity action conversion, rather
    # than differentiating adjacent targets or substituting measured velocity.
    arrays['derived.action.joint_velocity'] = (
        (arrays['source.action.joint_position'] - joints) / DROID_MAX_JOINT_DELTA
    ).astype(np.float32)
    if cfg['action_mode'] == 'joint_velocity':
        arrays['action'] = np.c_[arrays['derived.action.joint_velocity'],
                                arrays['source.action.gripper_position']].astype(np.float32)
    if not ((arrays['source.action.gripper_position'] >= 0) & (arrays['source.action.gripper_position'] <= 1)).all():
        raise ValueError('Recorded gripper command must be absolute [0,1]')
    return arrays


def convert_episode(row, rank, cfg, info, cache):
    directory = cache / f'{rank:06d}'; marker = directory / 'done.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['episode_id'] != row['episode_id'] or any(not (directory / name).is_file() or (directory / name).stat().st_size != size for name, size in saved['files'].items()):
            raise ValueError('Completed realworld episode cache is damaged; preserve and inspect')
        return saved
    if directory.exists(): shutil.rmtree(directory)  # only an owned, unfinished episode cache
    directory.mkdir(parents=True)
    _, frame = source_frame(Path(cfg['raw_root']), info, row['episode'])
    arrays = episode_arrays(frame, info, cfg); length = len(frame)
    payload = {'source_frame_index': frame.frame_index.to_numpy(dtype=np.int64)}
    stats = {}
    for camera, spec in row['cameras'].items():
        recorded = spec['recorded_name']
        feature = f'observation.images.{CAMERAS[camera][1]}'
        stats[feature], transform, size = transcode_interval(spec['path'], directory / (camera + '.mp4'), spec['start_frame'], length, cfg)
        k = arrays[f'observation.camera_intrinsics.{recorded}']
        extrinsic = arrays[f'observation.camera_extrinsics.{recorded}']
        sizes = arrays[f'observation.camera_image_size.{recorded}']
        if not np.allclose(k, k[0], atol=1e-8) or not (k[0, 0, 0] > 0 and k[0, 1, 1] > 0):
            raise ValueError('Per-episode intrinsics must be fixed with positive focal lengths')
        if not np.all(sizes == np.asarray(size)):
            raise ValueError('Recorded image calibration dimensions differ from video dimensions')
        if not np.allclose(extrinsic[:, 3], [0, 0, 0, 1], atol=1e-6):
            raise ValueError('Invalid camera-to-base homogeneous transform')
        rotation = extrinsic[:, :3, :3]
        if not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-4) or not np.allclose(np.linalg.det(rotation), 1, atol=1e-4):
            raise ValueError('Camera-to-base rotations are not proper orthonormal matrices')
        payload.update({f'{camera}.intrinsics_original': k[0], f'{camera}.intrinsics': transform @ k[0],
                        f'{camera}.pixel_transform': transform, f'{camera}.camera_to_base': extrinsic,
                        f'{camera}.camera_stamp_ns': arrays[f'observation.camera_stamp_ns.{recorded}'].ravel(),
                        f'{camera}.source_video_frame_index': np.arange(spec['start_frame'], spec['start_frame'] + length)})
        if f'observation.camera_extrinsics_ee.{recorded}' in arrays:
            payload[f'{camera}.camera_to_ee'] = arrays[f'observation.camera_extrinsics_ee.{recorded}']
    np.savez_compressed(directory / 'cameras.npz', **payload)
    arrays['timestamp'] = (np.arange(length) / cfg['fps']).astype(np.float32)[:, None]
    arrays['frame_index'] = np.arange(length, dtype=np.int64)[:, None]
    arrays['episode_index'] = np.full((length, 1), rank, dtype=np.int64)
    pq.write_table(pa.Table.from_pydict({key: value.ravel().tolist() if value.shape[1:] == (1,) else value.tolist() for key, value in arrays.items()}), directory / 'frames.parquet')
    stats.update({key: vector_stats(value) for key, value in arrays.items()})
    write_json(directory / 'episode.json', {**row, 'source_calibration': json.loads(Path(row['calibration']).read_text()),
        'original_control_steps': length, 'removed_inactive_steps': 0, 'image_transform': cfg['image_transform'],
        'action_contract': action_contract(cfg), 'camera_geometry': 'T_base_camera; column vectors; metres',
        'image_projection_alignment_verified': False})
    done = {'episode_id': row['episode_id'], 'length': length, 'stats': stats,
            'files': {p.name: p.stat().st_size for p in directory.iterdir() if p.is_file()}}
    write_json(marker, done)
    return done


def output_features(info, cfg):
    features = {key: deepcopy(value) for key, value in info['features'].items() if value['dtype'] != 'video'}
    features['source.observation.state'] = deepcopy(features['observation.state'])
    features['source.action.recorded'] = deepcopy(features['action'])
    for key in ['index', 'episode_index', 'frame_index', 'timestamp']: features['source.' + key] = deepcopy(features[key])
    dims = {'observation.state': 8, 'observation.states.joint_state': 7, 'observation.states.gripper_state': 1,
            'observation.states.ee_state_euler': 6, 'observation.states.ee_state': 6,
            'source.action.joint_position': 7, 'source.action.gripper_position': 1,
            'derived.action.joint_velocity': 7}
    features.update({key: {'dtype': 'float32', 'shape': [dim], 'names': None} for key, dim in dims.items()})
    features['action']['names'] = [f'{cfg["action_mode"]}_{i}' for i in range(7)] + ['gripper_position']
    features['action']['dtype'] = 'float32'
    for camera in cfg['cameras']:
        key = 'observation.images.' + CAMERAS[camera][1]
        height, width = cfg['image_size']
        features[key] = {'dtype': 'video', 'shape': [height, width, 3], 'names': ['height', 'width', 'channels'],
            'info': {'video.height': height, 'video.width': width, 'video.codec': 'h264', 'video.pix_fmt': 'yuv420p',
                     'video.is_depth_map': False, 'video.fps': cfg['fps'], 'video.channels': 3, 'has_audio': False}}
    return features


def verify(path, decode=False):
    path = Path(path); info = json.loads((path / 'meta/info.json').read_text())
    episodes = pd.read_parquet(path / 'meta/episodes/chunk-000/file-000.parquet')
    if len(episodes) != info['total_episodes'] or int(episodes.length.sum()) != info['total_frames']:
        raise ValueError('Converted episode/frame counts disagree')
    for rank, row in episodes.iterrows():
        _, frame = source_frame(path, info, row)
        if int(row.episode_index) != rank:
            raise ValueError('Converted episodes are not contiguous')
        for key, feature in info['features'].items():
            if feature['dtype'] != 'video': numeric(frame[key], feature['shape'])
        recorded = numeric(frame['source.action.recorded'], [8])
        joints = numeric(frame['observation.states.joint_state'], [7])
        velocity = (recorded[:, :7] - joints) / DROID_MAX_JOINT_DELTA
        if not np.allclose(numeric(frame['derived.action.joint_velocity'], [7]), velocity, atol=1e-6):
            raise ValueError('Derived DROID commands differ from target-minus-observation contract')
        expected = recorded if info['droid']['action_mode'] == 'joint_position' else np.c_[velocity, recorded[:, 7:]]
        if not np.allclose(numeric(frame['action'], [8]), expected, atol=1e-6):
            raise ValueError('Primary action differs from the selected conversion contract')
        with np.load(path / f'meta/droid/episodes/{rank:06d}.npz', allow_pickle=False) as geometry:
            if not np.array_equal(geometry['source_frame_index'], frame['source.frame_index']):
                raise ValueError('Calibration frame indices differ from source frames')
            for camera in info['droid']['cameras']:
                if geometry[f'{camera}.camera_to_base'].shape != (len(frame), 4, 4):
                    raise ValueError('Missing per-frame camera extrinsics')
        for camera in info['droid']['cameras']:
            key = 'observation.images.' + CAMERAS[camera][1]
            video_path = path / info['video_path'].format(video_key=key, chunk_index=int(row['data/chunk_index']), file_index=int(row['data/file_index']))
            with av.open(str(video_path)) as video:
                stream = video.streams.video[0]
                if stream.frames != len(frame) or not np.isclose(float(stream.average_rate), info['fps']):
                    raise ValueError('Converted video frame count/FPS differs')
                if [stream.height, stream.width, 3] != info['features'][key]['shape']:
                    raise ValueError('Converted video size differs')
                if decode and sum(1 for _ in video.decode(stream)) != len(frame):
                    raise ValueError('Converted video decode failed')
    return info


def convert(cfg, info, selected, excluded, inputs):
    from lerobot.datasets.compute_stats import aggregate_feature_stats
    from lerobot.datasets.feature_utils import create_empty_dataset_info
    out = Path(cfg['output_path']); out.parent.mkdir(parents=True, exist_ok=True)
    request = {'format': FORMAT, 'inputs': inputs, 'episodes': selected,
               'settings': {key: cfg[key] for key in ['action_mode', 'recorded_action_space', 'camera_mapping', 'cameras', 'image_size', 'image_transform', 'fps', 'video_crf', 'success_only']},
               'converter_sha256': sha256(Path(__file__)), 'geometry_sha256': sha256(HERE / 'camera_geometry.py')}
    fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    with out.with_name('.' + out.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists():
            marker = out / 'conversion_manifest.json'
            if not marker.exists() or json.loads(marker.read_text())['request_sha256'] != fingerprint:
                raise FileExistsError('Output belongs to another conversion; preserve it and select a new output_name')
            verify(out); return out
        work = out.with_name('.' + out.name + '.building'); request_path = work / 'conversion_request.json'
        if work.exists() and (not request_path.exists() or json.loads(request_path.read_text())['request_sha256'] != fingerprint):
            raise FileExistsError('Partial output belongs to another request; preserve and inspect')
        work.mkdir(exist_ok=True); write_json(request_path, {'request_sha256': fingerprint})
        cache = work / '.episodes'
        with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
            completed = list(pool.map(lambda item: convert_episode(item[1], item[0], cfg, info, cache), enumerate(selected)))
        result = create_empty_dataset_info(codebase_version='v3.0', fps=cfg['fps'], robot_type='franka', features=output_features(info, cfg), use_videos=True)
        tasks = list(dict.fromkeys(row['task'] for row in selected)); cursor = 0; rows = []; statistics = []
        for rank, (source, marker) in enumerate(zip(selected, completed, strict=True)):
            directory = cache / f'{rank:06d}'; frame = pd.read_parquet(directory / 'frames.parquet'); length = len(frame)
            frame['index'] = np.arange(cursor, cursor + length); frame['episode_index'] = rank; frame['task_index'] = tasks.index(source['task'])
            chunk, file = divmod(rank, 1000)
            target = work / result['data_path'].format(chunk_index=chunk, file_index=file); target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), target)
            stats = marker['stats']; stats.update({key: vector_stats(frame[key].to_numpy()) for key in ['index', 'episode_index', 'task_index']})
            row = {'episode_index': rank, 'length': length, 'tasks': [source['task']], 'dataset_from_index': cursor,
                   'dataset_to_index': cursor + length, 'data/chunk_index': chunk, 'data/file_index': file,
                   'meta/episodes/chunk_index': 0, 'meta/episodes/file_index': 0}
            for camera in cfg['cameras']:
                key = 'observation.images.' + CAMERAS[camera][1]
                target = work / result['video_path'].format(video_key=key, chunk_index=chunk, file_index=file)
                link(directory / (camera + '.mp4'), target)
                row.update({f'videos/{key}/chunk_index': chunk, f'videos/{key}/file_index': file,
                            f'videos/{key}/from_timestamp': 0., f'videos/{key}/to_timestamp': length / cfg['fps']})
            link(directory / 'cameras.npz', work / f'meta/droid/episodes/{rank:06d}.npz')
            link(directory / 'episode.json', work / f'meta/droid/episodes/{rank:06d}.json')
            for key, values in stats.items():
                for name, value in values.items(): row[f'stats/{key}/{name}'] = value
            statistics.append({key: {name: np.asarray(value) for name, value in values.items()} for key, values in stats.items()})
            rows.append(row); cursor += length
        target = work / 'meta/episodes/chunk-000/file-000.parquet'; target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(target, index=False)
        pd.DataFrame({'task_index': range(len(tasks))}, index=pd.Index(tasks, name='task')).to_parquet(work / 'meta/tasks.parquet')
        # The shared aggregate_stats validator guesses RGB from the substring
        # "image"; recorded camera_image_size is a numeric width/height pair.
        # Aggregate by the actual feature contract instead of renaming/dropping
        # preserved source columns or changing the shared validator.
        merged = {key: aggregate_feature_stats([episode[key] for episode in statistics])
                  for key in statistics[0]}
        write_json(work / 'meta/stats.json', {key: {name: value.tolist() for name, value in values.items()} for key, values in merged.items()})
        result.update(total_episodes=len(rows), total_frames=cursor, total_tasks=len(tasks), splits={'train': f'0:{len(rows)}'},
            droid={'cameras': cfg['cameras'], 'action_mode': cfg['action_mode'], 'commanded_joint_velocity_available': False,
                   'derived_joint_velocity_available': True, 'commanded_cartesian_position_available': False,
                   'action_contract': action_contract(cfg),
                   'gripper': 'absolute_position_0_open_1_closed', 'eef_pose': 'XYZ_metres_rotation_vector_radians',
                   'raw_eef_pose': 'XYZ_metres_Euler_xyz_radians', 'geometry_path': 'meta/droid/episodes/{episode_index:06d}.npz',
                   'provenance_path': 'meta/droid/episodes/{episode_index:06d}.json', 'image_transform': 'letterbox',
                   'source_frame_mapping': 'source.frame_index', 'recorded_camera_mapping': cfg['camera_mapping'],
                   'image_resize_interpolation': 'Pillow.BICUBIC',
                   'image_storage_size': cfg['image_size'], 'video_crf': cfg['video_crf'],
                   'image_projection_alignment_verified': False})
        write_json(work / 'meta/info.json', result)
        verify(work)
        for source in inputs['files']:
            stat = Path(source['path']).stat()
            if (stat.st_size, stat.st_mtime_ns) != (source['size'], source['mtime_ns']): raise ValueError('Source changed during conversion')
        write_json(work / 'conversion_manifest.json', {'format': FORMAT, 'request_sha256': fingerprint, 'source_inputs': inputs,
            'source_episode_ids': [row['episode_id'] for row in selected], 'episodes': len(rows), 'frames': cursor, 'excluded': excluded,
            'action_mode': cfg['action_mode'], 'source_modified': False, 'inactive_frames_removed': False,
            'recorded_action_preserved': True, 'action_contract': action_contract(cfg)})
        work.replace(out); shutil.rmtree(out / '.episodes'); (out / 'conversion_request.json').unlink()
        print(f'Converted realworld {len(rows)} episodes / {cursor} frames -> {out}', flush=True)
        return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE.parent / 'dataset_config.yaml')
    parser.add_argument('--dataset'); parser.add_argument('--group')
    parser.add_argument('--workers', type=int); parser.add_argument('--download', action='store_true')
    parser.add_argument('--dry-run', action='store_true'); parser.add_argument('--verify', action='store_true')
    parser.add_argument('--verify-path', type=Path, help='Decode/verify a completed converted tree without resolving source data')
    args = parser.parse_args(argv)
    if args.verify_path is not None:
        result = verify(args.verify_path, decode=True)
        print(f'Verified {result["total_episodes"]} episodes / {result["total_frames"]} frames', flush=True)
        return
    cfg = load_settings(args.config, args.dataset, args.group)
    if args.workers is not None:
        if args.workers < 1: parser.error('--workers must be positive')
        cfg['workers'] = args.workers
    if args.verify:
        result = verify(cfg['output_path'], decode=True); print(f'Verified {result["total_episodes"]} episodes / {result["total_frames"]} frames'); return
    if args.download:
        source = HubSource(cfg['hf_source'])
        if args.dry_run:
            remote = source.inspect()
            print(json.dumps({'repo': remote['repo'], 'revision': remote['revision'], 'path': remote['path'],
                'files': len(remote['files']), 'bytes': sum(entry['size'] for entry in remote['files']),
                'raw_root': cfg['raw_root'], 'output': cfg['output_path'], 'recorded_action': cfg['recorded_action_space'],
                'action_contract': action_contract(cfg),
                'cameras': cfg['cameras'], 'download_started': False, 'conversion_started': False}, indent=2)); return
        source.download(cfg['raw_root'], workers=cfg['workers'])
    info, selected, excluded, hashes = discover(cfg)
    print(f'Realworld {len(selected)} episodes; recorded action=joint_position7+gripper1; cameras={cfg["cameras"]}; output={cfg["output_path"]}', flush=True)
    if not args.dry_run: convert(cfg, info, selected, excluded, hashes)


if __name__ == '__main__':
    main()
