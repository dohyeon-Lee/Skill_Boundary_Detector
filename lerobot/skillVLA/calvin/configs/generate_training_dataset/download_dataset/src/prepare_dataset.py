#!/usr/bin/env python3
"""Original continuous CALVIN play -> selective, resumable LeRobot v3 RGB data.

No annotation-based slicing, temporal downsampling, action relabeling, or
synthetic finger states. A source frame's rel_actions remains paired with that
same frame. D validation/FT observations are never downloaded for ABC PT.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import errno
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import threading
import time

import numpy as np
import yaml

from remote_zip import RemoteZip, atomic_json
from camera_geometry import intrinsics, look_at_world_to_camera

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'lerobot/src/lerobot').is_dir())
FORMAT = 'skillvla_calvin_play/v1'
CAMERAS = {'rgb_static': ('image', (200, 200)), 'rgb_gripper': ('wrist_image', (84, 84))}
REQUIRED = ['rgb_static', 'rgb_gripper', 'robot_obs', 'scene_obs', 'actions', 'rel_actions']


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def settings(path):
    cfg = yaml.safe_load(Path(path).read_text())
    for key in ('dataset_root', 'cache_root'):
        p = Path(cfg[key]).expanduser()
        cfg[key] = str(p if p.is_absolute() else ROOT / p)
    if not 0 < cfg['fraction'] <= 1 or cfg.get('fps') != 30:
        raise ValueError('Require fraction in (0,1] and native 30 Hz')
    if cfg.get('selection') != 'whole_recordings' or cfg.get('environments') != ['A', 'B', 'C']:
        raise ValueError('This PT converter selects whole recordings from ABC only')
    if cfg.get('source_prefix') != 'task_ABC_D/training' or set(cfg['fields']) != set(REQUIRED):
        raise ValueError('ABC PT requires original training prefix and all six RGB/state/action fields')
    for key in ('workers', 'encoder_threads', 'index_workers'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be positive')
    if Path(cfg['output_name']).name != cfg['output_name'] or cfg['output_name'] in ('.', '..', ''):
        raise ValueError('output_name must be one safe folder name')
    cfg['output'] = str(Path(cfg['dataset_root']) / cfg['output_name'])
    return cfg


def source_metadata(archive, cfg):
    prefix = cfg['source_prefix']
    out = Path(cfg['cache_root']) / 'metadata'
    files = ['ep_start_end_ids.npy', 'scene_info.npy', '.hydra/merged_config.yaml']
    result = {}
    for name in files:
        target = out / name
        if not target.exists():
            value = archive.extract(prefix + '/' + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(value)
        result[name] = target
    return result


def scene_intervals(value):
    """Normalize official scene_info.npy values to inclusive integer ranges."""
    a = np.asarray(value)
    if a.shape == (2,):
        a = a[None]
    if a.ndim != 2 or a.shape[1] != 2 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f'Unexpected scene interval schema: {value!r}')
    return [(int(lo), int(hi)) for lo, hi in a]


def select_recordings(episodes, scenes, fraction, seed, environments=('A', 'B', 'C')):
    episodes = np.asarray(episodes)
    if episodes.ndim != 2 or episodes.shape[1] != 2:
        raise ValueError('ep_start_end_ids must be Nx2 inclusive ranges')
    groups = {name: [] for name in environments}
    intervals = {str(k).removeprefix('calvin_scene_'): scene_intervals(v) for k, v in scenes.items()}
    ordered = sorted((int(a), int(b)) for a, b in episodes)
    for i, (lo, hi) in enumerate(ordered):
        if lo > hi or (i and lo <= ordered[i - 1][1]):
            raise ValueError('Original play recording intervals overlap or are invalid')
        matched = [env for env, spans in intervals.items() if any(a <= lo and hi <= b for a, b in spans)]
        if len(matched) != 1:
            raise ValueError(f'Cannot uniquely assign recording {lo}:{hi} to environment')
        env = matched[0]
        if env in groups:
            groups[env].append({'environment': env, 'start': lo, 'end': hi, 'length': hi - lo + 1})
    selected, counts = [], {}
    for env, rows in groups.items():
        if not rows:
            raise ValueError(f'No recordings for {env}; refuse a mislabeled ABC dataset')
        total = sum(x['length'] for x in rows)
        target = max(1, round(total * fraction))
        shuffled = list(rows)
        random.Random(f'{seed}:{env}').shuffle(shuffled)
        # Exact deterministic subset-sum over whole recording lengths. Python
        # integer bitsets avoid a large float DP table and keep each environment
        # within the nearest achievable frame count to the requested fraction.
        reachable = [1]
        for row in shuffled:
            reachable.append(reachable[-1] | (reachable[-1] << row['length']))
        count = next(candidate for delta in range(total + 1)
                     for candidate in ([target] if delta == 0 else [target - delta, target + delta])
                     if 0 < candidate <= total and (reachable[-1] >> candidate) & 1)
        chosen, remaining = [], count
        for i in range(len(shuffled) - 1, -1, -1):
            if not (reachable[i] >> remaining) & 1:
                chosen.append(shuffled[i])
                remaining -= shuffled[i]['length']
        if fraction == 1:
            chosen, count = rows, total
        selected.extend(chosen)
        counts[env] = {'source_recordings': len(rows), 'source_frames': total,
                       'selected_recordings': len(chosen), 'selected_frames': count,
                       'selected_fraction': count / total, 'hours': count / 30 / 3600}
    selected.sort(key=lambda x: (x['environment'], x['start']))
    return selected, counts


def plan(archive, cfg, paths):
    # Only trusted official metadata contains an object NPY. Actual observation
    # NPY arrays below are always loaded with allow_pickle=False.
    episodes = np.load(paths['ep_start_end_ids.npy'], allow_pickle=False)
    scenes = np.load(paths['scene_info.npy'], allow_pickle=True).item()
    selected, counts = select_recordings(episodes, scenes, cfg['fraction'], cfg['seed'])
    request = {'format': FORMAT, 'source': archive.identity, 'source_prefix': cfg['source_prefix'],
               'fraction': cfg['fraction'], 'seed': cfg['seed'], 'fps': 30,
               'fields': REQUIRED, 'selection': 'whole_recordings', 'recordings': selected,
               'video_crf': cfg['video_crf'],
               'metadata_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
               'converter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'reader_sha256': hashlib.sha256((HERE / 'remote_zip.py').read_bytes()).hexdigest()}
    request['camera_geometry_sha256'] = hashlib.sha256((HERE / 'camera_geometry.py').read_bytes()).hexdigest()
    return {**request, 'request_sha256': fingerprint(request), 'per_environment': counts,
            'frames': sum(x['length'] for x in selected), 'output': cfg['output'],
            'language_used': False, 'temporal_subsampling': False,
            'sensor_download': 'CRC-checked NPY prefix; stop before depth/tactile when source member ordering permits'}


def ensure_space(path, cfg):
    if shutil.disk_usage(path).free < cfg['min_free_gib'] * 2**30:
        raise OSError(errno.ENOSPC, 'CALVIN minimum free-space reserve reached; stop without resubmitting')


def vector_stats(value):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    result = {k: f(a, axis=0).tolist() for k, f in [('min', np.min), ('max', np.max), ('mean', np.mean), ('std', np.std)]}
    result['count'] = [len(a)]
    result.update({f'q{q:02d}': np.percentile(a, q, axis=0).tolist() for q in [1, 10, 50, 90, 99]})
    return result


def read_frame(archive, member, fields):
    values, transferred = archive.extract_arrays(member, fields)
    arrays = {key: np.load(io.BytesIO(raw), allow_pickle=False) for key, raw in values.items()}
    for key, shape in {'actions': (7,), 'rel_actions': (7,), 'robot_obs': (15,), 'scene_obs': (24,),
                       'rgb_static': (200, 200, 3), 'rgb_gripper': (84, 84, 3)}.items():
        a = arrays[key]
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f'Invalid {key} shape/value in {member["name"]}')
        if key.startswith('rgb_') and a.dtype != np.uint8:
            raise ValueError('RGB must be uint8')
    if float(arrays['rel_actions'][-1]) not in (-1, 1):
        raise ValueError('CALVIN gripper must be -1 close / +1 open')
    return arrays, transferred


def convert_recording(rank, row, archive, cfg, work, request_id, stop=None):
    if stop is not None and stop.is_set():
        raise RuntimeError('Preparation stopped after another recording failed')
    import av
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = work / '.episodes' / f'{rank:06d}'
    marker = directory / 'episode.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['request_sha256'] != request_id or saved['source'] != row:
            raise ValueError('Cached episode belongs to another selection')
        for name, item in saved['files'].items():
            path = directory / name
            if not path.is_file() or path.stat().st_size != item['size'] or sha256(path) != item['sha256']:
                raise ValueError(f'Cached episode checksum mismatch: {path}')
        return saved
    directory.mkdir(parents=True, exist_ok=True)
    ensure_space(work, cfg)
    source_ids = list(range(row['start'], row['end'] + 1))
    with sqlite3.connect(archive.database) as db:
        members = []
        for index in source_ids:
            name = f'{cfg["source_prefix"]}/episode_{index:07d}.npz'
            m = db.execute('SELECT name,offset,compressed,size,crc,method FROM members WHERE name=?', (name,)).fetchone()
            if m is None:
                raise ValueError(f'Missing original frame: {name}')
            members.append(dict(zip(('name', 'offset', 'compressed', 'size', 'crc', 'method'), m)))
    videos, streams, image_acc = {}, {}, {}
    columns = {key: [] for key in ['observation.state', 'observation.states.ee_state',
        'observation.states.joint_state', 'observation.states.gripper_state', 'action',
        'source.actions', 'source.robot_obs', 'source.scene_obs']}
    wire_bytes = 0
    try:
        for camera, (alias, (height, width)) in CAMERAS.items():
            container = av.open(str(directory / f'{alias}.mp4'), mode='w')
            stream = container.add_stream('libx264', rate=30)
            stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
            stream.options = {'crf': str(cfg['video_crf']), 'preset': 'veryfast', 'threads': str(cfg['encoder_threads'])}
            videos[camera], streams[camera] = container, stream
            image_acc[camera] = {'sum': np.zeros(3), 'square': np.zeros(3), 'min': np.ones(3),
                                 'max': np.zeros(3), 'pixels': 0}
        # Bounded lookahead, while maintaining chronological frame/action order.
        with ThreadPoolExecutor(max_workers=4) as pool:
            for first in range(0, len(members), 32):
                if stop is not None and stop.is_set():
                    raise RuntimeError('Another recording failed; stop this worker and preserve completed episodes')
                for offset, (arrays, transferred) in enumerate(pool.map(
                        lambda member: read_frame(archive, member, cfg['fields']), members[first:first + 32])):
                    robot = arrays['robot_obs'].astype(np.float32)
                    columns['observation.state'].append(robot[:7])  # XYZ, Euler xyz, measured width
                    columns['observation.states.ee_state'].append(robot[:6])
                    columns['observation.states.joint_state'].append(robot[7:14])
                    columns['observation.states.gripper_state'].append(robot[6:7])
                    columns['action'].append(arrays['rel_actions'].astype(np.float32))
                    for source, value in [('actions', arrays['actions']), ('robot_obs', robot), ('scene_obs', arrays['scene_obs'])]:
                        columns[f'source.{source}'].append(value.astype(np.float32))
                    for camera in CAMERAS:
                        image = arrays[camera]
                        frame = av.VideoFrame.from_ndarray(image, format='rgb24')
                        for packet in streams[camera].encode(frame):
                            videos[camera].mux(packet)
                        # True image moments, using all source pixels.
                        a = image.reshape(-1, 3).astype(np.float64) / 255
                        acc = image_acc[camera]
                        acc['sum'] += a.sum(0); acc['square'] += (a * a).sum(0)
                        acc['min'] = np.minimum(acc['min'], a.min(0)); acc['max'] = np.maximum(acc['max'], a.max(0))
                        acc['pixels'] += len(a)
                    wire_bytes += transferred
                ensure_space(work, cfg)
                if first % 960 == 0:
                    atomic_json(directory / 'progress.json', {'frames': min(first + 32, row['length']),
                        'total_frames': row['length'], 'wire_bytes': wire_bytes, 'updated_at': time.time()})
                    print(f'recording {rank} {row["environment"]} frames {min(first + 32, row["length"])}/{row["length"]}', flush=True)
    finally:
        for camera, container in videos.items():
            try:
                for packet in streams[camera].encode():
                    container.mux(packet)
            finally:
                container.close()
    n = row['length']
    frame = pd.DataFrame({key: list(values) for key, values in columns.items()})
    frame['timestamp'] = np.arange(n, dtype=np.float32) / 30
    frame['frame_index'] = np.arange(n, dtype=np.int64)
    frame['source.frame_index'] = source_ids
    frame['source.environment_index'] = np.full(n, ord(row['environment']) - ord('A'), dtype=np.int64)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), directory / 'frames.parquet')
    stats = {key: vector_stats(np.asarray(value)) for key, value in columns.items()}
    for key in ['timestamp', 'frame_index', 'source.frame_index', 'source.environment_index']:
        stats[key] = vector_stats(frame[key])
    for camera, (alias, _) in CAMERAS.items():
        acc = image_acc[camera]
        mean = acc['sum'] / acc['pixels']
        std = np.sqrt(np.maximum(acc['square'] / acc['pixels'] - mean * mean, 0))
        stats[f'observation.images.{alias}'] = {
            key: value.reshape(3, 1, 1).tolist() for key, value in
            [('min', acc['min']), ('max', acc['max']), ('mean', mean), ('std', std)]}
        stats[f'observation.images.{alias}']['count'] = [n]
    files = {p.name: {'size': p.stat().st_size, 'sha256': sha256(p)} for p in directory.iterdir()
             if p.name in ('frames.parquet', 'image.mp4', 'wrist_image.mp4')}
    result = {'request_sha256': request_id, 'source': row, 'length': n, 'wire_bytes': wire_bytes,
              'stats': stats, 'files': files}
    atomic_json(marker, result)
    return result


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while b := f.read(2**20):
            h.update(b)
    return h.hexdigest()


def features():
    dims = {'observation.state': 7, 'observation.states.ee_state': 6,
            'observation.states.joint_state': 7, 'observation.states.gripper_state': 1,
            'action': 7, 'source.actions': 7, 'source.robot_obs': 15, 'source.scene_obs': 24}
    result = {k: {'dtype': 'float32', 'shape': [d], 'names': None} for k, d in dims.items()}
    for key in ['index', 'episode_index', 'task_index', 'frame_index', 'source.frame_index', 'source.environment_index']:
        result[key] = {'dtype': 'int64', 'shape': [1], 'names': None}
    result['timestamp'] = {'dtype': 'float32', 'shape': [1], 'names': None}
    for _, (alias, (height, width)) in CAMERAS.items():
        result[f'observation.images.{alias}'] = {'dtype': 'video', 'shape': [height, width, 3],
            'names': ['height', 'width', 'channels'], 'info': {'video.height': height, 'video.width': width,
            'video.fps': 30, 'video.channels': 3, 'video.codec': 'h264', 'video.pix_fmt': 'yuv420p',
            'video.is_depth_map': False, 'has_audio': False}}
    return result


def aggregate_image_stats(stats):
    n = np.array([x['count'][0] for x in stats], dtype=float)
    means = np.array([x['mean'] for x in stats])
    stds = np.array([x['std'] for x in stats])
    w = (n / n.sum()).reshape(-1, 1, 1, 1)
    mean = (means * w).sum(0)
    var = ((stds ** 2 + (means - mean) ** 2) * w).sum(0)
    return {'min': np.min([x['min'] for x in stats], axis=0).tolist(),
            'max': np.max([x['max'] for x in stats], axis=0).tolist(),
            'mean': mean.tolist(), 'std': np.sqrt(var).tolist(), 'count': [int(n.sum())]}


def assemble(work, cfg, selection, markers, paths):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = features()
    info = {'codebase_version': 'v3.0', 'robot_type': 'franka', 'total_episodes': len(markers),
        'total_frames': selection['frames'], 'total_tasks': 1, 'chunks_size': 1000, 'fps': 30,
        'splits': {'train': f'0:{len(markers)}'},
        'data_path': 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
        'video_path': 'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4',
        'data_files_size_in_mb': 100, 'video_files_size_in_mb': 200, 'features': schema,
        'environment_type': 'calvin', 'calvin': {'format': FORMAT,
        'action': 'original_rel_actions_world_frame_xyz_euler_scale50_20_gripper_minus1_close_plus1_open',
        'state': 'measured_world_xyz_euler_xyz_gripper_width7', 'language_used': False,
        'camera_config': 'meta/calvin/merged_config.yaml',
        'source_recordings': 'meta/calvin/selection_manifest.json', 'image_projection_alignment_verified': False}}
    episode_rows, tables, cursor = [], [], 0
    for rank, (source, marker) in enumerate(zip(selection['recordings'], markers)):
        directory = work / '.episodes' / f'{rank:06d}'
        frame = pd.DataFrame(pq.read_table(directory / 'frames.parquet').to_pydict())
        n = len(frame)
        frame['index'] = np.arange(cursor, cursor + n, dtype=np.int64)
        frame['episode_index'] = np.full(n, rank, dtype=np.int64)
        frame['task_index'] = np.zeros(n, dtype=np.int64)
        chunk, file = divmod(rank, 1000)
        target = work / info['data_path'].format(chunk_index=chunk, file_index=file)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), target)
        tables.append(frame)
        stats = deepcopy(marker['stats'])
        for key in ['index', 'episode_index', 'task_index']:
            stats[key] = vector_stats(frame[key])
        episode = {'episode_index': rank, 'length': n, 'tasks': ['Interact with objects'],
            'dataset_from_index': cursor, 'dataset_to_index': cursor + n,
            'data/chunk_index': chunk, 'data/file_index': file,
            'meta/episodes/chunk_index': 0, 'meta/episodes/file_index': 0}
        for _, (alias, _) in CAMERAS.items():
            key = f'observation.images.{alias}'
            target = work / info['video_path'].format(video_key=key, chunk_index=chunk, file_index=file)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                os.link(directory / f'{alias}.mp4', target)
            episode.update({f'videos/{key}/chunk_index': chunk, f'videos/{key}/file_index': file,
                            f'videos/{key}/from_timestamp': 0., f'videos/{key}/to_timestamp': n / 30})
        for key, values in stats.items():
            for name, value in values.items():
                episode[f'stats/{key}/{name}'] = value
        episode_rows.append(episode)
        cursor += n
    meta = work / 'meta/episodes/chunk-000/file-000.parquet'
    meta.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(episode_rows), preserve_index=False), meta)
    pd.DataFrame({'task_index': [0]}, index=pd.Index(['Interact with objects'], name='task')).to_parquet(work / 'meta/tasks.parquet')
    # Exact full-corpus numeric quantiles, not an average of per-episode quantiles.
    all_frames = pd.concat(tables, ignore_index=True)
    stats = {}
    for key in schema:
        if schema[key]['dtype'] == 'video':
            stats[key] = aggregate_image_stats([m['stats'][key] for m in markers])
        else:
            stats[key] = vector_stats(np.asarray(all_frames[key].tolist()))
    atomic_json(work / 'meta/stats.json', stats)
    atomic_json(work / 'meta/info.json', info)
    geometry = work / 'meta/calvin'
    geometry.mkdir(exist_ok=True)
    for name, path in paths.items():
        shutil.copyfile(path, geometry / Path(name).name)
    collection = yaml.safe_load(paths['.hydra/merged_config.yaml'].read_text())
    cameras = collection.get('cameras', {})
    if 'static' in cameras and 'gripper' in cameras:
        static = cameras['static']
        transform = look_at_world_to_camera(static)
        np.savez_compressed(geometry / 'camera_calibration.npz',
            static_K=intrinsics(static), static_world_to_camera=transform,
            static_projection=intrinsics(static) @ transform[:3],
            gripper_K=intrinsics(cameras['gripper']))
        atomic_json(geometry / 'camera_calibration.json', {
            'source': 'recorded .hydra/merged_config.yaml', 'pixel_origin': 'top_left',
            'world_to_camera_axes': 'right_down_forward', 'uv_normalization': '2*u/width-1, 2*v/height-1',
            'wrist_extrinsics': 'dynamic; recover gripper_cam link using same-frame source.robot_obs joints and recorded robot model',
            'camera_config': cameras, 'robot_config': collection.get('robot', {}),
            'static_projection_visual_validation': False})
    atomic_json(geometry / 'selection_manifest.json', selection)
    atomic_json(work / 'conversion_manifest.json', {**selection, 'complete': True,
        'downloaded_bytes': sum(m['wire_bytes'] for m in markers), 'sensor_fields_saved': REQUIRED,
        'gripper_finger_states_fabricated': False})


def verify(root, decode=True):
    import av
    import pyarrow.parquet as pq
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text())
    selection = json.loads((root / 'meta/calvin/selection_manifest.json').read_text())
    episodes = pq.read_table(root / 'meta/episodes/chunk-000/file-000.parquet').to_pylist()
    if len(episodes) != len(selection['recordings']) or info['fps'] != 30:
        raise ValueError('Dataset selection/fps mismatch')
    total = 0
    for ep, source in zip(episodes, selection['recordings']):
        n = ep['length']
        frame = pq.read_table(root / info['data_path'].format(chunk_index=ep['data/chunk_index'], file_index=ep['data/file_index'])).to_pydict()
        if n != source['length'] or not np.array_equal(frame['source.frame_index'], np.arange(source['start'], source['end'] + 1)):
            raise ValueError('Source frames missing/reordered')
        if not np.array_equal(frame['frame_index'], np.arange(n)) or not np.allclose(frame['timestamp'], np.arange(n) / 30, atol=1e-4):
            raise ValueError('Timestep/action alignment mismatch')
        if not np.array_equal(frame['index'], np.arange(total, total + n)):
            raise ValueError('Global frame index mismatch')
        for key, feature in info['features'].items():
            if feature['dtype'] != 'video':
                continue
            video = root / info['video_path'].format(video_key=key, chunk_index=ep['data/chunk_index'], file_index=ep['data/file_index'])
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                if (stream.height, stream.width) != tuple(feature['shape'][:2]) or stream.average_rate != 30:
                    raise ValueError('Video geometry/fps mismatch')
                if decode and sum(1 for _ in container.decode(video=0)) != n:
                    raise ValueError('Decoded video and numeric action lengths differ')
        total += n
    if total != info['total_frames'] or total != selection['frames']:
        raise ValueError('Final frame count mismatch')
    return {'verified': True, 'episodes': len(episodes), 'frames': total, 'fps': 30, 'videos_fully_decoded': decode}


def preview(root):
    from PIL import Image, ImageDraw
    import av
    import pyarrow.parquet as pq
    root = Path(root)
    selection = json.loads((root / 'meta/calvin/selection_manifest.json').read_text())
    info = json.loads((root / 'meta/info.json').read_text())
    canvas = Image.new('RGB', (800, 280 * 3), 'white')
    draw = ImageDraw.Draw(canvas)
    for y, env in enumerate(['A', 'B', 'C']):
        rank = next(i for i, row in enumerate(selection['recordings']) if row['environment'] == env)
        for x, alias in enumerate(['image', 'wrist_image']):
            video = root / info['video_path'].format(video_key=f'observation.images.{alias}', chunk_index=rank // 1000, file_index=rank % 1000)
            with av.open(str(video)) as container:
                image = next(container.decode(video=0)).to_image()
            image.thumbnail((380, 240))
            canvas.paste(image, (x * 400 + (400 - image.width) // 2, y * 280 + 28))
            draw.text((x * 400 + 100, y * 280 + 8), f'{env} / {alias} / source {selection["recordings"][rank]["start"]}', fill='black')
    canvas.save(root / 'preview.png')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE.parent / 'dataset_config.yaml')
    parser.add_argument('--dry-run', action='store_true', help='Download index/metadata only; save selection plan')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args(argv)
    cfg = settings(args.config)
    if args.verify:
        print(json.dumps(verify(cfg['output']), indent=2)); return
    root = Path(cfg['dataset_root'])
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.calvin_prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_space(root, cfg)
        archive = RemoteZip(cfg['source_url'], cfg['cache_root'], cfg['index_workers'], cfg['network_timeout'])
        archive.build_index()
        paths = source_metadata(archive, cfg)
        selection = plan(archive, cfg, paths)
        plan_path = root / (cfg['output_name'] + '.selection.json')
        if plan_path.exists() and json.loads(plan_path.read_text())['request_sha256'] != selection['request_sha256']:
            raise ValueError('Selection/converter changed; choose a new output name or inspect the partial request')
        atomic_json(plan_path, selection)
        print(json.dumps({k: selection[k] for k in ['frames', 'per_environment', 'request_sha256', 'output']}, indent=2), flush=True)
        if args.dry_run:
            return
        output = Path(cfg['output'])
        if output.exists():
            manifest = json.loads((output / 'conversion_manifest.json').read_text())
            if manifest['request_sha256'] != selection['request_sha256']:
                raise ValueError('Output belongs to a different request')
            print(json.dumps(verify(output), indent=2)); return
        work = output.with_name('.' + output.name + '.building')
        work.mkdir(exist_ok=True)
        atomic_json(work / 'selection_manifest.json', selection)
        status = root / (cfg['output_name'] + '.progress.json')
        try:
            markers = []
            stop = threading.Event()
            def run_recording(rank, row):
                try:
                    return convert_recording(rank, row, archive, cfg, work, selection['request_sha256'], stop)
                except BaseException:
                    stop.set()
                    raise
            with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
                futures = [pool.submit(run_recording, rank, row)
                           for rank, row in enumerate(selection['recordings'])]
                # On ENOSPC or a corrupt frame, cancel queued recordings and
                # stop active workers before they download further payloads.
                try:
                    for rank, future in enumerate(futures):
                        markers.append(future.result())
                        atomic_json(status, {'state': 'RUNNING', 'completed_recordings': rank + 1,
                            'total_recordings': len(futures), 'completed_frames': sum(m['length'] for m in markers),
                            'total_frames': selection['frames'], 'updated_at': time.time()})
                except BaseException:
                    stop.set()
                    for future in futures:
                        future.cancel()
                    raise
            assemble(work, cfg, selection, markers, paths)
            result = verify(work)
            preview(work)
            atomic_json(work / 'verification.json', result)
            atomic_json(work / 'checksums.json', {
                str(path.relative_to(work)): {'size': path.stat().st_size, 'sha256': sha256(path)}
                for path in sorted(work.rglob('*'))
                if path.is_file() and '.episodes' not in path.relative_to(work).parts
                and path.name != 'checksums.json'})
            work.rename(output)
            shutil.rmtree(output / '.episodes')
            atomic_json(status, {'state': 'COMPLETED', **result, 'output': str(output)})
            print(json.dumps({'output': str(output), **result}, indent=2), flush=True)
        except BaseException as error:
            atomic_json(status, {'state': 'FAILED', 'reason': str(error),
                'storage_failure': isinstance(error, OSError) and error.errno == errno.ENOSPC,
                'automatic_resubmit': False, 'updated_at': time.time()})
            raise


if __name__ == '__main__':
    main()
