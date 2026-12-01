"""Remove sustained pauses from converted realworld demos into a separate v3 tree.

This deliberately compresses time. Original timestamps/frame IDs, actions and
calibration remain aligned, but the new 15-Hz timeline skips removed waits.
It is distinct from the training-start-only OpenPI idle sampler.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'lerobot/src/lerobot').is_dir())
sys.path.insert(0, str(HERE.parents[1] / 'download_dataset/src'))
from prepare_dataset import sha256, vector_stats, write_json, link
from prepare_realworld import source_frame, numeric, verify

RULE = 'sustained_joint_and_command_and_gripper_pause/v1'


def load_config(path):
    global_config = yaml.safe_load((HERE.parents[2] / 'global_config.yaml').read_text())
    cfg = yaml.safe_load(Path(path).read_text())
    root = Path(global_config['dataset_root'])
    if not root.is_absolute(): root = ROOT / root
    for key in ('source_dataset', 'output_name'):
        if not isinstance(cfg[key], str) or Path(cfg[key]).name != cfg[key] or cfg[key] in ('', '.', '..'):
            raise ValueError(f'{key} must be a single dataset folder name')
    cfg['source'] = str((root / cfg['source_dataset']).resolve())
    cfg['output'] = str((root / cfg['output_name']).resolve())
    if cfg['source'] == cfg['output']: raise ValueError('Output must differ from source')
    if type(cfg['workers']) is not int or cfg['workers'] < 1: raise ValueError('workers must be positive')
    rule = cfg['filter']
    for key in ('joint_motion_threshold', 'command_change_threshold', 'gripper_motion_threshold'):
        if isinstance(rule[key], bool) or not np.isfinite(rule[key]) or rule[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('min_pause_frames', 'preserve_edge_frames'):
        if type(rule[key]) is not int or rule[key] < 1: raise ValueError(f'{key} must be positive')
    if rule['min_pause_frames'] <= 2 * rule['preserve_edge_frames']:
        raise ValueError('min_pause_frames must exceed twice preserve_edge_frames')
    return cfg


def adjacent_change(values):
    """Both sides of a change protect its pre-action and post-action samples."""
    change = np.max(np.abs(np.diff(np.asarray(values), axis=0)), axis=1)
    return np.maximum(np.r_[0., change], np.r_[change, 0.])


def runs(mask):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(changes == 1).tolist(), np.flatnonzero(changes == -1).tolist(), strict=True))


def keep_frames(frame, rule):
    joints = numeric(frame['observation.states.joint_state'], [7])
    command = numeric(frame['derived.action.joint_velocity'], [7])
    grip = numeric(frame['observation.states.gripper_state'], [1])
    grip_command = numeric(frame['source.action.gripper_position'], [1])
    idle = ((adjacent_change(joints) < rule['joint_motion_threshold']) &
            (adjacent_change(command) < rule['command_change_threshold']) &
            (adjacent_change(grip) < rule['gripper_motion_threshold']) &
            (adjacent_change(grip_command) < rule['gripper_motion_threshold']))
    keep = np.ones(len(frame), dtype=bool)
    for start, end in runs(idle):
        if end - start >= rule['min_pause_frames']:
            keep[start + rule['preserve_edge_frames']:end - rule['preserve_edge_frames']] = False
    # Always preserve episode endpoints, including final success/terminal labels.
    keep[[0, -1]] = True
    return keep


def inspect(cfg):
    source = Path(cfg['source'])
    manifest = json.loads((source / 'conversion_manifest.json').read_text())
    info = json.loads((source / 'meta/info.json').read_text())
    if not info.get('droid', {}).get('derived_joint_velocity_available'):
        raise ValueError('This pause filter currently requires a converted realworld joint-command dataset')
    if info['droid'].get('pause_filter'):
        raise ValueError('Refusing repeated time compression; select the original converted source')
    if not np.isclose(info['fps'], 15): raise ValueError('Expected 15-Hz converted data')
    episodes = pd.concat([pd.read_parquet(p) for p in sorted((source / 'meta/episodes').rglob('*.parquet'))])
    episodes = episodes.sort_values('episode_index').reset_index(drop=True)
    if episodes.episode_index.tolist() != list(range(info['total_episodes'])):
        raise ValueError('Expected contiguous converted episode IDs')
    planned = []; files = set(source.glob('meta/*.json')) | set(source.glob('meta/*.parquet'))
    files.update((source / 'meta/episodes').rglob('*.parquet'))
    for row in episodes.to_dict('records'):
        part, frame = source_frame(source, info, row)
        keep = keep_frames(frame, cfg['filter'])
        episode = int(row['episode_index'])
        geometry = source / info['droid']['geometry_path'].format(episode_index=episode)
        provenance = source / info['droid']['provenance_path'].format(episode_index=episode)
        files.update([part, geometry, provenance])
        for key, feature in info['features'].items():
            if feature['dtype'] == 'video':
                files.add(source / info['video_path'].format(video_key=key,
                    chunk_index=int(row[f'videos/{key}/chunk_index']), file_index=int(row[f'videos/{key}/file_index'])))
        planned.append({'episode_index': episode, 'input_frames': len(frame), 'output_frames': int(keep.sum()),
                        'removed_ranges': runs(~keep), 'row': row})
    report = {'rule': RULE, 'source': str(source), 'output': cfg['output'], 'settings': cfg['filter'],
              'episodes': len(planned), 'input_frames': int(episodes.length.sum()),
              'output_frames': sum(row['output_frames'] for row in planned),
              'per_episode': [{k: v for k, v in row.items() if k != 'row'} for row in planned],
              'source_manifest_sha256': sha256(source / 'conversion_manifest.json'),
              'time_compressed': True, 'original_fps': 15, 'output_fps': 15,
              'video_encoding': {'codec': 'h264', 'crf': 18, 'resize': False}}
    report['removed_frames'] = report['input_frames'] - report['output_frames']
    signature = {str(p.relative_to(source)): [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(files)}
    request = {'report': report, 'source_files': signature, 'code_sha256': sha256(Path(__file__))}
    report['request_sha256'] = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    return info, manifest, planned, signature, report


def filter_video(source, target, start, keep, fps):
    sums = np.zeros(3); squares = np.zeros(3); low = np.ones(3); high = np.zeros(3)
    written = 0; seen = 0
    with av.open(str(source)) as reader, av.open(str(target), 'w') as writer:
        original = reader.streams.video[0]
        if not np.isclose(float(original.average_rate), fps): raise ValueError('Source video FPS differs')
        original.codec_context.thread_count = 1
        stream = writer.add_stream('libx264', rate=fps)
        stream.width, stream.height, stream.pix_fmt = original.width, original.height, 'yuv420p'
        stream.codec_context.thread_count = 1; stream.options = {'crf': '18', 'preset': 'veryfast'}
        if start: reader.seek(int((start / fps) / original.time_base), stream=original, backward=True)
        for image in reader.decode(original):
            position = float(image.pts * image.time_base) * fps
            index = int(round(position)) - start
            if index < 0: continue
            if index == len(keep): break
            if abs(position - round(position)) > .01 or index != seen:
                raise ValueError('Source video frame/timestamp mismatch')
            seen += 1
            if not keep[index]: continue
            rgb = image.to_ndarray(format='rgb24')
            pixels = rgb.reshape(-1, 3).astype(np.float64) / 255
            sums += pixels.sum(0); squares += np.square(pixels).sum(0)
            low = np.minimum(low, pixels.min(0)); high = np.maximum(high, pixels.max(0))
            image = av.VideoFrame.from_ndarray(rgb, format='rgb24'); image.pts = written
            for packet in stream.encode(image): writer.mux(packet)
            written += 1
        for packet in stream.encode(): writer.mux(packet)
        if seen != len(keep) or written != int(keep.sum()): raise ValueError('Filtered video count differs')
        mean = sums / (written * stream.width * stream.height)
        values = [('min', low), ('max', high), ('mean', mean),
                  ('std', np.sqrt(np.maximum(squares / (written * stream.width * stream.height) - mean**2, 0)))]
    return {**{k: v.reshape(3, 1, 1).tolist() for k, v in values}, 'count': [written]}


def convert_episode(plan, cfg, info, work):
    episode = plan['episode_index']; row = plan['row']; source = Path(cfg['source'])
    directory = work / '.episodes' / f'{episode:06d}'
    if (directory / 'done.json').is_file():
        done = json.loads((directory / 'done.json').read_text())
        if all((directory / key).stat().st_size == size for key, size in done['files'].items()): return done
        raise ValueError('Completed filter cache damaged; preserve and inspect')
    if directory.exists(): shutil.rmtree(directory)  # owned incomplete episode only
    directory.mkdir(parents=True)
    _, frame = source_frame(source, info, row); keep = keep_frames(frame, cfg['filter'])
    filtered = frame.iloc[np.flatnonzero(keep)].copy(); length = len(filtered)
    filtered['filtering.input_frame_index'] = np.flatnonzero(keep)
    filtered['timestamp'] = np.arange(length, dtype=np.float32) / info['fps']
    filtered['frame_index'] = np.arange(length, dtype=np.int64)
    stats = {}
    for key, feature in info['features'].items():
        if feature['dtype'] != 'video': continue
        path = source / info['video_path'].format(video_key=key,
            chunk_index=int(row[f'videos/{key}/chunk_index']), file_index=int(row[f'videos/{key}/file_index']))
        stats[key] = filter_video(path, directory / (key + '.mp4'),
                                 int(round(row[f'videos/{key}/from_timestamp'] * info['fps'])), keep, info['fps'])
    with np.load(source / info['droid']['geometry_path'].format(episode_index=episode), allow_pickle=False) as geometry:
        aligned = ('camera_to_base', 'camera_to_ee', 'camera_stamp_ns', 'source_video_frame_index')
        arrays = {k: v[keep] if k == 'source_frame_index' or k.endswith(aligned) else v
                  for k, v in geometry.items()}
        np.savez_compressed(directory / 'cameras.npz', **arrays)
    provenance = json.loads((source / info['droid']['provenance_path'].format(episode_index=episode)).read_text())
    provenance['pause_filter'] = {k: v for k, v in plan.items() if k != 'row'}
    provenance['pause_filter']['settings'] = cfg['filter']
    provenance['removed_inactive_steps'] = len(frame) - length
    provenance['filtered_control_steps'] = length
    write_json(directory / 'episode.json', provenance)
    pq.write_table(pa.Table.from_pandas(filtered, preserve_index=False), directory / 'frames.parquet')
    done = {'length': length, 'video_stats': stats,
            'files': {p.name: p.stat().st_size for p in directory.iterdir() if p.is_file()}}
    write_json(directory / 'done.json', done)
    return done


def convert(cfg, info, manifest, planned, signature, report):
    from lerobot.datasets.compute_stats import aggregate_feature_stats
    source, output = Path(cfg['source']), Path(cfg['output']); output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name('.' + output.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            if json.loads((output / 'filtering_report.json').read_text())['request_sha256'] != report['request_sha256']:
                raise FileExistsError('Output belongs to another filter request; choose a new output_name')
            verify(output, decode=True); return output
        work = output.with_name('.' + output.name + '.building')
        marker = work / 'filtering_request.json'
        if work.exists() and (not marker.is_file() or json.loads(marker.read_text()) != report):
            raise FileExistsError('Partial output belongs to another filter request; preserved')
        # Keep space for temporary per-episode data plus the final view. No retries on ENOSPC.
        needed = sum(size for size, _ in signature.values()) * 2
        if shutil.disk_usage(output.parent).free < needed + 1024**3:
            raise OSError(28, 'Not enough space for separate filtered dataset', str(output))
        work.mkdir(exist_ok=True); write_json(marker, report)
        with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
            done = list(pool.map(lambda p: convert_episode(p, cfg, info, work), planned))
        result = deepcopy(info); statistics = []; rows = []; cursor = 0
        result['features']['filtering.input_frame_index'] = {'dtype': 'int64', 'shape': [1], 'names': None}
        for plan, completed in zip(planned, done, strict=True):
            episode = plan['episode_index']; directory = work / '.episodes' / f'{episode:06d}'
            frame = pd.read_parquet(directory / 'frames.parquet'); length = len(frame)
            frame['index'] = np.arange(cursor, cursor + length, dtype=np.int64)
            chunk, file = divmod(episode, 1000)
            path = work / result['data_path'].format(chunk_index=chunk, file_index=file)
            path.parent.mkdir(parents=True, exist_ok=True); pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
            stats = dict(completed['video_stats'])
            stats.update({k: vector_stats(numeric(frame[k], f['shape'])) for k, f in result['features'].items() if f['dtype'] != 'video'})
            row = {k: v for k, v in plan['row'].items() if not k.startswith('stats/')}
            row.update(length=length, dataset_from_index=cursor, dataset_to_index=cursor + length)
            row.update({'data/chunk_index': chunk, 'data/file_index': file})
            for key in completed['video_stats']:
                link(directory / (key + '.mp4'), work / result['video_path'].format(video_key=key, chunk_index=chunk, file_index=file))
                row.update({f'videos/{key}/chunk_index': chunk, f'videos/{key}/file_index': file,
                            f'videos/{key}/from_timestamp': 0., f'videos/{key}/to_timestamp': length / info['fps']})
            for filename, field in [('cameras.npz', 'geometry_path'), ('episode.json', 'provenance_path')]:
                link(directory / filename, work / result['droid'][field].format(episode_index=episode))
            for key, values in stats.items():
                for name, value in values.items(): row[f'stats/{key}/{name}'] = value
            rows.append(row); statistics.append(stats); cursor += length
        path = work / 'meta/episodes/chunk-000/file-000.parquet'; path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(path, index=False)
        shutil.copy2(source / 'meta/tasks.parquet', work / 'meta/tasks.parquet')
        merged = {key: aggregate_feature_stats([{name: np.asarray(value) for name, value in ep[key].items()}
                                               for ep in statistics]) for key in statistics[0]}
        write_json(work / 'meta/stats.json', {k: {n: v.tolist() for n, v in values.items()} for k, values in merged.items()})
        result['total_frames'] = cursor
        result['droid']['pause_filter'] = {'rule': RULE, 'source': str(source), 'source_manifest_sha256': report['source_manifest_sha256'],
                                         'time_compressed': True, 'settings': cfg['filter']}
        write_json(work / 'meta/info.json', result)
        verify(work, decode=True)
        for name, expected in signature.items():
            stat = (source / name).stat()
            if [stat.st_size, stat.st_mtime_ns] != expected: raise ValueError('Source changed during filtering')
        write_json(work / 'filtering_report.json', report)
        write_json(work / 'conversion_manifest.json', {**manifest, 'format': 'skillvla_filtered_realworld/v1',
            'request_sha256': report['request_sha256'], 'frames': cursor, 'inactive_frames_removed': True,
            'pause_filter': report, 'source_modified': False})
        work.replace(output); shutil.rmtree(output / '.episodes'); (output / 'filtering_request.json').unlink()
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE.parent / 'filter_config.yaml')
    parser.add_argument('--dry-run', action='store_true', help='Count candidates; do not create an output dataset')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args(); cfg = load_config(args.config)
    if args.verify:
        verified = verify(cfg['output'], decode=True)
        print(f'Verified {verified["total_episodes"]} episodes / {verified["total_frames"]} frames'); return
    info, manifest, planned, signature, report = inspect(cfg)
    print(json.dumps({k: v for k, v in report.items() if k != 'per_episode'}, indent=2), flush=True)
    if not args.dry_run:
        print(f'Filtered dataset: {convert(cfg, info, manifest, planned, signature, report)}', flush=True)


if __name__ == '__main__':
    main()
