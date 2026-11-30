"""Realworld positions, packed-v3 video intervals, calibration and safe HF resume."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'lerobot/skillVLA/droid/configs/generate_training_dataset/download_dataset'
sys.path.insert(0, str(BASE / 'src'))
try:
    import prepare_realworld as realworld
    import hf_source
    from test_droid_launcher import launcher
finally:
    sys.path.pop(0)


def video(path, length):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=15)
        stream.width, stream.height, stream.pix_fmt = 32, 24, 'yuv420p'
        stream.codec_context.thread_count = 1
        for index in range(length):
            frame = av.VideoFrame.from_ndarray(np.full((24, 32, 3), 20 + 20 * index, np.uint8), format='rgb24')
            for packet in stream.encode(frame): output.mux(packet)
        for packet in stream.encode(): output.mux(packet)


@pytest.fixture
def source(tmp_path):
    raw = tmp_path / 'raw'
    calibration = raw / 'meta/camera_calibration'; calibration.mkdir(parents=True)
    cfg = realworld.load_settings(BASE / 'dataset_config.yaml', dataset='coffee_making')
    cfg.update(raw_root=str(raw), calibration_root=str(calibration), dataset_root=str(tmp_path / 'datasets'),
               output_path=str(tmp_path / 'datasets/coffee'), output_name='coffee', image_size=[32, 32], workers=2,
               action_mode='joint_position')
    length = 9
    grip = (np.arange(length) % 2).astype(np.float32)[:, None]
    joints = np.tile(np.array([.1, -.5, .2, -2.5, .1, 1.9, .3], np.float32), (length, 1))
    ee = np.zeros((length, 6), np.float32); ee[:, 0] = np.arange(length) * .01; ee[:, 2] = 1; ee[:, 3] = .2
    action = np.c_[joints + .05, grip]
    arrays = {'observation.state': np.c_[joints, grip, np.zeros((length, 7)), grip, ee, grip, grip].astype(np.float32),
              'action': action, 'observation.joint_positions': np.c_[joints, grip],
              'observation.joint_velocities': np.c_[np.ones((length, 7)) * .01, grip],
              'observation.cartesian_position': np.c_[ee, grip], 'observation.gripper_position': grip,
              'reward': np.ones((length, 1)), 'success': np.ones((length, 1)), 'done': np.zeros((length, 1)),
              'observation.recording_timestamp': np.arange(length)[:, None] / 15 + 1000}
    k = np.array([[20., 0, 16], [0, 20, 12], [0, 0, 1]])
    for name in ['side_view_1_left', 'wrist_left']:
        arrays[f'observation.camera_intrinsics.{name}'] = np.tile(k, (length, 1, 1))
        transforms = np.tile(np.eye(4), (length, 1, 1))
        if name == 'wrist_left': transforms[:, 0, 3] = np.arange(length) * .01
        arrays[f'observation.camera_extrinsics.{name}'] = transforms
        arrays[f'observation.camera_image_size.{name}'] = np.tile([32, 24], (length, 1))
        arrays[f'observation.camera_stamp_ns.{name}'] = np.arange(length, dtype=np.int64)[:, None] + 100000
        if name == 'wrist_left': arrays[f'observation.camera_extrinsics_ee.{name}'] = np.tile(np.eye(4), (length, 1, 1))
    arrays['episode_index'] = np.array([0] * 5 + [1] * 4, np.int64)[:, None]
    arrays['frame_index'] = np.r_[np.arange(5), np.arange(4)][:, None]
    arrays['timestamp'] = (arrays['frame_index'] / 15).astype(np.float32)
    arrays['index'] = np.arange(length, dtype=np.int64)[:, None]
    arrays['task_index'] = np.zeros((length, 1), np.int64)
    features = {key: {'dtype': str(value.dtype), 'shape': list(value.shape[1:]), 'names': None} for key, value in arrays.items()}
    data = raw / 'data/chunk-000/file-000.parquet'; data.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pydict({key: value.ravel().tolist() if value.shape[1:] == (1,) else value.tolist() for key, value in arrays.items()}), data)
    rows = []
    for episode, start, count in [(0, 0, 5), (1, 5, 4)]:
        row = dict(episode_index=episode, length=count, dataset_from_index=start, dataset_to_index=start + count)
        row.update({'data/chunk_index': 0, 'data/file_index': 0})
        for name in ['side_view_1_left', 'wrist_left']:
            key = 'observation.images.' + name
            row.update({f'videos/{key}/chunk_index': 0, f'videos/{key}/file_index': 0,
                        f'videos/{key}/from_timestamp': start / 15, f'videos/{key}/to_timestamp': (start + count) / 15})
            features[key] = {'dtype': 'video', 'shape': [24, 32, 3], 'names': ['height', 'width', 'channels'],
                             'info': {'video.fps': 15, 'video.height': 24, 'video.width': 32, 'video.channels': 3}}
        rows.append(row)
        (calibration / f'episode_{episode:06d}.json').write_text(json.dumps({'episode_index': episode,
            'extrinsics': 'T_base_camera maps camera-frame points to robot base; column vectors'}))
    ep = raw / 'meta/episodes/chunk-000/file-000.parquet'; ep.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(ep, index=False)
    pd.DataFrame({'task_index': [0]}, index=pd.Index(['Make coffee'], name='task')).to_parquet(raw / 'meta/tasks.parquet')
    (raw / 'meta/info.json').write_text(json.dumps(dict(codebase_version='v3.0', fps=15, total_episodes=2, total_frames=length,
        features=features, data_path='data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
        video_path='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4')))
    (raw / 'meta/stats.json').write_text('{}')
    for name in ['side_view_1_left', 'wrist_left']:
        video(raw / f'videos/observation.images.{name}/chunk-000/file-000.mp4', length)
    return cfg, arrays


def test_realworld_keeps_position_actions_eef_and_dynamic_calibration(source):
    cfg, original = source
    hashes = {path: realworld.sha256(path) for path in Path(cfg['raw_root']).rglob('*') if path.is_file()}
    info, episodes, excluded, inputs = realworld.discover(cfg)
    output = realworld.convert(cfg, info, episodes, excluded, inputs)
    converted = realworld.verify(output, decode=True)
    assert (converted['total_episodes'], converted['total_frames']) == (2, 9)
    assert converted['droid']['action_mode'] == 'joint_position'
    assert converted['droid']['cameras'] == ['exterior_1', 'wrist']
    assert converted['features']['observation.state']['shape'] == [8]
    frame = pd.concat([pd.read_parquet(path) for path in sorted((output / 'data').rglob('*.parquet'))])
    np.testing.assert_array_equal(np.stack(frame.action), original['action'])
    np.testing.assert_array_equal(np.stack(frame['source.observation.state']), original['observation.state'])
    np.testing.assert_array_equal(np.stack(frame['observation.cartesian_position']), original['observation.cartesian_position'])
    assert 'source.action.joint_velocity' not in frame and 'source.action.cartesian_position' not in frame
    with np.load(output / 'meta/droid/episodes/000001.npz', allow_pickle=False) as geometry:
        np.testing.assert_allclose(geometry['exterior_1.intrinsics'], [[20, 0, 16], [0, 20, 16], [0, 0, 1]])
        np.testing.assert_allclose(geometry['wrist.camera_to_base'][:, 0, 3], np.arange(5, 9) * .01)
        assert geometry['wrist.source_video_frame_index'].tolist() == [5, 6, 7, 8]
    key = 'observation.images.image'
    with av.open(str(output / f'videos/{key}/chunk-000/file-001.mp4')) as decoded:
        pixels = [f.to_ndarray(format='rgb24') for f in decoded.decode(video=0)]
    assert len(pixels) == 4 and pixels[0][:4].max() < 8
    assert abs(pixels[0][8:24].mean() - 120) < 8  # packed stream starts at source frame 5, not 0
    assert hashes == {path: realworld.sha256(path) for path in hashes}
    assert realworld.convert(cfg, info, episodes, excluded, inputs) == output
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset('local/coffee', root=output, video_backend='pyav')
    assert dataset[0]['action'].shape == (8,)
    assert dataset[0]['observation.images.image'].shape == (3, 32, 32)
    registry = __import__('runpy').run_path(str(ROOT / 'lerobot/skillVLA/droid/configs/src/dataset_view.py'))
    with pytest.raises(ValueError, match='no recorded EEF'):
        registry['prepare_view'](output, output.with_name('wrong_eef'), mode='delta_pose')


def test_droid_velocity_is_target_minus_same_frame_state_not_temporal_derivative(source):
    cfg, original = source
    cfg['action_mode'] = 'joint_velocity'
    info, episodes, excluded, inputs = realworld.discover(cfg)
    output = realworld.convert(cfg, info, episodes, excluded, inputs)
    converted = realworld.verify(output, decode=True)
    frame = pd.concat([pd.read_parquet(path) for path in sorted((output / 'data').rglob('*.parquet'))])
    expected = (original['action'][:, :7] - original['observation.joint_positions'][:, :7]) / .2
    np.testing.assert_allclose(np.stack(frame.action)[:, :7], expected)
    np.testing.assert_array_equal(np.stack(frame.action)[:, 7:], original['action'][:, 7:])
    np.testing.assert_array_equal(np.stack(frame['source.action.recorded']), original['action'])
    # Targets are constant across frames: differentiating them would yield zero.
    assert expected.min() > .24 and converted['droid']['action_mode'] == 'joint_velocity'
    registry = __import__('runpy').run_path(str(ROOT / 'lerobot/skillVLA/droid/configs/src/dataset_view.py'))
    view = registry['prepare_joint_view'](output, output.with_name('velocity_view'))
    contract = json.loads((view / 'training_view_manifest.json').read_text())
    assert contract['action_provenance']['max_joint_delta_radians'] == .2
    viewed = pd.concat([pd.read_parquet(path) for path in sorted((view / 'data').rglob('*.parquet'))])
    np.testing.assert_allclose(np.stack(viewed.action), np.stack(frame.action))


def test_camera_convention_and_source_ids_are_validated(source):
    cfg, _ = source
    bad = Path(cfg['calibration_root']) / 'episode_000000.json'
    bad.write_text(json.dumps({'episode_index': 99, 'extrinsics': 'T_base_camera'}))
    with pytest.raises(ValueError, match='calibration identity'):
        realworld.discover(cfg)


def test_cli_selects_coffee_without_changing_active_droid_dataset():
    global_file = ROOT / 'lerobot/skillVLA/droid/configs/global_config.yaml'
    before = global_file.read_bytes()
    args = launcher.arguments(['--dataset', 'coffee_making', '--download', '--dry-run'])
    cfg = launcher.load_configuration(args)
    assert cfg['recorded_action_space'] == 'joint_position' and cfg['source_format'] == 'realworld_lerobot'
    assert cfg['cameras'] == ['exterior_1', 'wrist']
    assert global_file.read_bytes() == before


def test_hf_range_resume_and_checksum_before_publication(tmp_path, monkeypatch):
    data = b'this is the complete recorded data'
    entry = {'relative_path': 'data/sample.parquet', 'path': 'folder/data/sample.parquet',
             'size': len(data), 'lfs': {'oid': hashlib.sha256(data).hexdigest()}}
    target = tmp_path / entry['relative_path']; target.parent.mkdir()
    target.with_name(target.name + '.hf-partial').write_bytes(data[:7])
    calls = []
    class Response:
        status_code = 206
        headers = {'Content-Range': f'bytes 7-{len(data)-1}/{len(data)}'}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
        def iter_content(self, *args): yield data[7:]
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get(self, url, **kwargs): calls.append(kwargs); return Response()
    hub = hf_source.HubSource({'repo': 'test/private', 'path': 'folder'})
    monkeypatch.setattr(hub, 'session', Session)
    hub.download_file(tmp_path, 'a' * 40, entry)
    assert calls[0]['headers']['Range'] == 'bytes=7-' and target.read_bytes() == data
    target.write_bytes(b'x' * len(data))
    with pytest.raises(FileExistsError, match='differs from pinned HF'):
        hub.download_file(tmp_path, 'a' * 40, entry)
    with pytest.raises(ValueError, match='Unsafe'):
        hf_source.safe_child(tmp_path, '../escape')


def test_hf_enospc_stops_before_downloading(tmp_path, monkeypatch):
    hub = hf_source.HubSource({'repo': 'test/private', 'path': 'folder'})
    monkeypatch.setattr(hub, 'inspect', lambda *args: {'files': [{'relative_path': 'file', 'size': 100}]})
    monkeypatch.setattr(hf_source.shutil, 'disk_usage', lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError) as failure:
        hub.download(tmp_path / 'raw')
    assert failure.value.errno == 28 and not (tmp_path / 'raw').exists()
