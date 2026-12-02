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


def test_source_frame_parallel_hf_matrix_columns_preserve_values(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from datasets import Array2D, Features, Value
    arrays = {'episode_index': [0, 0, 1, 1], 'frame_index': [0, 1, 0, 1],
              'index': [0, 1, 2, 3], 'timestamp': [0., 1 / 15, 0., 1 / 15],
              'matrix': np.arange(4 * 4 * 4).reshape(4, 4, 4).tolist()}
    features = Features({key: Value('float64' if key == 'timestamp' else 'int64')
                         for key in arrays if key != 'matrix'})
    features['matrix'] = Array2D(shape=(4, 4), dtype='float64')
    pq.write_table(pa.Table.from_pydict(arrays, schema=features.arrow_schema), tmp_path / 'frames.parquet')
    info = {'data_path': 'frames.parquet', 'fps': 15}
    def read(index):
        episode = {'data/chunk_index': 0, 'data/file_index': 0, 'episode_index': index,
                   'length': 2, 'dataset_from_index': index * 2, 'dataset_to_index': index * 2 + 2}
        _, frame = realworld.source_frame(tmp_path, info, episode)
        np.testing.assert_array_equal(np.asarray(frame['matrix'].tolist()),
                                      np.asarray(arrays['matrix'])[index * 2:index * 2 + 2])
        assert frame['matrix'].dtype == np.dtype('O')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(read, [0, 1] * 8))


def test_state_only_dp_does_not_send_preserved_geometry_through_worker_ipc(source, tmp_path):
    from lerobot.datasets.factory import make_dataset
    from torch.utils.data import DataLoader
    cfg, _ = source
    cfg['action_mode'] = 'joint_velocity'
    info, selected, excluded, hashes = realworld.discover(cfg)
    converted = realworld.convert(cfg, info, selected, excluded, hashes)
    configs = ROOT / 'lerobot/skillVLA/droid/configs'
    train = __import__('runpy').run_path(str(configs / 'train_skills/src/train_skills_config.py'))
    config = train['load_config'](configs / 'train_skills/DP/dp_config.yaml')
    config.update(project_root=str(tmp_path), dataset_root=str(converted.parent),
        source_dataset=converted.name, target_dataset='joint_view', dp_device='cpu',
        dp_n_obs_steps=2, dp_future_action_horizon=2)
    config['droid_dataset']['group'] = 'all'
    plan = train['resolve'](config, 'DP')
    train['VIEW']['prepare_joint_view'](plan['source_dataset'], plan['dataset'])
    dataset = make_dataset(train['build_dp_config'](config, plan))
    row = dataset[0]
    assert row['action'].shape == (2, 8) and row['observation.state'].shape == (2, 8)
    assert not any(key.startswith('source.') or 'camera_' in key or 'derived.' in key for key in row)
    for batch in DataLoader(dataset, batch_size=2, num_workers=2, multiprocessing_context='spawn', prefetch_factor=4):
        assert batch['action'].shape[1:] == (2, 8)
    import pyarrow.parquet as pq
    original_columns = pq.read_schema(next((converted / 'data').rglob('*.parquet'))).names
    assert 'source.action.recorded' in original_columns
    assert 'observation.camera_intrinsics.wrist_left' in original_columns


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
    with pytest.raises(ValueError, match='no recorded EEF|verified robot/tool model'):
        registry['prepare_view'](output, output.with_name('wrong_eef'), mode='delta_pose')


def test_official_rectangular_storage_preserves_calibration_and_model_letterbox(source):
    from camera_geometry import resize_geometry, resize_rgb
    from PIL import Image
    defaults = yaml.safe_load((BASE / 'dataset_config.yaml').read_text())
    assert defaults['image_size'] == [180, 320]
    # A 16:9 source fills the stored image; padding belongs to model preprocessing.
    rh, rw, top, left, transform = resize_geometry(1280, 720, [180, 320])
    assert (rh, rw, top, left) == (180, 320, 0, 0)
    np.testing.assert_allclose(transform, [[.25, 0, -.375], [0, .25, -.375], [0, 0, 1]])
    image = np.random.default_rng(42).integers(0, 256, (72, 128, 3), dtype=np.uint8)
    np.testing.assert_array_equal(resize_rgb(image, [18, 32]),
        np.asarray(Image.fromarray(image).resize((32, 18), resample=Image.Resampling.BICUBIC)))
    cfg, original = source
    cfg['image_size'] = [24, 32]  # fixture is 4:3; storage supports non-square videos
    info, episodes, excluded, inputs = realworld.discover(cfg)
    output = realworld.convert(cfg, info, episodes, excluded, inputs)
    result = realworld.verify(output, decode=True)
    assert result['features']['observation.images.image']['shape'] == [24, 32, 3]
    with np.load(output / 'meta/droid/episodes/000000.npz') as geometry:
        np.testing.assert_allclose(geometry['exterior_1.intrinsics'], [[20, 0, 16], [0, 20, 12], [0, 0, 1]])
    frame = pd.concat([pd.read_parquet(p) for p in sorted((output / 'data').rglob('*.parquet'))])
    np.testing.assert_array_equal(np.stack(frame.action), original['action'])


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


def test_play_selection_freezes_all_episodes_and_quality_without_changing_global(tmp_path):
    global_file = ROOT / 'lerobot/skillVLA/droid/configs/global_config.yaml'
    before = global_file.read_bytes()
    cfg = launcher.load_configuration(launcher.arguments(['--dataset', 'play_data', '--download', '--dry-run']))
    assert cfg['hf_source']['path'] == 'dataset_realworld/play_data/success/lerobot'
    assert Path(cfg['raw_root']) == ROOT / cfg['hf_source']['path']
    assert Path(cfg['output_path']) == ROOT / 'dataset_DROID/play_data'
    assert cfg['cameras'] == ['exterior_1', 'wrist']
    assert cfg['action_mode'] == 'joint_velocity' and cfg['recorded_action_space'] == 'joint_position'
    frozen = launcher.snapshot_settings(cfg, 8)
    assert frozen['success_only'] is False
    assert frozen['image_size'] == [180, 320] and frozen['video_crf'] == 18
    # An explicit conversion override still wins over the source default.
    override = tmp_path / 'dataset.yaml'
    settings = yaml.safe_load((BASE / 'dataset_config.yaml').read_text())
    override.write_text(yaml.safe_dump({**settings, 'success_only': True}))
    assert realworld.load_settings(override, dataset='play_data')['success_only'] is True
    assert realworld.load_settings(BASE / 'dataset_config.yaml', dataset='coffee_making')['success_only'] is True
    assert global_file.read_bytes() == before


def test_coffee_v3_selection_uses_separate_source_and_preserves_conversion_quality(tmp_path, monkeypatch):
    global_file = ROOT / 'lerobot/skillVLA/droid/configs/global_config.yaml'
    before = global_file.read_bytes()
    cfg = launcher.load_configuration(launcher.arguments(['--dataset', 'coffee_making_v3', '--download', '--dry-run']))
    prefix = 'dataset_realworld/coffee_making_v3/success/lerobot'
    assert cfg['hf_source'] == {'repo': 'Dohyeon-Lee-02/SkillVLA', 'path': prefix, 'revision': 'main'}
    assert Path(cfg['raw_root']) == ROOT / prefix
    assert Path(cfg['output_path']) == ROOT / 'dataset_DROID/coffee_making_v3'
    assert Path(cfg['calibration_root']) == ROOT / prefix / 'meta/camera_calibration'
    frozen = launcher.snapshot_settings(cfg, 8)
    assert frozen['action_mode'] == 'joint_velocity' and frozen['recorded_action_space'] == 'joint_position'
    assert frozen['cameras'] == ['exterior_1', 'wrist'] and frozen['success_only'] is True
    assert frozen['image_size'] == [180, 320] and frozen['video_crf'] == 18
    assert global_file.read_bytes() == before
    # Reload only the snapshot, while the active global source is filtered.
    import copy
    original_run_path = realworld.runpy.run_path
    global_loader = realworld.CONFIGS / 'src/global_config_loader.py'
    active = original_run_path(str(global_loader))['load_global_config'](global_file, resolve_dataset=False)
    active = copy.deepcopy(active)
    active['droid_dataset']['name'] = 'play_data_noops'
    def load(path, *args, **kwargs):
        if Path(path) == global_loader:
            return {'load_global_config': lambda *_a, **_k: copy.deepcopy(active)}
        return original_run_path(path, *args, **kwargs)
    monkeypatch.setattr(realworld.runpy, 'run_path', load)
    path = tmp_path / 'frozen.yaml'
    path.write_text(yaml.safe_dump(frozen))
    reloaded = realworld.load_settings(path)
    assert reloaded['droid_dataset']['name'] == 'coffee_making_v3'
    assert reloaded['source_dataset'] == 'coffee_making_v3' and not reloaded.get('filtered_from')
    assert reloaded['hf_source'] == cfg['hf_source']


def test_play_without_task_success_labels_keeps_full_trajectories(source):
    cfg, original = source
    path = next((Path(cfg['raw_root']) / 'data').rglob('*.parquet'))
    table = pq.read_table(path).drop(['success'])
    pq.write_table(table, path)
    info_path = Path(cfg['raw_root']) / 'meta/info.json'
    metadata = json.loads(info_path.read_text())
    del metadata['features']['success']
    info_path.write_text(json.dumps(metadata))
    cfg.update(success_only=False, action_mode='joint_velocity')
    info, episodes, excluded, inputs = realworld.discover(cfg)
    assert len(episodes) == 2 and not excluded
    output = realworld.convert(cfg, info, episodes, excluded, inputs)
    verified = realworld.verify(output, decode=True)
    assert verified['total_episodes'] == 2 and verified['total_frames'] == len(original['action'])
    frame = pd.concat([pd.read_parquet(p) for p in sorted((output / 'data').rglob('*.parquet'))])
    np.testing.assert_array_equal(np.stack(frame['source.action.recorded']), original['action'])
    cfg['success_only'] = True
    with pytest.raises(ValueError, match='success_only requires recorded success flags'):
        realworld.discover(cfg)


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
