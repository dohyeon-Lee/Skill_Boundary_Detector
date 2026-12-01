"""Physical frame deletion must preserve action/video/calibration alignment."""
import json
import hashlib
from pathlib import Path
import runpy

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from test_droid_realworld import source, realworld, ROOT

BASE = ROOT / 'lerobot/skillVLA/droid/configs/generate_training_dataset/filtering'
FILTER = runpy.run_path(str(BASE / 'src/filter_dataset.py'))
RULE = dict(joint_motion_threshold=.002, command_change_threshold=.02,
            gripper_motion_threshold=.005, min_pause_frames=3, preserve_edge_frames=1)


def test_collected_filtered_idle_mask_uses_sha_verified_local_parent(tmp_path):
    parent = tmp_path / 'original'
    filtered = tmp_path / 'filtered'
    (parent / 'meta/episodes').mkdir(parents=True)
    (parent / 'data').mkdir()
    (filtered / 'meta').mkdir(parents=True)
    manifest = parent / 'conversion_manifest.json'
    manifest.write_text('{"source":"immutable"}')
    original_info = {'droid': {'derived_joint_velocity_available': True},
                     'data_path': 'data/episode.parquet'}
    (parent / 'meta/info.json').write_text(json.dumps(original_info))
    pd.DataFrame([{'episode_index': 0, 'length': 40, 'data/chunk_index': 0,
                   'data/file_index': 0}]).to_parquet(parent / 'meta/episodes/episodes.parquet')
    pd.DataFrame({'episode_index': [0] * 40, 'source.frame_index': range(40),
                  'derived.action.joint_velocity': [[float(i % 2)] * 7 for i in range(40)]
                  }).to_parquet(parent / 'data/episode.parquet')
    contract = {'source': '/unavailable_yonsei_dataset/original',
                'source_manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (filtered / 'meta/info.json').write_text(json.dumps({'droid': {
        'pause_filter': contract, 'geometry_path': 'meta/episode.npz'}}))
    indices = np.array([0, 5, 20, 39])
    np.savez(filtered / 'meta/episode.npz', source_frame_index=indices)
    adapter = runpy.run_path(str(ROOT / 'lerobot/skillVLA/droid/configs/src/training_filter.py'))
    expected = adapter['raw_episode_mask'](parent, 0)[indices]
    np.testing.assert_array_equal(adapter['raw_episode_mask'](filtered, 0), expected)
    manifest.write_text('{"source":"different"}')
    with pytest.raises(ValueError, match='Original converted source'):
        adapter['raw_episode_mask'](filtered, 0)


def stationary(length=21):
    return pd.DataFrame({'observation.states.joint_state': [[0.] * 7] * length,
        'derived.action.joint_velocity': [[.25] * 7] * length,
        'observation.states.gripper_state': [[0.]] * length,
        'source.action.gripper_position': [[0.]] * length})


def test_nonzero_hold_command_filters_pauses_but_protects_motion_and_gripper():
    frame = stationary()
    keep = FILTER['keep_frames'](frame, RULE)
    assert keep.sum() == 2 and keep[0] and keep[-1]
    for column, value in [('observation.states.joint_state', [0., 0., .02, 0., 0., 0., 0.]),
                          ('derived.action.joint_velocity', [.3] * 7),
                          ('observation.states.gripper_state', [.5]),
                          ('source.action.gripper_position', [.5])]:
        changed = frame.copy(deep=True); changed.at[10, column] = value
        assert FILTER['keep_frames'](changed, RULE)[9:12].all()
    short = stationary(2)
    assert FILTER['keep_frames'](short, RULE).all()


def test_filtered_v3_has_exact_surviving_actions_calibration_and_video(source, tmp_path):
    cfg, _ = source
    # A nonzero constant target error is a stationary hold, not zero command.
    part = next((Path(cfg['raw_root']) / 'data').rglob('*.parquet'))
    table = pq.read_table(part).to_pydict()
    for key in ('observation.gripper_position',): table[key] = [[0.]] * 9
    table['action'] = [row[:7] + [0.] for row in table['action']]
    pq.write_table(pa.Table.from_pydict(table), part)
    cfg['action_mode'] = 'joint_velocity'
    info, episodes, excluded, inputs = realworld.discover(cfg)
    original = realworld.convert(cfg, info, episodes, excluded, inputs)
    hashes = {p: realworld.sha256(p) for p in original.rglob('*') if p.is_file()}
    settings = dict(source=str(original), output=str(original.with_name('filtered')), workers=2, filter=RULE)
    info, manifest, planned, signature, report = FILTER['inspect'](settings)
    assert report['input_frames'] == 9 and report['output_frames'] == 4
    output = FILTER['convert'](settings, info, manifest, planned, signature, report)
    result = realworld.verify(output, decode=True)
    assert result['total_frames'] == 4 and result['total_episodes'] == 2
    for episode, selected in [(0, [0, 4]), (1, [0, 3])]:
        src = pd.read_parquet(original / f'data/chunk-000/file-{episode:03d}.parquet')
        dst = pd.read_parquet(output / f'data/chunk-000/file-{episode:03d}.parquet')
        assert dst['source.frame_index'].tolist() == selected
        assert dst['frame_index'].tolist() == [0, 1]
        np.testing.assert_allclose(dst.timestamp, [0, 1 / 15])
        np.testing.assert_array_equal(np.stack(dst.action), np.stack(src.iloc[selected].action))
        np.testing.assert_array_equal(dst['source.timestamp'], src.iloc[selected]['source.timestamp'])
        with np.load(original / f'meta/droid/episodes/{episode:06d}.npz') as before, np.load(output / f'meta/droid/episodes/{episode:06d}.npz') as after:
            np.testing.assert_array_equal(after['wrist.camera_to_base'], before['wrist.camera_to_base'][selected])
            np.testing.assert_array_equal(after['exterior_1.intrinsics'], before['exterior_1.intrinsics'])
        with av.open(str(output / f'videos/observation.images.image/chunk-000/file-{episode:03d}.mp4')) as video:
            images = [f.to_ndarray(format='rgb24') for f in video.decode(video=0)]
        with av.open(str(original / f'videos/observation.images.image/chunk-000/file-{episode:03d}.mp4')) as video:
            original_images = [f.to_ndarray(format='rgb24') for f in video.decode(video=0)]
        assert len(images) == 2
        for image, index in zip(images, selected, strict=True):
            assert np.abs(image.astype(float) - original_images[index].astype(float)).mean() < 4
    assert hashes == {p: realworld.sha256(p) for p in hashes}
    assert FILTER['convert'](settings, info, manifest, planned, signature, report) == output
    changed = {**report, 'request_sha256': 'changed'}
    with pytest.raises(FileExistsError): FILTER['convert'](settings, info, manifest, planned, signature, changed)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset('local/filtered', root=output, video_backend='pyav')
    assert len(dataset) == 4 and dataset[2]['action'].shape == (8,)
    adapter = runpy.run_path(str(ROOT / 'lerobot/skillVLA/droid/configs/src/training_filter.py'))
    assert adapter['raw_episode_mask'](output, 0).shape == (2,)
    assert json.loads((output / 'filtering_report.json').read_text())['removed_frames'] == 5
