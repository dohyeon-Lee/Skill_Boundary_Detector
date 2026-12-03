"""Continuous-play selection and selective ZIP transfer contracts."""
import importlib.util
import io
from pathlib import Path
import sys
import zipfile
import sqlite3

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[3] / 'lerobot/skillVLA/calvin/configs/generate_training_dataset/download_dataset/src'
sys.path.insert(0, str(SOURCE))
from remote_zip import RemoteZip
from prepare_dataset import select_recordings, convert_recording, assemble, verify, preview, REQUIRED
from camera_geometry import intrinsics, look_at_world_to_camera, project_world


def archive_fixture():
    rng = np.random.default_rng(4)
    inner = io.BytesIO()
    np.savez_compressed(inner, actions=np.arange(7), robot_obs=np.arange(15),
                        rgb_static=rng.integers(256, size=(200, 200, 3), dtype=np.uint8),
                        depth_static=rng.normal(size=(600, 600)))
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('training/episode_0000000.npz', inner.getvalue())
    raw = outer.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        info = z.infolist()[0]
    member = dict(name=info.filename, offset=info.header_offset, compressed=info.compress_size,
                  size=info.file_size, crc=info.CRC, method=info.compress_type)
    reader = object.__new__(RemoteZip)
    reader.identity = {'size': len(raw)}
    ranges = []
    def read(at, n):
        assert 0 <= at <= at + n <= len(raw)
        ranges.append((at, n))
        return raw[at:at + n]
    reader.read = read
    return reader, member, inner.getvalue(), raw, ranges


def test_prefix_is_identical_to_full_npz_and_skips_depth():
    reader, member, original, raw, ranges = archive_fixture()
    wanted = ['actions', 'robot_obs', 'rgb_static']
    result, transferred = reader.extract_arrays(member, wanted)
    with np.load(io.BytesIO(original)) as expected:
        for key in wanted:
            np.testing.assert_array_equal(np.load(io.BytesIO(result[key])), expected[key])
    assert transferred == sum(n for _, n in ranges)
    assert transferred < len(raw) / 4  # most of the large depth suffix was never requested


def test_inner_crc_failure_is_not_silently_accepted():
    reader, member, original, raw, ranges = archive_fixture()
    damaged = bytearray(original)
    # CRC is in the first NPY local header, separate from its compressed data.
    damaged[14] ^= 1
    with pytest.raises(ValueError, match='CRC'):
        RemoteZip.npz_prefix(bytes(damaged), ['actions'])


def test_outer_full_member_crc_is_checked_for_metadata():
    reader, member, original, raw, ranges = archive_fixture()
    member['crc'] ^= 1
    with pytest.raises(ValueError, match='CRC'):
        RemoteZip.unpack(member, raw)


def test_selection_preserves_whole_recordings_and_balances_environment():
    episodes = [[0, 9], [10, 29], [30, 59], [100, 109], [110, 129], [130, 159],
                [200, 209], [210, 229], [230, 259], [300, 359]]
    scenes = {'calvin_scene_A': [0, 59], 'calvin_scene_B': [100, 159],
              'calvin_scene_C': [200, 259], 'calvin_scene_D': [300, 359]}
    rows, counts = select_recordings(episodes, scenes, 1 / 3, 42)
    assert rows == select_recordings(episodes, scenes, 1 / 3, 42)[0]
    assert set(r['environment'] for r in rows) == set('ABC')
    assert all([r['start'], r['end']] in episodes for r in rows)
    assert all(x['selected_frames'] == 20 for x in counts.values())
    assert all(r['length'] == r['end'] - r['start'] + 1 for r in rows)


def test_invalid_source_ranges_are_rejected():
    with pytest.raises(ValueError, match='overlap'):
        select_recordings([[0, 9], [8, 20]], {'A': [0, 99]}, 1 / 3, 42)


def test_camera_matches_native_lookat_and_top_left_pixel_convention():
    camera = dict(fov=60, width=200, height=200, aspect=1,
                  look_from=[0, 0, 1], look_at=[0, 0, 0], up_vector=[0, 1, 0])
    uv, valid = project_world([[0, 0, 0], [0, .1, 0], [.1, 0, 0]],
                              intrinsics(camera), look_at_world_to_camera(camera))
    np.testing.assert_allclose(uv[0], [100, 100])
    assert valid.all() and uv[1, 1] < 100 and uv[2, 0] > 100


def test_real_video_parquet_conversion_preserves_frame_action_pairs(tmp_path):
    pytest.importorskip('av')
    pq = pytest.importorskip('pyarrow.parquet')
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for i in range(9):
            inner = io.BytesIO()
            action = np.array([i / 10, 0, 0, 0, 0, 0, -1 if i % 2 else 1], dtype=np.float32)
            np.savez_compressed(inner, actions=action + 1, rel_actions=action,
                robot_obs=np.arange(15, dtype=np.float32) / 10,
                scene_obs=np.arange(24, dtype=np.float32),
                rgb_static=np.full((200, 200, 3), 20 * i, dtype=np.uint8),
                rgb_gripper=np.full((84, 84, 3), 20 * i, dtype=np.uint8))
            z.writestr(f'task_ABC_D/training/episode_{i:07d}.npz', inner.getvalue())
    raw = outer.getvalue()
    reader = object.__new__(RemoteZip)
    reader.identity = {'size': len(raw)}
    reader.read = lambda offset, n: raw[offset:offset + n]
    reader.database = tmp_path / 'index.sqlite'
    with sqlite3.connect(reader.database) as db:
        db.execute('CREATE TABLE members(name TEXT PRIMARY KEY, offset INTEGER, compressed INTEGER, size INTEGER, crc INTEGER, method INTEGER)')
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            db.executemany('INSERT INTO members VALUES(?,?,?,?,?,?)',
                [(m.filename, m.header_offset, m.compress_size, m.file_size, m.CRC, m.compress_type) for m in z.infolist()])
    rows = [{'environment': env, 'start': i * 3, 'end': i * 3 + 2, 'length': 3} for i, env in enumerate('ABC')]
    cfg = {'source_prefix': 'task_ABC_D/training', 'fields': REQUIRED, 'min_free_gib': 0,
           'encoder_threads': 1, 'video_crf': 18}
    work = tmp_path / 'converted'; work.mkdir()
    markers = [convert_recording(i, row, reader, cfg, work, 'test-request') for i, row in enumerate(rows)]
    metadata = tmp_path / 'merged_config.yaml'; metadata.write_text('cameras: {}\n')
    selection = {'recordings': rows, 'frames': 9, 'request_sha256': 'test-request'}
    assemble(work, cfg, selection, markers, {'.hydra/merged_config.yaml': metadata})
    assert verify(work) == {'verified': True, 'episodes': 3, 'frames': 9, 'fps': 30, 'videos_fully_decoded': True}
    for rank in range(3):
        frame = pq.read_table(work / f'data/chunk-000/file-{rank:03d}.parquet').to_pydict()
        assert frame['source.frame_index'] == list(range(rank * 3, rank * 3 + 3))
        np.testing.assert_allclose(np.array(frame['action'])[:, 0], np.arange(rank * 3, rank * 3 + 3) / 10)
    preview(work)
    assert (work / 'preview.png').is_file()
