"""Franka FK targets, source consistency gate, source preservation and pose-view reuse."""
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parents[3] / 'lerobot/skillVLA/droid/configs/src'
FK = runpy.run_path(str(BASE / 'franka_target_pose.py'))
VIEW = runpy.run_path(str(BASE / 'dataset_view.py'))


def test_nominal_zero_configuration_and_input_validation():
    transform = FK['fk'](np.zeros(7))
    np.testing.assert_allclose(transform[:3, 3], [.088, 0, .926], atol=1e-12)
    np.testing.assert_allclose(transform[:3, :3], np.diag([1, -1, -1]), atol=1e-12)
    batch = FK['fk'](np.zeros((2, 3, 7)))
    assert batch.shape == (2, 3, 4, 4)
    np.testing.assert_allclose(np.linalg.det(batch[..., :3, :3]), 1)
    with pytest.raises(ValueError):
        FK['fk'](np.zeros(8))
    with pytest.raises(ValueError):
        FK['fk'](np.full(7, np.nan))


def make_source(tmp_path, *, corrupt=False):
    root = tmp_path / 'source'
    (root / 'meta').mkdir(parents=True)
    (root / 'videos').mkdir()
    n = 120
    q = np.tile([.1, -.4, .2, -2., .1, 1.8, .5], (n, 1))
    q[:, 0] += np.linspace(-.3, .3, n)
    goal = q + np.array([.03, -.02, .01, .02, -.01, .03, -.02])
    pose = FK['target_pose'](q)
    if corrupt:
        pose[11, 0] += .02
    grip = (np.arange(n) % 2).astype(float)
    data = {'action': np.c_[goal, grip].tolist(),
        'observation.state': np.c_[q, grip].tolist(),
        'source.action.joint_position': goal.tolist(),
        'source.action.gripper_position': grip.tolist(),
        'observation.states.joint_state': q.tolist(),
        'observation.states.gripper_state': grip.tolist(),
        'observation.states.ee_state': pose.tolist(),
        'episode_index': (np.arange(n)//60).tolist(),
        'frame_index': (np.arange(n)%60).tolist()}
    path = root / 'data/chunk-000/file-000.parquet'
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pydict(data), path)
    info = dict(fps=15, total_frames=n, features={}, droid=dict(
        commanded_joint_velocity_available=False, commanded_cartesian_position_available=False))
    (root/'meta/info.json').write_text(json.dumps(info))
    (root/'meta/stats.json').write_text('{}')
    (root/'conversion_manifest.json').write_text('{}')
    return root


def test_derived_targets_preserve_source_gripper_and_runtime_delta_convention(tmp_path):
    from lerobot.processor.eef_delta_pose import to_eef_delta_pose_actions_numpy
    original = make_source(tmp_path)
    before = {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in original.rglob('*') if p.is_file()}
    result = VIEW['prepare_view'](original, tmp_path/'pose_view', mode='delta_pose')
    frame = pq.read_table(result/'data/chunk-000/file-000.parquet').to_pydict()
    action = np.array(frame['action'])
    state = np.array(frame['observation.state'])
    np.testing.assert_allclose(action[:,:6], FK['target_pose'](frame['source.action.joint_position']), atol=2e-7)
    assert not np.allclose(action[:,:6], state[:,:6])
    np.testing.assert_array_equal(action[:,6], frame['source.action.gripper_position'])
    np.testing.assert_allclose(state[:,:6], frame['observation.states.ee_state'], atol=2e-7)
    delta = to_eef_delta_pose_actions_numpy(action[:4], state[0])
    np.testing.assert_allclose(delta[0,:3], action[0,:3]-state[0,:3])
    np.testing.assert_allclose(delta[1:,:3], np.diff(action[:4,:3],axis=0))
    prev = np.vstack([state[0,3:6], action[:3,3:6]])
    np.testing.assert_allclose((Rotation.from_rotvec(delta[:,3:6]) *
        Rotation.from_rotvec(prev)).as_matrix(), Rotation.from_rotvec(action[:4,3:6]).as_matrix(), atol=1e-6)
    report = json.loads((result/'fk_validation.json').read_text())
    assert report['training_ready'] and report['inconsistent_frames']==0
    FK['require_training_ready'](result)
    assert VIEW['prepare_view'](original,result,mode='delta_pose')==result
    assert (result/'videos').resolve()==original/'videos'
    assert before=={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in original.rglob('*') if p.is_file()}


def test_inconsistent_recorded_poses_cannot_be_used_for_training(tmp_path):
    original=make_source(tmp_path,corrupt=True)
    report, residuals = FK['verify'](original)
    assert report['inconsistent_frames']==1 and not report['training_ready']
    assert residuals['frame_index'][residuals['inconsistent']].tolist()==[11]
    # A different source/TCP convention must fail before writing a view.
    with pytest.raises(ValueError, match='does not match'):
        VIEW['prepare_view'](original,tmp_path/'wrong_frame_view',mode='delta_pose')
    view=tmp_path/'review';view.mkdir()
    (view/'fk_validation.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='consistency review'):
        FK['require_training_ready'](view)


def test_dp_can_preserve_explicitly_reviewed_source_but_rejects_changed_data(tmp_path):
    train = runpy.run_path(str(BASE.parent / 'train_skills/src/train_skills_config.py'))
    source = make_source(tmp_path, corrupt=True)
    # Keep one mismatch below the hard FRAME_MISMATCH threshold (0.5%).
    path = next((source / 'data').rglob('*.parquet'))
    table = pq.read_table(path)
    table = pa.concat_tables([table, table.slice(20), table.slice(20)])
    table = table.set_column(table.schema.get_field_index('episode_index'), 'episode_index',
                             pa.array(np.zeros(len(table), dtype=np.int64)))
    table = table.set_column(table.schema.get_field_index('frame_index'), 'frame_index',
                             pa.array(np.arange(len(table))))
    pq.write_table(table, path)
    report, _ = FK['verify'](source)
    (source / 'fk_validation.json').write_text(json.dumps(report))
    (source / 'training_view_manifest.json').write_text(json.dumps({'source_sha256': 'test-source'}))
    plan = dict(dataset=str(source))
    with pytest.raises(ValueError, match='consistency review'):
        train['validate_dp_pose']({}, plan)
    review = dict(schema='droid_fsq_fk_review/v1', decision='preserve_all_frames',
        source_conversion_sha256='test-source',
        parquet_sha256={str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (source / 'data').rglob('*.parquet')},
        fk_model=report['model'], frames=report['frames'], inconsistent_frames=report['inconsistent_frames'],
        user_authorized_at_kst='2026-12-02T09:00:00+09:00')
    train['validate_dp_pose'](dict(dp_fk_review=review), plan)
    with pytest.raises(ValueError, match='does not match'):
        train['validate_dp_pose'](dict(dp_fk_review=True), plan)
    path = next((source / 'data').rglob('*.parquet'))
    table = pq.read_table(path)
    pq.write_table(table.replace_schema_metadata({'review_test': 'changed'}), path)
    with pytest.raises(ValueError, match='does not match'):
        train['validate_dp_pose'](dict(dp_fk_review=review), plan)
