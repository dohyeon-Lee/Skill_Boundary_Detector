"""Nominal Franka link8 FK for recorded absolute joint targets.

Geometry: Franka Robotics' franka_ros franka_arm.xacro (joint1..joint8):
https://github.com/frankarobotics/franka_ros/blob/develop/franka_description/robots/common/franka_arm.xacro
No hand/TCP offset is guessed or fitted. Measured joints must reproduce the
recorded EEF in this base/link8 convention before training is permitted.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


MODEL = 'franka_nominal_base_to_link8/v1'
XYZ = ((0, 0, .333), (0, 0, 0), (0, -.316, 0), (.0825, 0, 0),
       (-.0825, .384, 0), (0, 0, 0), (.088, 0, 0))
ROLL = (0, -np.pi/2, np.pi/2, np.pi/2, -np.pi/2, np.pi/2, np.pi/2)
POSITION_TOLERANCE_M = .001
ROTATION_TOLERANCE_DEG = .1


def fk(joints):
    """(...,7) radians -> (...,4,4) base-to-link8; no gripper/TCP extension."""
    joints = np.asarray(joints, dtype=np.float64)
    if joints.ndim < 1 or joints.shape[-1] != 7 or not np.isfinite(joints).all():
        raise ValueError('Franka FK needs finite seven-joint positions in radians')
    shape = joints.shape[:-1]
    q = joints.reshape(-1, 7)
    transform = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    for axis, (xyz, roll) in enumerate(zip(XYZ, ROLL, strict=True)):
        origin = np.eye(4)
        origin[:3, :3] = Rotation.from_euler('x', roll).as_matrix()
        origin[:3, 3] = xyz
        joint = np.broadcast_to(np.eye(4), transform.shape).copy()
        joint[:, :3, :3] = Rotation.from_euler('z', q[:, axis:axis+1]).as_matrix()
        transform = transform @ origin @ joint
    flange = np.eye(4)
    flange[2, 3] = .107
    return (transform @ flange).reshape(*shape, 4, 4)


def target_pose(joints):
    """Absolute target XYZ metres / SO(3) rotation-vector radians."""
    transform = fk(joints)
    return np.concatenate((transform[..., :3, 3], Rotation.from_matrix(
        transform[..., :3, :3].reshape(-1, 3, 3)).as_rotvec().reshape(*transform.shape[:-2], 3)), axis=-1)


def verify(source):
    """Check EVERY measured pose independently of targets, without fitting.

    Thresholds are a consistency gate, not an accuracy claim for the real robot.
    Outliers are reported, never removed, relabelled or silently repaired.
    """
    import pyarrow.parquet as pq
    parts, episodes = [], set()
    for path in sorted((Path(source) / 'data').rglob('*.parquet')):
        keys = ['observation.states.joint_state', 'observation.states.ee_state',
                'source.action.joint_position', 'episode_index', 'frame_index']
        data = pq.read_table(path, columns=keys).to_pydict()
        q = np.asarray(data[keys[0]], dtype=np.float64)
        pose = np.asarray(data[keys[1]], dtype=np.float64)
        goal = np.asarray(data[keys[2]], dtype=np.float64)
        if pose.shape != (len(q), 6) or not np.isfinite(pose).all():
            raise ValueError(f'Invalid recorded EEF poses: {path}')
        actual = fk(q)
        # Also validate every target, without using targets to validate FK.
        fk(goal)
        position = np.linalg.norm(actual[:, :3, 3] - pose[:, :3], axis=1)
        rotation = np.rad2deg(Rotation.from_matrix(actual[:, :3, :3] @
            Rotation.from_rotvec(pose[:, 3:]).as_matrix().transpose(0, 2, 1)).magnitude())
        ep, frame = np.asarray(data['episode_index']), np.asarray(data['frame_index'])
        episodes.update(map(int, ep))
        parts.append((ep, frame, position, rotation, q))
    if not parts:
        raise ValueError('No completed source parquet files for FK validation')
    ep, frame, position, rotation, q = (np.concatenate([p[i] for p in parts]) for i in range(5))
    outlier = (position > POSITION_TOLERANCE_M) | (rotation > ROTATION_TOLERANCE_DEG)
    def stats(values):
        return dict(zip(('median', 'p95', 'p99', 'max'), map(float, np.quantile(values, [.5, .95, .99, 1])), strict=True))
    report = dict(schema='franka_target_pose_validation/v1', model=MODEL,
        frames=len(q), episodes=len(episodes), no_transform_fitted=True,
        frame_convention='base_to_link8', tool_offset='identity; no hand/TCP offset added',
        thresholds=dict(position_m=POSITION_TOLERANCE_M, rotation_deg=ROTATION_TOLERANCE_DEG),
        position_error_m=stats(position), rotation_error_deg=stats(rotation),
        inconsistent_frames=int(outlier.sum()), consistent_fraction=float((~outlier).mean()),
        joint_excursion_radians=np.ptp(q, axis=0).tolist(),
        per_episode=[dict(episode_id=episode, frames=int((ep == episode).sum()),
            inconsistent_frames=int(outlier[ep == episode].sum())) for episode in sorted(episodes)],
        status='VERIFIED' if not outlier.any() else 'REVIEW_REQUIRED',
        training_ready=not bool(outlier.any()),
        measured_eef_unchanged=True, targets_derived_from='recorded_absolute_joint_position7',
        delta_convention='first_target_minus_current_measured_pose_then_consecutive_targets_base_frame_SO3',
        gripper='recorded absolute, unchanged',
        caveat='Nominal FK-derived targets, not a recorded Cartesian command or achieved future pose.')
    if report['consistent_fraction'] < .995:
        report.update(status='FRAME_MISMATCH', training_ready=False)
    return report, dict(episode_id=ep, frame_index=frame, position_error_m=position,
                        rotation_error_deg=rotation, inconsistent=outlier)


def require_training_ready(dataset):
    import json
    path = Path(dataset) / 'fk_validation.json'
    if path.is_file() and not json.loads(path.read_text()).get('training_ready', False):
        raise ValueError(f'FK-derived view needs source EEF/joint consistency review before training: {path}')
