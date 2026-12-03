"""CALVIN's native PyBullet camera conventions, without image flips/crops.

Fixed-camera extrinsics come from the exact downloaded collection config.
Wrist intrinsics are fixed, but wrist extrinsics require the same-frame
gripper_cam link pose (not the future skill endpoint's camera pose).
"""
import numpy as np


def intrinsics(camera):
    f = 1 / np.tan(np.deg2rad(camera['fov']) / 2)
    w, h = camera['width'], camera['height']
    return np.array([[w * f / (2 * camera['aspect']), 0, w / 2],
                     [0, h * f / 2, h / 2], [0, 0, 1]], dtype=np.float64)


def look_at_world_to_camera(camera):
    eye = np.asarray(camera['look_from'], dtype=np.float64)
    forward = np.asarray(camera['look_at']) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(camera['up_vector']))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    # CV camera axes: right, down, forward; image origin is upper-left.
    rotation = np.stack([right, -up, forward])
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = -rotation @ eye
    return result


def project_world(xyz, k, world_to_camera):
    xyz = np.asarray(xyz, dtype=np.float64)
    camera = xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    homogeneous = camera @ np.asarray(k).T
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = homogeneous[..., :2] / homogeneous[..., 2:3]
    return uv, camera[..., 2] > 0
