"""Calibrated real-camera targets, using the recorded link8 -> TCP convention.

Input pose6 has rotation-vector radians, already converted from source Euler xyz.
Camera matrices are rectified-camera -> robot-base, for the stored video size.
"""
import numpy as np
from scipy.spatial.transform import Rotation

GEOMETRY_VERSION = 'droid_rectified_tcp_v2'


def letterbox_matrix(height, width, size):
    ratio = max(width / size, height / size)
    h, w = int(height / ratio), int(width / ratio)
    sx, sy = w / width, h / height
    return np.array([[sx, 0., (size-w)//2 + (sx-1)/2],
                     [0., sy, (size-h)//2 + (sy-1)/2], [0., 0., 1.]])


def project_native_points(xyz, matrix, *, height, width, size):
    """Native unmirrored 3x4 camera -> edge-normalized letterbox UV + masks."""
    points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    projected = np.c_[points, np.ones(len(points))] @ np.asarray(matrix).T
    front = np.isfinite(projected).all(1) & (projected[:,2] > 1e-5)
    pixels = projected[:,:2] / np.where(front, projected[:,2], 1.)[:,None]
    valid = (front & (pixels[:,0]>=0) & (pixels[:,0]<width)
             & (pixels[:,1]>=0) & (pixels[:,1]<height))
    mapped = np.c_[pixels,np.ones(len(pixels))] @ letterbox_matrix(height,width,size).T
    uv = 2*(mapped[:,:2]+.5)/size-1
    uv = np.clip(np.nan_to_num(uv),-1,1).astype(np.float32)
    return uv, valid, pixels.astype(np.float32)


def legacy_focus_matrix(matrix, *, height, width, size):
    """Encode edge-normalized input UV in the historical mirrored 4x4 API.

    Correct native visibility must still come from project_native_points.
    This keeps existing XYZ->UV noise/terminator callers numerically consistent.
    """
    scaled = letterbox_matrix(height,width,size)
    edge = np.array([[(size-1)/size,0,(size-1)/(2*size)],
                     [0,(size-1)/size,(size-1)/(2*size)],[0,0,1.]])
    mirror = np.array([[-1.,0,size-1],[0,1.,0],[0,0,1.]])
    result = np.eye(4)
    result[:3] = mirror @ edge @ scaled @ matrix
    return result


def rectified_patch_labels(batch, target, *, grid, size, repeat=1):
    """Torch equivalent of patch_target, with per-observation DROID calibration.

    Explicit metadata only: old LIBERO/ABC/legacy DROID batches never enter it.
    Projection matrices act on base-frame TCP XYZ, not joint proprio.
    """
    import torch
    device = target.device
    matrix = batch['skill_wrist_camera_matrix'].to(device=device,dtype=torch.float32)
    if matrix.ndim==2 and matrix.shape[-1]==12:
        matrix=matrix.reshape(-1,3,4)
    hw = batch['skill_patch_image_hw'].to(device=device,dtype=torch.float32)
    current = batch['skill_patch_current_xyz'].to(device=device,dtype=torch.float32)
    if repeat > 1:
        matrix,hw,current = (x.repeat_interleave(repeat,dim=0) for x in (matrix,hw,current))
    if matrix.shape != (len(target),3,4) or hw.shape != (len(target),2) or current.shape != (len(target),3):
        raise ValueError('Calibrated wrist camera/current TCP batch shapes do not match targets')
    target = target.float()
    def pixels(xyz):
        homogeneous = torch.cat((xyz,torch.ones_like(xyz[:,:1])),dim=-1)
        projected = torch.bmm(matrix,homogeneous.unsqueeze(-1)).squeeze(-1)
        front = torch.isfinite(projected).all(-1) & (projected[:,2]>1e-5)
        native = projected[:,:2] / torch.where(front,projected[:,2],torch.ones_like(projected[:,2]))[:,None]
        valid = (front & (native>=0).all(-1) & (native[:,0]<hw[:,1]) & (native[:,1]<hw[:,0]))
        ratio = hw.max(-1).values/size
        resized = torch.floor(hw/ratio[:,None])
        scale = resized/hw
        pad = torch.floor((size-resized)/2)
        pixel = (native+.5)*scale.flip(-1)-.5+pad.flip(-1)
        xy = torch.floor((pixel+.5)/size*grid).long()
        cell = xy[:,1]*grid+xy[:,0]
        return pixel,cell,valid
    pixel,cell,valid = pixels(target)
    _,current_cell,current_valid = pixels(current)
    valid = valid & ~(current_valid & (cell==current_cell))
    return torch.where(valid,cell,torch.full_like(cell,-1)),pixel,valid


def tcp_pose(pose, offset):
    pose = np.asarray(pose, dtype=np.float64)
    offset = np.asarray(offset, dtype=np.float64)
    if pose.ndim != 2 or pose.shape[1] != 6 or offset.shape != (3,):
        raise ValueError('Expected pose [frames,6] and TCP offset [3]')
    if not np.isfinite(pose).all() or not np.isfinite(offset).all():
        raise ValueError('Nonfinite EEF pose or TCP offset')
    result = pose.copy()
    result[:, :3] += Rotation.from_rotvec(pose[:, 3:6]).apply(np.tile(offset, (len(pose), 1)))
    return result


def project(xyz, intrinsic, camera_to_base):
    point = np.linalg.solve(camera_to_base, np.r_[np.asarray(xyz, dtype=np.float64), 1.])[:3]
    if not np.isfinite(point).all() or point[2] <= 1e-5:
        return None
    uvw = intrinsic @ point
    return (uvw[:2] / uvw[2]).tolist()


def letterbox(pixel, height, width, size):
    """Pixel-center mapping of interpolate(align_corners=False), then zero pad."""
    if pixel is None:
        return None
    ratio = max(width / size, height / size)
    new_height, new_width = int(height / ratio), int(width / ratio)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    return [float((pixel[0] + .5) * new_width / width - .5 + left),
            float((pixel[1] + .5) * new_height / height - .5 + top)]


def patch_target(goal_xyz, current_xyz, intrinsic, camera_to_base, *, height, width, size, grid, exclude_self=False):
    if size % grid:
        raise ValueError('Image size must be divisible by the patch grid')
    native = project(goal_xyz, intrinsic, camera_to_base)
    pixel = letterbox(native, height, width, size)
    current_native = project(current_xyz, intrinsic, camera_to_base)
    current_pixel = letterbox(current_native, height, width, size)
    def inside(p):
        return p is not None and 0 <= p[0] < width and 0 <= p[1] < height
    def cell(p):
        # Image edges are at -0.5 and size-0.5 in pixel-center coordinates.
        col, row = np.floor((np.asarray(p) + .5) / size * grid).astype(int)
        return int(row * grid + col) if 0 <= col < grid and 0 <= row < grid else -1
    valid = inside(native)
    label = cell(pixel) if valid else -1
    current_visible = inside(current_native)
    self_masked = bool(exclude_self and valid and current_visible and label == cell(current_pixel))
    valid = bool(valid and label >= 0 and not self_masked)
    # Edge-normalized UV makes model floor((uv+1)/2*grid) and physical
    # patch bins exactly agree, including pixel centers at a patch boundary.
    uv = ((np.asarray(pixel) + .5) / size * 2 - 1).tolist() if pixel is not None else None
    return dict(native_pixel=native, input_pixel=pixel, uv=uv,
                patch_cell=label if valid else -1, patch_valid=valid,
                current_native_pixel=current_native, current_input_pixel=current_pixel,
                current_visible=current_visible, goal_visible=inside(native), self_masked=self_masked)
