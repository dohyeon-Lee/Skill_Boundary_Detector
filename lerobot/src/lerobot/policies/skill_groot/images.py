"""Checkpoint-native image pixels and the corresponding affine UV geometry."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch

DEFAULT_PROCESSING = dict(use_albumentations=True, shortest_image_edge=256,
                          crop_fraction=.95, image_target_size=[256, 256],
                          image_crop_size=[230, 230], letter_box_transform=False)


def processor_settings(base_path):
    path = Path(base_path) / "processor_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"GR00T native image processor assets missing: {path}")
    saved = json.loads(path.read_text())["processor_kwargs"]
    result = {key: saved.get(key, default) for key, default in DEFAULT_PROCESSING.items()}
    if not result["use_albumentations"]:
        raise ValueError("This GR00T SkillVLA contract requires the checkpoint's albumentations image path")
    return result


def transform_image(frame, settings, position):
    """Match pinned native cv2 INTER_AREA pixels, recording pixel-center affine."""
    original_h, original_w = frame.shape[:2]
    # Pixel coordinates: new_pixel = old_pixel * scale + offset.
    scale, offset = np.ones(2), np.zeros(2)
    if settings["letter_box_transform"]:
        edge = max(original_h, original_w)
        top, left = (edge - original_h) // 2, (edge - original_w) // 2
        frame = cv2.copyMakeBorder(frame, top, edge-original_h-top, left, edge-original_w-left,
                                   cv2.BORDER_CONSTANT, value=0)
        offset += (left, top)
    target = settings["image_target_size"]
    if target is None:
        return frame, scale, offset
    edge = settings["shortest_image_edge"] or target[0]

    def resize(frame):
        nonlocal scale, offset
        h, w = frame.shape[:2]
        if min(h, w) == edge:
            return frame
        ratio = edge / float(min(h, w))
        new_h, new_w = max(1, round(h * ratio)), max(1, round(w * ratio))
        factor = np.array([new_w / w, new_h / h])
        scale *= factor
        offset = (offset + .5) * factor - .5
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    frame = resize(frame)
    fraction = settings["crop_fraction"]
    if fraction is None and settings["image_crop_size"] is not None:
        fraction = settings["image_crop_size"][0] / float(target[0])
    if fraction is not None and 0 < fraction < 1:
        h, w = frame.shape[:2]
        crop_h, crop_w = max(1, int(h * fraction)), max(1, int(w * fraction))
        if position is None:
            top, left = (h - crop_h) // 2, (w - crop_w) // 2
        else:
            y, x = position
            top, left = round((h - crop_h) * y), round((w - crop_w) * x)
        frame = frame[top:top+crop_h, left:left+crop_w]
        offset -= (left, top)
    frame = resize(frame)
    # Convert pixel affine to centered UV with the same half-pixel convention
    # as the native resize and pi0.5 Predictor's crop geometry.
    original = np.array([original_w - 1, original_h - 1])
    final = np.array([frame.shape[1] - 1, frame.shape[0] - 1])
    uv_scale = original * scale / final
    uv_bias = (original * scale + 2 * offset) / final - 1
    return frame, uv_scale, uv_bias


def native_crop_cameras(images, training, settings):
    # Native samples once per sample and reuses the relative position across
    # all views/time. Float->[0,255] conversion truncates, just like native.
    batch = images[0].shape[0]
    positions = [(random.random(), random.random()) if training and torch.is_grad_enabled()
                 else None for _ in range(batch)]
    cropped, scales, biases = [], [], []
    for image in images:
        device = image.device
        pixels = image.detach().cpu()
        if pixels.is_floating_point():
            pixels = (pixels.clamp(0, 1) * 255).to(torch.uint8)
        pixels = pixels.permute(0, 2, 3, 1).contiguous().numpy()
        frames, affine_a, affine_b = [], [], []
        for frame, position in zip(pixels, positions, strict=True):
            frame, a, b = transform_image(frame, settings, position)
            frames.append(torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1))
            affine_a.append(a)
            affine_b.append(b)
        cropped.append(torch.stack(frames).to(device=device, dtype=torch.float32).div_(255))
        scales.append(torch.tensor(np.stack(affine_a), device=device, dtype=torch.float32))
        biases.append(torch.tensor(np.stack(affine_b), device=device, dtype=torch.float32))
    return cropped, scales, biases
