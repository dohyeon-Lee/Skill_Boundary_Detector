"""CPU-only display of saved UV/XYZ and the *actual* VSA auxiliary patch labels.

No policy weights, FSQ inference, dataset changes, or Slurm submission. Calibrated
XYZ projections are explicitly separate from the labels currently used to train.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'lerobot/src/lerobot').is_dir())
CONFIGS = ROOT / 'lerobot/skillVLA/droid/configs'
EVAL = Path(__file__).resolve().parents[1]
CAMERAS = {'external': ('exterior_1', 'observation.images.image'),
           'wrist': ('wrist', 'observation.images.wrist_image')}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def settings(path):
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    count = cfg.get('n_episodes', 3)
    if type(count) is not int or count < 0:
        raise ValueError('n_episodes must be a nonnegative integer; 0 selects all')
    episode = cfg.get('episode_id')
    if episode is not None and (type(episode) is not int or episode < 0):
        raise ValueError('episode_id must be a nonnegative converted episode ID')
    if cfg.get('ft_common_config') or cfg.get('dataset_build'):
        if cfg.get('dataset_build'):
            build=Path(cfg['dataset_build'])
            if not build.is_absolute():
                build=Path(path).resolve().parent/build
            dataset=build/'skillvla'
        else:
            common=Path(cfg['ft_common_config'])
            if not common.is_absolute():
                common=Path(path).resolve().parent/common
            loader=runpy.run_path(str(CONFIGS/'train_skills/src/train_skills_config.py'))
            helper=runpy.run_path(str(CONFIGS/'train_skillVLA/FT/src/data.py'))
            dataset=Path(helper['plan'](loader['load_config'](common))['output'])/'skillvla'
        # Preview data directly, without selecting an FT freeze variant or
        # requiring still-pending VSA100k weights. No policy is constructed.
        info=json.loads((dataset/'meta/info.json').read_text())
        stats=json.loads((dataset/'meta/stats.json').read_text())
        spatial=stats[info['skill_spatial_state_key']]
        resolved=dict(dino_image_size=info['skill_target_image_size'],
            chunk_end_state_q01=json.dumps(spatial['q01']),chunk_end_state_q99=json.dumps(spatial['q99']),
            architecture_label='saved DROID FT TCP150 targets')
    else:
        resolver = runpy.run_path(str(ROOT / 'lerobot/skillVLA/libero/configs/train_skillVLA/PT/src/stage1_train_config.py'))
        training_yaml = CONFIGS / 'train_skillVLA/PT/VSA/vsa_train_config.yaml'
        training = resolver['load_stage1_component_config'](training_yaml)
        name = cfg.get('dataset_run', '')
        if name:
            if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
                raise ValueError('dataset_run must be a single existing build folder name')
            training['dataset']['run'] = name
        resolved = resolver['build_launch_settings'](training, training_yaml)
        dataset = Path(resolved['skillvla_dataset_dir'])
    run = dataset.parent
    for filename in ('skill_focus_uv.npz', 'skill_latents.npz', 'build_verified.json'):
        if not (run / filename).is_file():
            raise FileNotFoundError(run / filename)
    if not json.loads((run / 'build_verified.json').read_text()).get('verified'):
        raise ValueError('Build is not marked verified')
    info = json.loads((dataset / 'meta/info.json').read_text())
    from transformers.models.auto import CONFIG_MAPPING
    from lerobot.policies.skill_expert.configuration_skill_expert import SkillExpertConfig
    size = int(resolved['dino_image_size'])
    patch = CONFIG_MAPPING['paligemma']().vision_config.patch_size
    return dict(run=run, dataset=dataset, info=info, count=count, episode=episode, size=size, grid=size // patch,
                sigma=float(SkillExpertConfig.__dataclass_fields__['wrist_patch_align_target_sigma'].default),
                q01=np.asarray(json.loads(resolved['chunk_end_state_q01']))[:3],
                q99=np.asarray(json.loads(resolved['chunk_end_state_q99']))[:3],
                architecture=resolved['architecture_label'])


def calibrated_projection(xyz, intrinsic, camera_to_base):
    point = np.linalg.solve(camera_to_base, np.r_[np.asarray(xyz, dtype=np.float64), 1.])[:3]
    if not np.isfinite(point).all() or point[2] <= 1e-8:
        return None
    projected = intrinsic @ point
    return (projected[:2] / projected[2]).tolist()


def letterbox_pixel(pixel, height, width, size):
    if pixel is None:
        return None
    # Same dimensions, rounding and centering as resize_with_pad_torch.
    ratio = max(width / size, height / size)
    new_height, new_width = int(height / ratio), int(width / ratio)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    return [float(pixel[0] * new_width / width + left), float(pixel[1] * new_height / height + top)]


def per_frame(matrix, frame, length):
    if matrix.shape == (4, 4):
        return matrix
    if matrix.shape != (length, 4, 4):
        raise ValueError(f'Camera poses must be static 4x4 or one per converted frame: {matrix.shape}/{length}')
    return matrix[frame]


def video_source(dataset, info, episode, key):
    prefix = 'videos/' + key
    path = dataset / info['video_path'].format(video_key=key, episode_index=int(episode['episode_index']),
        chunk_index=int(episode[prefix + '/chunk_index']), file_index=int(episode[prefix + '/file_index']))
    offset = float(episode[prefix + '/from_timestamp']) * float(info['fps'])
    if abs(offset - round(offset)) > .05:
        raise ValueError(f'Unaligned v3 video offset: {path}: {offset}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path, int(round(offset))


def collect(plan):
    import pyarrow.parquet as pq
    from datasets import Dataset
    from lerobot.policies.skillVLA.dataset_skillVLA import _FocusUVStore
    from lerobot.policies.skill_expert.wrist_patch_target import camera_for_batch, patch_labels, soft_targets
    from lerobot.policies.skillVLA.processor_skillVLA import SkillVLAPreserveRawStateProcessorStep
    from lerobot.types import TransitionKey
    from lerobot.policies.skillVLA.calibrated_targets import (
        GEOMETRY_VERSION, rectified_patch_labels, letterbox as calibrated_letterbox, letterbox_matrix,
    )

    run, dataset, info = plan['run'], plan['dataset'], plan['info']
    calibrated = info.get('skill_patch_geometry') == GEOMETRY_VERSION
    focus = _FocusUVStore(run / 'skill_focus_uv.npz')
    metadata = {}
    columns = None
    for path in sorted((dataset / 'meta/episodes').rglob('*.parquet')):
        if columns is None:
            columns = [key for key in pq.read_schema(path).names if key in (
                'episode_index', 'length', 'tasks', 'data/chunk_index', 'data/file_index') or key.startswith('videos/')]
        for row in pq.read_table(path, columns=columns).to_pylist():
            metadata[int(row['episode_index'])] = row
    episodes = sorted(focus.by_ep)
    if plan.get('episode') is not None:
        if plan['episode'] not in episodes:
            raise ValueError(f'Episode {plan["episode"]} is not in the selected build')
        episodes = [plan['episode']]
    elif plan['count']:
        if plan['count'] > len(episodes):
            raise ValueError(f'Requested {plan["count"]} episodes but build contains only {len(episodes)}')
        episodes = episodes[:plan['count']]
    arrays, local_meta, inputs = {}, {}, {run / 'skill_focus_uv.npz', run / 'skill_latents.npz',
                                        dataset / 'meta/info.json', dataset / 'meta/stats.json'}
    offset = 0
    cache = {}
    for ep in episodes:
        meta = metadata[ep]
        path = dataset / info['data_path'].format(chunk_index=meta['data/chunk_index'], file_index=meta['data/file_index'])
        inputs.add(path)
        if path not in cache:
            cache[path] = pq.read_table(path, columns=['episode_index', 'frame_index', 'observation.state',
                                                     'observation.states.ee_state', 'skill_initial_frame',
                                                     'skill_length_sequence', 'skill_sequence_len'])
        table = cache[path]
        selected = np.asarray(table['episode_index'].to_pylist()).reshape(-1) == ep
        states = np.asarray(table['observation.states.ee_state'].to_pylist(), np.float32)[selected]
        joints = np.asarray(table['observation.state'].to_pylist(), np.float32)[selected]
        indices = np.flatnonzero(selected)
        if len(states) != meta['length'] or not np.array_equal(
                np.asarray(table['frame_index'].to_pylist()).reshape(-1)[selected], np.arange(len(states))):
            raise ValueError(f'Episode {ep}: incomplete or unordered data rows')
        first = table.slice(int(indices[0]), 1).to_pylist()[0]
        starts, lengths = np.asarray(first['skill_initial_frame']).ravel(), np.asarray(first['skill_length_sequence']).ravel()
        n = int(np.asarray(first['skill_sequence_len']).item()) - 1
        rows = focus.by_ep[ep]
        if n != len(rows) or not np.array_equal(starts[:n], focus.frame_start[rows]) or not np.array_equal(
                starts[:n] + lengths[:n], focus.frame_end[rows]):
            raise ValueError(f'Episode {ep}: training parquet and UV boundaries differ')
        arrays[ep] = (states, joints)
        local_meta[ep] = dict(length=len(states), dataset_from_index=offset)
        offset += len(states)
    # Reuse the exact canonical endpoint cache from the training loader without
    # decoding images, sampling jitter, or constructing a policy.
    facade = SimpleNamespace(episodes=episodes, meta=SimpleNamespace(info=info, episodes=local_meta),
        reader=SimpleNamespace(_absolute_to_relative_idx=None), hf_dataset=Dataset.from_dict({
            info.get('skill_spatial_state_key', 'observation.state'): np.concatenate([arrays[ep][0] for ep in episodes])}))
    focus.cache_end_state(facade)
    records, requests = [], defaultdict(set)
    for ep in episodes:
        meta, (states, joints) = metadata[ep], arrays[ep]
        calibration_path = dataset / f'meta/droid/episodes/{ep:06d}.npz'
        inputs.add(calibration_path)
        with np.load(calibration_path, allow_pickle=False) as calibration:
            cameras = {key: calibration[key] for key in calibration.files}
        length = len(states)
        source = {name: video_source(dataset, info, meta, key) for name, (_, key) in CAMERAS.items()}
        skills = []
        for flat in focus.by_ep[ep]:
            start, end, rank = (int(a[flat]) for a in (focus.frame_start, focus.frame_end, focus.skill_index))
            if not 0 <= start < end <= length:
                raise ValueError(f'Episode {ep}: invalid boundary [{start}, {end})')
            target_frame = min(end, length - 1)
            uv, _, visible, clipped = focus.target(ep, rank, start)
            target, xyz_valid = focus.target_state(ep, rank, start)
            # PreserveRawState is precisely the processor called before the
            # training wrist loss: currently it reads joint proprio in DROID.
            raw = SkillVLAPreserveRawStateProcessorStep()({
                TransitionKey.OBSERVATION: {'observation.state': torch.from_numpy(joints[start:start+1])}})
            raw_pose = raw[TransitionKey.COMPLEMENTARY_DATA]['skill_decoder_state']
            camera = camera_for_batch({'observation.wrist_camera_mirror_x': torch.tensor([info.get('wrist_camera_mirror_x', True)])})
            if calibrated:
                shape = info['features'][CAMERAS['wrist'][1]]['shape']
                h,w = shape[:2] if shape[-1]==3 else shape[-2:]
                matrix = cameras['wrist.intrinsics'] @ np.linalg.inv(per_frame(cameras['wrist.camera_to_base'],start,length))[:3]
                label,pixel,valid = rectified_patch_labels(dict(
                    skill_wrist_camera_matrix=torch.tensor(matrix[None],dtype=torch.float32),
                    skill_patch_image_hw=torch.tensor([[h,w]],dtype=torch.float32),
                    skill_patch_current_xyz=torch.from_numpy(states[start:start+1,:3])),
                    torch.from_numpy(target[None,:3]),grid=plan['grid'],size=plan['size'])
            else:
                label, pixel, valid = patch_labels(raw_pose[:, :3], raw_pose[:, 3:6],
                    torch.from_numpy(target[None, :3]), camera, grid=plan['grid'], height=plan['size'], width=plan['size'])
            xy = torch.floor((torch.from_numpy(uv) + 1.) * .5 * plan['grid']).long().clamp(0, plan['grid'] - 1)
            cell = int(xy[1] * plan['grid'] + xy[0])
            normalized = 2 * (target[:3] - plan['q01']) / np.maximum(plan['q99'] - plan['q01'], 1e-6) - 1
            skill = dict(skill_index=rank, frame_start=start, frame_end=end, target_frame=target_frame,
                         xyz=target[:3].tolist(), xyz_normalized=normalized.tolist(), xyz_valid=xyz_valid,
                         uv=uv.tolist(), uv_visible=bool(visible), uv_clipped=bool(clipped), cameras={})
            for name, (calib_name, key) in CAMERAS.items():
                shape = info['features'][key]['shape']
                height, width = shape[:2] if shape[-1] == 3 else shape[-2:]
                intrinsic = cameras[calib_name + '.intrinsics']
                pose = per_frame(cameras[calib_name + '.camera_to_base'], start, length)
                truth = calibrated_projection(target[:3], intrinsic, pose)
                at_end = calibrated_projection(target[:3], intrinsic,
                    per_frame(cameras[calib_name + '.camera_to_base'], target_frame, length))
                if name == 'external':
                    actual = (((uv+1.)*.5*plan['size']-.5) if calibrated else
                        ((uv + 1.) * .5 * (plan['size'] - 1))).tolist()
                    actual_cell, usable = cell, bool(xyz_valid and (visible or not calibrated) and np.isfinite(uv).all() and (np.abs(uv) <= 1).all())
                    native_saved = ((uv + 1.) * .5 * np.array([width - 1, height - 1])).tolist()
                    expected = np.clip(truth, [0, 0], [width-1, height-1]) if truth is not None else None
                    saved_error = float(np.max(np.abs(np.asarray(native_saved) - expected))) if expected is not None else None
                    if calibrated:
                        native_saved = (np.linalg.inv(letterbox_matrix(height,width,plan['size'])) @ np.r_[actual,1.])[:2].tolist()
                        expected_input = calibrated_letterbox(truth,height,width,plan['size'])
                        expected_input = np.clip(expected_input,-.5,plan['size']-.5) if expected_input is not None else None
                        saved_error = float(np.max(np.abs(np.asarray(actual)-expected_input))) if expected_input is not None else None
                else:
                    actual, actual_cell, usable = pixel[0].tolist(), int(label[0]), bool(valid[0])
                    native_saved, saved_error = None, None
                distribution = soft_targets(torch.tensor([actual_cell]), grid=plan['grid'], sigma=plan['sigma'])[0].tolist() if usable else []
                video, video_offset = source[name]
                requests[video].update((video_offset + start, video_offset + target_frame))
                skill['cameras'][name] = dict(width=width, height=height, video=str(video),
                    start_video_frame=video_offset + start, end_video_frame=video_offset + target_frame,
                    physical_pixel=truth, physical_input_pixel=letterbox_pixel(truth, height, width, plan['size']),
                    physical_in_view=bool(truth is not None and 0 <= truth[0] < width and 0 <= truth[1] < height),
                    end_pixel=at_end, actual_patch_pixel=actual, actual_patch_cell=actual_cell,
                    patch_valid=usable, soft_target=distribution, saved_uv_pixel=native_saved,
                    saved_uv_calibration_error_px=saved_error)
            skills.append(skill)
        data_path = dataset / info['data_path'].format(chunk_index=meta['data/chunk_index'], file_index=meta['data/file_index'])
        records.append(dict(episode_id=ep, task=meta['tasks'], length=length, skills=skills,
                            data_path=str(data_path), calibration_path=str(calibration_path)))
    return records, requests, {str(path): sha(path) for path in sorted(inputs)}


def decode(requests, output, size):
    import av
    from PIL import Image
    from lerobot.policies.pi05.modeling_pi05 import resize_with_pad_torch
    directory = output / 'images'
    directory.mkdir(exist_ok=True)
    images = {}
    for path, wanted in requests.items():
        identity = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]
        found = set()
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 2
            for index, frame in enumerate(container.decode(stream)):
                if index > max(wanted):
                    break
                if index not in wanted:
                    continue
                image = frame.to_image().convert('RGB')
                native = directory / f'{identity}_{index:07d}.jpg'
                image.save(native, quality=94)
                tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None].float() / 255
                resized = resize_with_pad_torch(tensor, size, size)[0].permute(1, 2, 0).clamp(0, 1)
                training = native.with_name(native.stem + '_input.jpg')
                Image.fromarray((resized.numpy() * 255).round().astype(np.uint8)).save(training, quality=94)
                images[(str(path), index)] = dict(native=native.relative_to(output).as_posix(),
                                                training=training.relative_to(output).as_posix())
                found.add(index)
        if found != wanted:
            raise ValueError(f'Video missing selected frames: {path}: {sorted(wanted-found)[:8]}')
        print(f'Decoded {len(found)} still frames: {path.parent.parent.name}/{path.name}', flush=True)
    return images


def dot(pixel, size, color, label):
    if pixel is None or not np.isfinite(pixel).all() or not 0 <= pixel[0] < size or not 0 <= pixel[1] < size:
        return ''
    x, y = pixel
    return (f'<g class="{label}"><circle cx="{x:.3f}" cy="{y:.3f}" r="4" fill="none" stroke="#000" stroke-width="3"/>'
            f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3.5" fill="none" stroke="{color}" stroke-width="1.6"/>'
            f'<path d="M{x-6},{y}h12 M{x},{y-6}v12" stroke="{color}" stroke-width="1"/></g>')


def render(plan, records, images, summary):
    esc = html.escape
    parts = ['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DROID · UV / visual auxiliary targets</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#25342f;font:15px/1.6 system-ui}main{max-width:1220px;margin:auto;padding:26px}h1{font-size:28px;margin:0}h2{font-size:20px;margin:0}p{margin:8px 0}.muted{color:#63756e}.notice{background:#fff2df;border-left:4px solid #ce8536;padding:16px;border-radius:7px;margin:18px 0}.toolbar{position:sticky;top:0;background:#f3f6f5f5;padding:12px 0;z-index:3;display:flex;gap:18px;align-items:center;flex-wrap:wrap}select,button{padding:8px 12px;background:white;border:1px solid #cad6cf;border-radius:8px;font:inherit}.card{margin:18px 0;background:white;padding:20px;border:1px solid #dce4de;border-radius:16px}.cols{display:grid;grid-template-columns:1fr 1fr;gap:20px}figure{margin:0;min-width:0}svg{width:100%;max-height:440px;background:#0b0c0d;border-radius:10px;display:block}.meta{background:#f5f8f6;padding:10px;margin-top:10px;border-radius:8px;font-size:13px;overflow-wrap:anywhere}.badge{display:inline-block;padding:2px 8px;background:#e9f1ed;border-radius:6px;margin:4px}.bad{background:#fff0dc;color:#8c530f}.numbers{font-family:ui-monospace,monospace}.originals img{width:100%;border-radius:8px}details{margin-top:14px}summary{cursor:pointer}.hidden{display:none!important}.footer{font-size:12px;overflow-wrap:anywhere}.legend{display:flex;gap:18px;flex-wrap:wrap}@media(max-width:650px){main{padding:12px}.cols{grid-template-columns:1fr}.card{padding:12px}}
</style><main><h1>UV · Patch · XYZ 타깃 확인</h1>''',
        f'<p class="muted">{len(records)} episodes · {summary["skills"]} skills · 모델 추론 없이 CPU로 생성</p>',
        '<div class="notice"><b>현재 학습 경로에서 확인된 차이</b><br>Wrist patch는 LIBERO 기본 카메라 보정값과 현재 joint proprio의 앞 6개 값을 EEF pose처럼 사용합니다. 아래 보라색은 그 실제 학습 라벨이며, 청록색은 DROID 보정값으로 투영한 종료 XYZ입니다. External 저장 UV는 원본 영상 좌표이고 학습 입력은 224 레터박스입니다. 학습 라벨을 올바른 투영으로 몰래 대체하지 않았습니다. 실행 중인 학습은 변경하지 않았습니다.</div>',
        '<p>스킬 구간은 [start, end). 종료 XYZ는 <b>min(end, 에피소드 마지막 프레임)</b>이며 jitter 없는 정규 스킬 시작점에서 확인합니다. XYZ 숫자는 로봇 base 좌표계의 미터 단위입니다.</p>',
        '<div class="legend"><span style="color:#b47816">◎ 주황: VLM 입력 UV (external)</span><span style="color:#9b45b5">▧ 보라: 실제 vis aux patch / soft target</span><span style="color:#007f83">＋ 청록: 종료 XYZ의 보정 기반 투영</span></div>',
        '<div class="toolbar"><label>Episode <select id="episode">' + ''.join(f'<option value="{ep["episode_id"]}">{ep["episode_id"]}</option>' for ep in records) +
        '</select></label><button id="prev">이전</button><button id="next">다음</button><label><input id="patch" type="checkbox" checked> patch</label><label><input id="uv" type="checkbox" checked> UV</label><label><input id="xyz" type="checkbox" checked> XYZ 투영</label><label><input id="only-visible" type="checkbox"> Wrist에서 종료점이 보이는 스킬만</label></div><div id="view"></div>']
    size, grid = plan['size'], plan['grid']
    for ep in records:
        parts.append(f'<template id="ep-{ep["episode_id"]}"><h2>Episode {ep["episode_id"]} · {len(ep["skills"])} skills</h2>')
        for skill in ep['skills']:
            parts.append(f'<article class="card" data-wrist-visible="{str(skill["cameras"]["wrist"]["physical_in_view"]).lower()}"><h2>Skill {skill["skill_index"]} <span class="badge">{skill["frame_start"]} → {skill["frame_end"]}</span></h2>'
                         f'<p class="numbers">XYZ target: {esc(str([round(x, 4) for x in skill["xyz"]]))} m · normalized: '
                         f'{esc(str([round(x, 3) for x in skill["xyz_normalized"]]))}</p><div class="cols">')
            for name, title in [('external', 'External'), ('wrist', 'Wrist')]:
                cam = skill['cameras'][name]
                image = images[(cam['video'], cam['start_video_frame'])]['training']
                parts.append(f'<figure><h3>{title} · 스킬 시작 frame {skill["frame_start"]}</h3><svg viewBox="0 0 {size} {size}" role="img" aria-label="{title} targets"><image href="{esc(image)}" width="{size}" height="{size}"/>')
                if cam['soft_target']:
                    peak = max(cam['soft_target'])
                    for index, probability in enumerate(cam['soft_target']):
                        opacity = probability / peak * .5
                        if opacity > .015:
                            x, y, side = (index % grid) * size / grid, (index // grid) * size / grid, size / grid
                            parts.append(f'<rect class="patch" x="{x}" y="{y}" width="{side}" height="{side}" fill="#b34bce" fill-opacity="{opacity:.3f}"/>')
                    index = cam['actual_patch_cell']; x, y, side = index % grid * size / grid, index // grid * size / grid, size / grid
                    parts.append(f'<rect class="patch" x="{x}" y="{y}" width="{side}" height="{side}" stroke="#e682ff" stroke-width="1.5" fill="none"/>')
                if name == 'external':
                    parts.append(dot(cam['actual_patch_pixel'], size, '#ffc250', 'uv'))
                if cam['physical_in_view']:
                    parts.append(dot(cam['physical_input_pixel'], size, '#4bffff', 'xyz'))
                parts.append('</svg><div class="meta">')
                parts.append(f'<span class="badge {"" if cam["patch_valid"] else "bad"}">Patch {cam["actual_patch_cell"] if cam["patch_valid"] else "loss 제외 (masked)"}</span>')
                if name == 'external':
                    parts.append(f'<span class="badge {"bad" if skill["uv_clipped"] else ""}">UV {"화면 밖 → 경계에 clip" if skill["uv_clipped"] else "화면 안" if skill["uv_visible"] else "유효하지 않음"}</span>')
                if not cam['physical_in_view']:
                    parts.append('<span class="badge bad">XYZ 투영: 화면 밖 / 카메라 뒤</span>')
                parts.append('</div></figure>')
            parts.append('</div><details><summary>원본 좌표·종료 프레임 확인</summary><div class="cols originals">')
            for name, title in [('external', 'External'), ('wrist', 'Wrist')]:
                cam = skill['cameras'][name]
                for frame_key, caption in [('start_video_frame', '시작'), ('end_video_frame', '종료')]:
                    image = images[(cam['video'], cam[frame_key])]['native']
                    parts.append(f'<figure><figcaption>{title} · {caption}</figcaption><img loading="lazy" src="{esc(image)}" alt="{title} {caption}"></figure>')
            parts.append('</div></details></article>')
        parts.append('</template>')
    parts.append('''<script>
const sel=document.querySelector('#episode'),view=document.querySelector('#view');
function layers(){for(const key of ['patch','uv','xyz'])for(const item of view.querySelectorAll('.'+key))item.classList.toggle('hidden',!document.getElementById(key).checked);for(const card of view.querySelectorAll('.card'))card.classList.toggle('hidden',document.getElementById('only-visible').checked&&card.dataset.wristVisible!=='true')}
function show(){view.replaceChildren(document.getElementById('ep-'+sel.value).content.cloneNode(true));layers()}
sel.onchange=show;for(const key of ['patch','uv','xyz','only-visible'])document.getElementById(key).onchange=layers;
for(const [id,d] of [['prev',-1],['next',1]])document.getElementById(id).onclick=()=>{sel.selectedIndex=Math.max(0,Math.min(sel.options.length-1,sel.selectedIndex+d));show();window.scrollTo(0,0)};
show();</script>''')
    parts.append(f'<p class="footer muted">Source: {esc(str(plan["run"]))}<br>Architecture: {esc(plan["architecture"])} · {grid}×{grid} patches · σ={plan["sigma"]}</p></main></html>')
    return '\n'.join(parts)


def run(config):
    torch.set_num_threads(2)
    plan = settings(config)
    records, requests, hashes = collect(plan)
    output = EVAL / 'outputs' / f'{plan["run"].name}_{len(records)}episodes'
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        images = decode(requests, output, plan['size'])
        skills = [s for ep in records for s in ep['skills']]
        errors = [s['cameras']['external']['saved_uv_calibration_error_px'] for s in skills]
        summary = dict(episodes=len(records), episode_ids=[ep['episode_id'] for ep in records], skills=len(skills),
            saved_external_uv_max_error_px=max((e for e in errors if e is not None), default=None),
            saved_external_uv_in_view=sum(s['uv_visible'] for s in skills),
            saved_external_uv_clipped=sum(s['uv_clipped'] for s in skills),
            patch_valid={name:sum(s['cameras'][name]['patch_valid'] for s in skills) for name in CAMERAS},
            calibrated_xyz_in_view={name:sum(s['cameras'][name]['physical_in_view'] for s in skills) for name in CAMERAS},
            issues=['wrist_patch_uses_LIBERO_camera_defaults', 'wrist_patch_uses_joint_values_as_EEF_pose',
                    'external_patch_uses_native_UV_on_letterboxed_input'], gpu_used=False, source_unchanged=True)
        for path, expected in hashes.items():
            if sha(path) != expected:
                raise ValueError('Source changed during read-only visualization: ' + path)
        document = render(plan, records, images, summary)
        import re
        for name in set(re.findall(r'(?:src|href)="(images/[^"]+)"', document)):
            if not (output / name).is_file():
                raise FileNotFoundError(output / name)
        (output / 'index.html').write_text(document)
        atomic_json(output / 'summary.json', summary)
        atomic_json(output / 'targets.json', records)
        atomic_json(output / 'source_sha256.json', hashes)
        atomic_json(output / 'evaluation_complete.json', dict(verified=True, **summary,
            image_files=len(list((output / 'images').glob('*.jpg')))))
        print(json.dumps(summary, indent=2))
        print('Report: ' + str(output / 'index.html'))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=EVAL / 'visualize_config.yaml')
    args = parser.parse_args()
    run(args.config)
