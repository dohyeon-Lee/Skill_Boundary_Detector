"""CPU episode movie: recorded training labels or a calibrated TCP correction preview."""
from __future__ import annotations

import argparse
import colorsys
import fcntl
import importlib.util
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import pyarrow.parquet as pq
import yaml
from calibrated_targets import tcp_pose, patch_target

from visualize_targets import EVAL, CAMERAS, atomic_json, calibrated_projection, collect, letterbox_pixel, per_frame, settings, sha
from lerobot.policies.pi05.modeling_pi05 import resize_with_pad_torch
from lerobot.policies.skill_expert.wrist_patch_target import camera_for_batch, patch_labels
from lerobot.policies.skillVLA.processor_skillVLA import SkillVLAPreserveRawStateProcessorStep
from lerobot.types import TransitionKey
from scipy.spatial.transform import Rotation

PANEL = 448
FRAME_SIZE = (960, 720)
FLASH_FRAMES = 6


def verify_source_geometry(plan, episode, tcp, calibration):
    """Cross-check against the supplied Euler/raw-K/raw-extrinsic formula."""
    camera_names = {'external': ('exterior_1', 'side_view_1_left'), 'wrist': ('wrist', 'wrist_left')}
    columns = ['episode_index', 'observation.cartesian_position']
    for _, recorded in camera_names.values():
        columns += [f'observation.camera_intrinsics.{recorded}', f'observation.camera_extrinsics.{recorded}']
    table = pq.read_table(episode['data_path'], columns=columns)
    keep = np.asarray(table['episode_index'].to_pylist()).reshape(-1) == episode['episode_id']
    pose = np.asarray(table['observation.cartesian_position'].to_pylist(),float)[keep,:6]
    from_euler = pose[:,:3] + Rotation.from_euler('xyz',pose[:,3:6]).apply(
        np.tile(plan['tcp_offset_m'],(len(pose),1)))
    error = float(np.max(np.abs(from_euler-tcp[:,:3])))
    if error > 1e-6:
        raise ValueError('Converted rotation-vector TCP differs from source Euler xyz TCP')
    result = dict(source_euler_vs_rotvec_tcp_max_error_m=error,cameras={})
    for name,(prefix, recorded) in camera_names.items():
        intrinsic = np.asarray(table[f'observation.camera_intrinsics.{recorded}'].to_pylist(),float)[keep]
        extrinsic = np.asarray(table[f'observation.camera_extrinsics.{recorded}'].to_pylist(),float)[keep]
        local = np.linalg.solve(extrinsic,np.c_[from_euler,np.ones(len(pose))][...,None])[...,:3,0]
        raw = np.einsum('nij,nj->ni',intrinsic,local)
        raw = raw/raw[:,2:3]
        mapped = raw @ calibration[prefix+'.pixel_transform'].T
        converted_pose = calibration[prefix+'.camera_to_base']
        if converted_pose.shape == (4,4):
            converted_pose = np.broadcast_to(converted_pose,(len(pose),4,4))
        converted = np.linalg.solve(converted_pose,np.c_[tcp[:,:3],np.ones(len(pose))][...,None])[...,:3,0]
        pixels = converted @ calibration[prefix+'.intrinsics'].T
        pixels /= pixels[:,2:3]
        visible = local[:,2] > 1e-5
        difference = float(np.max(np.abs(mapped[visible,:2]-pixels[visible,:2]))) if visible.any() else 0.
        if difference > .001:
            raise ValueError(f'{name}: source/converted projection differ by {difference} pixels')
        result['cameras'][name] = dict(source_vs_converted_projection_max_error_px=difference,
            front_frames=int(visible.sum()))
    return result


def skill_frames(skills, length):
    """Only [start,end) owns a frame; the target is the exclusive boundary."""
    rank = np.full(length, -1, dtype=np.int32)
    for index, skill in enumerate(skills):
        start, end = skill['frame_start'], skill['frame_end']
        if not 0 <= start < end <= length or (rank[start:end] >= 0).any():
            raise ValueError('Invalid/overlapping skill boundaries')
        rank[start:end] = index
    return rank


def transition_strength(frame, start):
    return .18 * max(0., 1 - (frame-start) / FLASH_FRAMES) if start > 0 and frame >= start else 0.


def frame_targets(plan, episode):
    table = pq.read_table(episode['data_path'], columns=['episode_index', 'frame_index',
        'observation.state', 'observation.states.ee_state'])
    keep = np.asarray(table['episode_index'].to_pylist()).reshape(-1) == episode['episode_id']
    eef = np.asarray(table['observation.states.ee_state'].to_pylist(), np.float32)[keep]
    joints = np.asarray(table['observation.state'].to_pylist(), np.float32)[keep]
    frames = np.asarray(table['frame_index'].to_pylist()).reshape(-1)[keep]
    if not np.array_equal(frames, np.arange(episode['length'])):
        raise ValueError('Episode frames are incomplete or unordered')
    ranks = skill_frames(episode['skills'], episode['length'])
    goals = np.zeros((len(eef), 3), np.float32)
    for i, rank in enumerate(ranks):
        if rank >= 0:
            goals[i] = episode['skills'][rank]['xyz']
    with np.load(episode['calibration_path'], allow_pickle=False) as data:
        calibration = {key:data[key] for key in data.files}
    if plan.get('built_tcp_labels') and plan['target_mode'] == 'recorded_training':
        return recorded_built_frames(plan, episode, eef, ranks, calibration)
    if plan['target_mode'] == 'calibrated_tcp' or plan.get('built_tcp_labels'):
        if not plan.get('built_tcp_labels'):
            eef = tcp_pose(eef, plan['tcp_offset_m'])
        elif not np.array_equal(plan['tcp_offset_m'],plan['info']['skill_tcp_offset_m']):
            raise ValueError('Requested preview TCP offset differs from the calibrated build')
        plan['geometry_verification'] = verify_source_geometry(plan,episode,eef,calibration)
        for skill in episode['skills']:
            skill['source_flange_xyz'] = skill['xyz']
            skill['source_flange_uv'] = skill['uv']
            skill['xyz'] = eef[skill['target_frame'], :3].tolist()
            # Corrected XYZ needs corrected dataset quantiles after rebuilding;
            # do not normalize it with the old flange dataset's statistics.
            if not plan.get('built_tcp_labels'):
                skill['xyz_normalized'] = None
        calibrated = []
        for frame, rank in enumerate(ranks):
            cameras = {}
            for name, (prefix, key) in CAMERAS.items():
                shape = plan['info']['features'][key]['shape']
                h, w = shape[:2] if shape[-1] == 3 else shape[-2:]
                cameras[name] = patch_target(
                    episode['skills'][rank]['xyz'] if rank >= 0 else [np.nan]*3,
                    eef[frame, :3], calibration[prefix+'.intrinsics'],
                    per_frame(calibration[prefix+'.camera_to_base'], frame, len(eef)),
                    height=h, width=w, size=plan['size'], grid=plan['grid'], exclude_self=name=='wrist')
            calibrated.append(cameras)
        plan['calibrated_frames'] = calibrated
        for skill in episode['skills']:
            skill['uv'] = calibrated[skill['frame_start']]['external']['uv']
        cell = np.asarray([f['wrist']['patch_cell'] for f in calibrated])
        valid = np.asarray([f['wrist']['patch_valid'] for f in calibrated])
        return eef, ranks, cell, None, valid, calibration
    raw = SkillVLAPreserveRawStateProcessorStep()({TransitionKey.OBSERVATION: {'observation.state':torch.from_numpy(joints)}})
    state = raw[TransitionKey.COMPLEMENTARY_DATA]['skill_decoder_state']
    camera = camera_for_batch({'observation.wrist_camera_mirror_x':torch.full((len(eef),),
        bool(plan['info'].get('wrist_camera_mirror_x', True)), dtype=torch.bool)})
    cell, pixel, valid = patch_labels(state[:, :3], state[:, 3:6], torch.from_numpy(goals), camera,
        grid=plan['grid'], height=plan['size'], width=plan['size'])
    return eef, ranks, cell.numpy(), pixel.numpy(), valid.numpy() & (ranks >= 0), calibration


def recorded_built_frames(plan, episode, eef, ranks, calibration):
    """Draw saved TCP/UV and the training wrist label, without a correction preview."""
    from lerobot.policies.skillVLA.calibrated_targets import rectified_patch_labels
    keys = ('skill_wrist_camera_matrix', 'skill_patch_image_hw', 'skill_patch_current_xyz')
    table = pq.read_table(episode['data_path'], columns=['episode_index', *keys])
    selected = np.asarray(table['episode_index'].to_pylist()).reshape(-1) == episode['episode_id']
    batch = {k:torch.tensor(np.asarray(table[k].to_pylist(), np.float32)[selected]) for k in keys}
    goals = np.asarray([episode['skills'][rank]['xyz'] if rank >= 0 else [0.,0.,0.] for rank in ranks], np.float32)
    cells, pixels, valid = rectified_patch_labels(batch, torch.from_numpy(goals), grid=plan['grid'], size=plan['size'])
    valid &= torch.from_numpy(ranks >= 0)
    cells = torch.where(valid, cells, -1)
    displays = []
    for frame, rank in enumerate(ranks):
        skill = episode['skills'][rank] if rank >= 0 else None
        cameras = {}
        for name, (prefix, key) in CAMERAS.items():
            shape = plan['info']['features'][key]['shape']
            h,w = shape[:2] if shape[-1]==3 else shape[-2:]
            display = patch_target(goals[frame], eef[frame,:3], calibration[prefix+'.intrinsics'],
                per_frame(calibration[prefix+'.camera_to_base'],frame,len(eef)),
                height=h,width=w,size=plan['size'],grid=plan['grid'],exclude_self=name=='wrist')
            if name == 'external':
                saved = skill['cameras'][name] if skill else {}
                display.update(uv=skill['uv'] if skill else None,
                    input_pixel=saved.get('actual_patch_pixel'),
                    patch_cell=saved.get('actual_patch_cell',-1),
                    patch_valid=bool(saved.get('patch_valid')),goal_visible=bool(skill and skill['uv_visible']))
                display['target_source'] = 'saved_skill_focus_uv'
            else:
                display.update(input_pixel=pixels[frame].tolist(),
                    uv=((pixels[frame]+.5)/plan['size']*2-1).tolist(),
                    patch_cell=int(cells[frame]),patch_valid=bool(valid[frame]))
                display['target_source'] = 'training_rectified_patch_labels_from_saved_geometry'
            cameras[name] = display
        displays.append(cameras)
    plan['calibrated_frames'] = displays
    plan['stored_targets_only'] = True
    return eef,ranks,cells.numpy(),pixels.numpy(),valid.numpy(),calibration


def video_frames(path, offset, length):
    """Converted frame i maps to packed-v3 frame offset+i, without frame skipping."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        count = 0
        for index, frame in enumerate(container.decode(stream)):
            if index < offset:
                continue
            if count == length:
                break
            yield frame.to_image().convert('RGB')
            count += 1
        if count != length:
            raise ValueError(f'Video ended early: {path}: {count}/{length}')


def font(size):
    spec = importlib.util.find_spec('matplotlib')
    path = Path(spec.origin).parent / 'mpl-data/fonts/ttf/DejaVuSans.ttf'
    return ImageFont.truetype(str(path), size)


def panel_image(image, size, tint, strength):
    tensor = torch.from_numpy(np.asarray(image).copy()).permute(2,0,1)[None].float()/255
    resized = resize_with_pad_torch(tensor, size, size)[0].permute(1,2,0).clamp(0,1)
    result = Image.fromarray((resized.numpy()*255).round().astype(np.uint8)).resize((PANEL,PANEL),Image.Resampling.NEAREST)
    return Image.blend(result, Image.new('RGB',result.size,tint), strength) if strength else result


def draw_point(draw, point, origin, size, color, *, filled):
    if point is None or not np.isfinite(point).all() or not (0<=point[0]<size and 0<=point[1]<size):
        return False
    x,y = origin[0]+(point[0]+.5)/size*PANEL,origin[1]+(point[1]+.5)/size*PANEL
    draw.ellipse((x-7,y-7,x+7,y+7),fill=color if filled else None,outline='black',width=4)
    draw.ellipse((x-6,y-6,x+6,y+6),fill=color if filled else None,outline=color,width=2)
    return True


def draw_patch(canvas, cell, origin, grid):
    if cell < 0:
        return
    side=PANEL/grid; x=origin[0]+(cell%grid)*side; y=origin[1]+(cell//grid)*side
    overlay=Image.new('RGBA',canvas.size,(0,0,0,0));d=ImageDraw.Draw(overlay)
    d.rectangle((x,y,x+side,y+side),fill=(207,93,238,62),outline=(242,141,255,255),width=3)
    canvas.paste(Image.alpha_composite(canvas.convert('RGBA'),overlay).convert('RGB'))


def render_frame(plan, episode, frame, camera_images, eef, ranks, wrist_cell, wrist_valid, calibration, fonts):
    corrected = plan['target_mode'] == 'calibrated_tcp' or plan.get('built_tcp_labels')
    rank=int(ranks[frame]); skill=episode['skills'][rank] if rank>=0 else None
    start=skill['frame_start'] if skill else 0
    color=tuple(round(x*255) for x in colorsys.hsv_to_rgb((max(rank,0)*.61803398875)%1,.45,.95))
    flash=transition_strength(frame,start)
    canvas=Image.new('RGB',FRAME_SIZE,'#18231f');d=ImageDraw.Draw(canvas)
    d.text((24,10),f'Episode {episode["episode_id"]}  /  Skill {skill["skill_index"] if skill else "none"}',font=fonts[24],fill='white')
    d.text((24,43),f'Frame {frame}/{episode["length"]-1}   {frame/plan["info"]["fps"]:.2f}s   '+
           (f'[{start}, {skill["frame_end"]})   goal frame {skill["target_frame"]}' if skill else 'No active skill'),font=fonts[17],fill='#ccd9d2')
    metadata=dict(frame=frame,time_seconds=frame/plan['info']['fps'],skill_index=skill['skill_index'] if skill else None,
        target_frame=skill['target_frame'] if skill else None,transition_tint_alpha=flash,
        current_eef_xyz=eef[frame,:3].tolist(),skill_end_xyz=skill['xyz'] if skill else None,cameras={})
    for index,(name,(calib_name,key)) in enumerate(CAMERAS.items()):
        origin=(24+index*464,96)
        d.text((origin[0],72),name.upper(),font=fonts[17],fill='#ffffff')
        canvas.paste(panel_image(camera_images[name],plan['size'],color,flash),origin)
        calibrated = plan['calibrated_frames'][frame][name] if corrected else None
        if corrected:
            cell, usable = calibrated['patch_cell'], calibrated['patch_valid']
        elif name=='external':
            cell=skill['cameras'][name]['actual_patch_cell'] if skill else -1
            usable=bool(skill and skill['cameras'][name]['patch_valid'])
        else:
            cell,usable=int(wrist_cell[frame]),bool(wrist_valid[frame])
        if usable:
            draw_patch(canvas,cell,origin,plan['grid'])
        # Recreate drawing context after the alpha-composite patch overlay.
        d=ImageDraw.Draw(canvas)
        shape=plan['info']['features'][key]['shape'];h,w=shape[:2] if shape[-1]==3 else shape[-2:]
        actual=(calibrated['current_native_pixel'] if corrected else
            calibrated_projection(eef[frame,:3],calibration[calib_name+'.intrinsics'],
            per_frame(calibration[calib_name+'.camera_to_base'],frame,episode['length'])))
        inside=(calibrated['current_visible'] if corrected else
            actual is not None and 0<=actual[0]<w and 0<=actual[1]<h)
        current=(calibrated['current_input_pixel'] if corrected else letterbox_pixel(actual,h,w,plan['size'])) if inside else None
        # External current EEF is independently calibrated; it is NOT the joint
        # vector currently misinterpreted by the wrist auxiliary training path.
        if corrected:
            draw_point(d, current, origin, plan['size'], '#51f7c0', filled=True)
            if calibrated['goal_visible']:
                draw_point(d, calibrated['input_pixel'], origin, plan['size'], '#ffd154', filled=False)
            uv = calibrated['uv']
            label = f'Patch {cell}' if usable else ('MASKED: same TCP patch' if calibrated['self_masked'] else 'MASKED: goal out of view')
            d.text((origin[0],556),label, font=fonts[16],fill='#f5baff')
            xyz = eef[frame,:3] if name == 'external' else (skill['xyz'] if skill else None)
            value = ', '.join(f'{v:.3f}' for v in xyz) if xyz is not None else 'none'
            d.text((origin[0],580),f'{"Current" if name=="external" else "Goal"} XYZ (m): {value}',font=fonts[16],fill='#dfebe4')
            d.text((origin[0]+8, origin[1]+PANEL-25),
                'UV: '+(', '.join(f'{v:.3f}' for v in uv) if uv is not None else 'behind camera'),
                font=fonts[14],fill='#ffe19a',stroke_width=2,stroke_fill='black')
        elif name=='external':
            draw_point(d,current,origin,plan['size'],'#51f7c0',filled=True)
            goal=skill['cameras'][name]['actual_patch_pixel'] if skill else None
            draw_point(d,goal,origin,plan['size'],'#ffd154',filled=False)
            d.text((origin[0],556),f'EEF: {"visible" if inside else "outside / behind"}',font=fonts[16],fill='#8df5ce')
            d.text((origin[0],580),f'Goal UV: {tuple(round(x,3) for x in skill["uv"]) if skill else "none"}',font=fonts[16],fill='#ffe19a')
        else:
            d.text((origin[0],556),f'Wrist patch: {cell if usable else "MASKED (no loss)"}',font=fonts[16],fill='#f5baff')
            d.text((origin[0],580),'Current training labels; no camera correction',font=fonts[14],fill='#c7d6ce')
        metadata['cameras'][name]=dict(patch_cell=cell if usable else None,patch_valid=usable,
            current_eef_native_pixel=actual,current_eef_in_view=inside)
        if corrected:
            metadata['cameras'][name].update(calibrated)
    d=ImageDraw.Draw(canvas)
    d.text((24,610),('Green: current TCP   Orange: skill-end TCP   Purple: corrected patch target' if corrected else
        'Green dot: current recorded EEF (link8)   Orange ring: skill-end UV input'),font=fonts[17],fill='#dfebe4')
    d.text((24,636),('Saved TCP / saved UV / training wrist labels / no TCP correction applied' if plan.get('stored_targets_only') else
        f'TCP offset: {plan["tcp_offset_m"]} m / recorded DROID cameras / correction preview' if corrected else
        'Purple square: actual patch-loss target   Light tint: skill transition'),font=fonts[17],fill='#dfebe4')
    for s in episode['skills']:
        x1=24+s['frame_start']/episode['length']*912;x2=24+s['frame_end']/episode['length']*912
        tone=tuple(round(x*255) for x in colorsys.hsv_to_rgb((s['skill_index']*.61803398875)%1,.45,.8))
        d.rectangle((x1,668,x2,681),fill=tone,outline='#18231f')
    cursor=24+frame/max(episode['length']-1,1)*912;d.line((cursor,662,cursor,686),fill='white',width=3)
    d.text((24,694),'Unjittered canonical skills / target visualization only / native 15 Hz',font=fonts[14],fill='#b8ccc0')
    return canvas,metadata


def report(episode, summary):
    corrected = summary['target_mode'] == 'calibrated_tcp' or summary['built_tcp_labels']
    legend = ('● 초록: 현재 TCP　◎ 주황: 현재 스킬 종료 TCP의 UV　□ 보라: 수정된 patch 타깃' if corrected else
        '● 초록: 현재 기록된 EEF(link8)　◎ 주황: 종료 UV 입력　□ 보라: 기존 학습 patch 타깃')
    notice = (f'수집 설정의 EEF 로컬 오프셋 {summary["tcp_offset_m"]} m을 현재·종료 XYZ에 모두 적용했습니다. '
        '카메라→base를 역변환하고, 카메라별 저장 해상도의 K와 관측 프레임의 wrist pose를 사용합니다. '
        'UV·patch에는 영상과 같은 레터박스를 적용합니다. 이 영상은 <b>수정안 미리보기</b>이며 '
        '<b>기존 데이터셋·학습 코드에는 아직 반영하지 않았습니다.</b> 15cm는 사용자가 제공한 모델 기준값으로 실측 TCP는 아닙니다.' if corrected else
        '기존 학습 타깃을 재현합니다. 레터박스 차이와 wrist의 LIBERO 보정/pose 연결을 수정하지 않았습니다.')
    if summary['built_tcp_labels']:
        notice = ('새 빌드에 저장된 TCP 기준 학습 타깃을 표시합니다. 저장된 pose가 이미 TCP이므로 '
            '15cm 오프셋을 다시 더하지 않습니다. UV·wrist patch는 새 학습과 동일한 보정 경로를 사용합니다.')
    if summary.get('stored_targets_only'):
        notice = ('새 빌드의 저장된 TCP·종료 XYZ·UV를 그대로 표시합니다. Wrist patch는 저장된 카메라 필드로 '
            '학습의 타깃 생성 함수를 호출해 그립니다. DP/FSQ/정책 추론이나 TCP 재보정은 수행하지 않습니다.')
    chapters=''.join(f'<button data-time="{s["frame_start"]/summary["fps"]:.8f}">Skill {s["skill_index"]} · {s["frame_start"]/summary["fps"]:.1f}s</button>' for s in episode['skills'])
    return f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DROID Episode {episode['episode_id']} · 학습 타깃</title><style>
body{{margin:0;background:#f2f6f3;color:#253a30;font:16px/1.7 system-ui}}main{{max-width:1100px;margin:auto;padding:24px}}h1{{margin:0;font-size:27px}}video{{display:block;width:100%;border-radius:14px;background:#18231f}}.notice{{padding:14px;background:#fff0d7;border-left:4px solid #cc922f;border-radius:7px}}.chapters{{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}}button,a{{color:#275444}}button{{border:1px solid #c5d4ca;background:white;padding:7px 10px;border-radius:7px;cursor:pointer}}p{{margin:12px 0}}.small{{font-size:13px;color:#65796b}}</style>
<main><h1>Episode {episode['episode_id']} · EEF / 종료 UV / Patch</h1><p>{summary['frames']} frames · {summary['fps']} Hz · {len(episode['skills'])} skills · CPU 생성</p>
<video id="movie" src="episode.mp4" poster="poster.jpg" controls preload="metadata" playsinline></video>
<p>{legend}</p><p class="notice">{notice}</p>
<p>스킬 전환 후 6프레임(0.4초) 동안 화면에 옅은 색이 들어갑니다. 에피소드 내 프레임 누락·배속 없이 저장했고, 학습 jitter와 영상 augmentation은 넣지 않았습니다.</p>
<p><a href="episode.mp4" download>MP4 다운로드</a> · <a href="frames.json">프레임별 타깃</a> · <a href="summary.json">검증 결과</a></p>
<div class="chapters">{chapters}</div><p class="small">스킬 버튼을 누르면 해당 전환 지점으로 이동합니다. 모델 예측 결과가 아닌 학습 타깃 검사이며, 카메라 보정이나 TCP의 물리적 정확성을 이 영상만으로 보장하지는 않습니다.</p></main>
<script>const v=document.getElementById('movie');for(const b of document.querySelectorAll('[data-time]'))b.onclick=()=>{{v.currentTime=Number(b.dataset.time);v.play()}};</script></html>'''


def run(path):
    torch.set_num_threads(2)
    plan=settings(path)
    plan['built_tcp_labels'] = plan['info'].get('skill_patch_geometry') == 'droid_rectified_tcp_v2'
    config = yaml.safe_load(Path(path).read_text())
    plan['target_mode'] = config.get('target_mode', 'recorded_training')
    if plan['target_mode'] not in ('recorded_training', 'calibrated_tcp'):
        raise ValueError('target_mode must be recorded_training or calibrated_tcp')
    plan['tcp_offset_m'] = np.asarray(config.get('tcp_offset_m', [0., 0., .150]), dtype=float).tolist()
    if np.shape(plan['tcp_offset_m']) != (3,) or not np.isfinite(plan['tcp_offset_m']).all():
        raise ValueError('tcp_offset_m must contain three finite metre values')
    if plan.get('episode') is None:
        raise ValueError('Set episode_id in visualize_config.yaml for one full episode movie')
    episodes,_,hashes=collect(plan);episode=episodes[0]
    suffix = ('_calibrated_tcp150' if np.array_equal(plan['tcp_offset_m'], [0.,0.,.150]) else
        '_calibrated_tcp_'+ '_'.join(f'{v*1000:g}' for v in plan['tcp_offset_m'])) if plan['target_mode']=='calibrated_tcp' else ''
    output=EVAL/'outputs'/f'{plan["run"].name}_episode{episode["episode_id"]:06d}{suffix}'
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        eef,ranks,cells,pixels,valid,calibration=frame_targets(plan,episode)
        streams={}
        for name in CAMERAS:
            source=episode['skills'][0]['cameras'][name]
            offset=source['start_video_frame']-episode['skills'][0]['frame_start']
            streams[name]=video_frames(source['video'],offset,episode['length'])
        temporary=output/'episode.tmp.mp4';frames=[];fonts={size:font(size) for size in (14,16,17,24)}
        fps=int(plan['info']['fps'])
        with av.open(str(temporary),'w',options={'movflags':'+faststart'}) as container:
            stream=container.add_stream('libx264',rate=fps);stream.width,stream.height=FRAME_SIZE
            stream.pix_fmt='yuv420p';stream.options={'crf':'18','preset':'veryfast'};stream.codec_context.thread_count=2
            for index in range(episode['length']):
                rgb={name:next(iterator) for name,iterator in streams.items()}
                image,meta=render_frame(plan,episode,index,rgb,eef,ranks,cells,valid,calibration,fonts)
                if index==0:image.save(output/'poster.jpg',quality=94)
                frame=av.VideoFrame.from_image(image);frame.pts=index
                for packet in stream.encode(frame):container.mux(packet)
                frames.append(meta)
                if (index+1)%300==0:print(f'Rendered {index+1}/{episode["length"]} frames',flush=True)
            for packet in stream.encode():container.mux(packet)
        for iterator in streams.values():iterator.close()
        # Decode the whole exported MP4 once; header-only frame counts can hide
        # truncated exports. This is CPU video verification, not another rollout.
        with av.open(str(temporary)) as video:
            stream=video.streams.video[0];stream.codec_context.thread_count=2
            decoded=sum(1 for _ in video.decode(stream))
            if decoded!=episode['length'] or float(stream.average_rate)!=fps or (stream.width,stream.height)!=FRAME_SIZE:
                raise ValueError('Output video frame count/FPS/resolution verification failed')
        for source,expected in hashes.items():
            if sha(source)!=expected:raise ValueError('Source changed during visualization: '+source)
        temporary.replace(output/'episode.mp4')
        transitions=[s['frame_start'] for s in episode['skills'] if s['frame_start']>0]
        summary=dict(episode_id=episode['episode_id'],frames=decoded,fps=fps,duration_seconds=decoded/fps,
            target_mode=plan['target_mode'],tcp_offset_m=plan['tcp_offset_m'],
            built_tcp_labels=bool(plan['built_tcp_labels']),
            stored_targets_only=bool(plan.get('stored_targets_only')),policy_inference=False,
            rotation_convention='converted rotation vector radians (source Euler xyz)',
            camera_convention='rectified camera_to_base; inverse projection',
            uv_convention='minus_one_to_one_image_edges; pixel centers after letterbox',
            geometry_verification=plan.get('geometry_verification'),
            resolution=list(FRAME_SIZE),skills=len(episode['skills']),transition_frames=transitions,
            wrist_patch_valid_frames=int(valid.sum()),external_patch_valid_frames=sum(
                f['cameras']['external']['patch_valid'] for f in frames),gpu_used=False,
            source_unchanged=True,training_unchanged=True,video_sha256=sha(output/'episode.mp4'))
        (output/'index.html').write_text(report(episode,summary))
        atomic_json(output/'frames.json',frames);atomic_json(output/'summary.json',summary)
        atomic_json(output/'source_sha256.json',hashes)
        atomic_json(output/'episode_targets.json',episode['skills'])
        atomic_json(output/'evaluation_complete.json',dict(verified=True,**summary))
        print(json.dumps(summary,indent=2));print('Report: '+str(output/'index.html'));print('Video: '+str(output/'episode.mp4'))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=EVAL/'visualize_config.yaml')
    run(parser.parse_args().config)
