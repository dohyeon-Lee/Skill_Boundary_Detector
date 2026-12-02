"""Preserve the actual encoder output and bounded FSQ coordinate before rounding."""
from pathlib import Path
import hashlib
import json

import numpy as np


def extract(model, source, encoder, device, batch_size=128):
    import torch
    raw, bounded = [], []

    def capture(quantizer, inputs):
        z = inputs[0]
        raw.append(z.detach().float().cpu().numpy())
        bounded.append(quantizer.bound(z).detach().float().cpu().numpy())

    handle = model.fsq.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode():
            _, tokens = encoder._encode_trajectory_batch(model, source, device=device, batch_size=batch_size)
    finally:
        handle.remove()
    return np.concatenate(raw), np.concatenate(bounded), tokens


def ensure(row, model=None, source=None, encoder=None, device='cpu'):
    import torch
    output = Path(row['output'])
    artifact = output / 'artifacts/continuous_latents.npz'
    contract = artifact.with_suffix('.json')
    clean = output / 'artifacts/skill_latents.npz'
    expected = dict(format='droid_fsq_pre_round_v1',
        checkpoint_sha256=hashlib.sha256(Path(row['model_path']).read_bytes()).hexdigest(),
        encoded_sha256=hashlib.sha256(clean.read_bytes()).hexdigest(),
        action_space=row['action_space'], distance_space='bounded coordinate immediately before FSQ rounding')
    if artifact.exists():
        if not contract.exists() or json.loads(contract.read_text()) != expected:
            raise ValueError(f'Continuous latent cache belongs to different sources: {artifact}')
        with np.load(artifact, allow_pickle=False) as z:
            return z['bounded'].copy()
    if model is None:
        # Backfill old sealed evaluations on CPU without rerendering any video.
        torch.set_num_threads(4)
        import run_eval as runner
        import runpy
        shared = runner.ROOT / 'lerobot/skillVLA/libero/configs/train_skills'
        import sys
        sys.path[:0] = [str(shared / 'FSQ/src')]
        encoder = runner.module(shared.parent / 'train_skillVLA/build_data/src/encode_FSQ_skills.py', 'droid_continuous_encoder')
        from FSQ import load_fsq_encoder
        from action_representation import prepare_fsq_actions
        from train_FSQ import load_skill_files
        pose = runpy.run_path(str(runner.CONFIGS / 'src/fsq_action_data.py'))
        skills = Path(row['skillset']) / 'skills'
        is_pose = pose['pose_source'](row['action_space'])
        values = (pose['load_pose_skills'](skills, row['dataset_dir'], episode_ids=row['episode_ids'],
            action_space=row['action_space'], fk_review=row.get('fk_review')) if is_pose
            else load_skill_files(skills, episode_ids=row['episode_ids']))
        _, states, actions, metadata = values
        with np.load(clean, allow_pickle=False) as z:
            for name in ('episode_id', 'task_id', 'skill_index', 'frame_start', 'frame_end', 'length'):
                if not np.array_equal(z[name], np.asarray([m[name] for m in metadata])):
                    raise ValueError(f'Continuous/source skill ordering differs: {name}')
        source = ([prepare_fsq_actions(a, s, 'delta_pose', [6]) for a, s in zip(actions, states, strict=True)]
                  if is_pose else actions)
        model, _ = load_fsq_encoder(row['model_path'], device)
    print(f'FSQ continuous pre-round encoding: {row["action_space"]} ({len(source)} skills, {device})', flush=True)
    with torch.inference_mode():
        raw, bounded, tokens = extract(model, source, encoder, device)
    with np.load(clean, allow_pickle=False) as z:
        if not np.array_equal(tokens, z['tokens']):
            raise ValueError('Pre-round extraction does not reproduce the sealed FSQ codes')
    if raw.shape != bounded.shape or len(raw) != len(tokens) or not np.isfinite(bounded).all():
        raise ValueError('Invalid continuous latent shape/values')
    temp = artifact.with_name('.continuous.tmp.npz')
    np.savez_compressed(temp, encoder_raw=raw, bounded=bounded, tokens=tokens)
    temp.replace(artifact)
    temp = contract.with_name('.continuous.tmp.json')
    temp.write_text(json.dumps(expected, indent=2)); temp.replace(contract)
    return bounded
