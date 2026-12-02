"""EEF-motion and pre-round FSQ atlases for completed LIBERO replay reports.

Uses the same diagnostic implementation as DROID: two independent selections,
each with up to three near, median-distance and far clips. No simulator or video
encoding is needed. --standard resolves the FSQ actually used by the main PT.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'lerobot/src/lerobot').is_dir())
DROID = ROOT / 'lerobot/skillVLA/droid/configs/train_skills/FSQ/eval/src'
FSQ_SRC = HERE.parents[2] / 'FSQ/src'


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources(model_path):
    meta = json.loads((Path(model_path).parent / 'fsq_meta.json').read_text())
    dataset_root = ROOT / meta['dataset_root_name']
    dataset = dataset_root / meta['target_dataset']
    skillset = (dataset_root / meta['fsq_dataset_root'] / meta['target_dataset'] /
        meta['fsq_inputs_name'] / meta['skillset_seg_name'] / meta['skillset_name'])
    return dataset, skillset


def align_source(arrays, values):
    """Match source rows to sealed skill identities, independent of filename order."""
    segments, states, actions, metadata = values
    fields = ('episode_id', 'skill_index', 'frame_start', 'frame_end')
    if any(name not in arrays for name in fields):
        raise ValueError('Sealed FSQ encoding lacks skill identities')
    sealed = list(zip(*(arrays[name].tolist() for name in fields), strict=True))
    source = [tuple(int(row[name]) for name in fields) for row in metadata]
    if len(set(sealed)) != len(sealed) or len(set(source)) != len(source):
        raise ValueError('Duplicate FSQ skill identities')
    if set(sealed) != set(source):
        raise ValueError(f'FSQ source identities differ: missing={len(set(sealed) - set(source))}, extra={len(set(source) - set(sealed))}')
    lookup = {key: i for i, key in enumerate(source)}
    order = [lookup[key] for key in sealed]
    return tuple([rows[i] for i in order] for rows in (segments, states, actions, metadata))


def sealed_dataset_source(dataset, arrays):
    """Recover the main PT's exact archived intervals from recorded dataset rows.

    The mutable segmentation folder may have been rebuilt since PT. The sealed
    PT encoding, rather than today's boundary files, is authoritative here.
    Recovered inputs must still reproduce every sealed FSQ code below.
    """
    import pyarrow.parquet as pq
    fields = ('episode_id', 'task_id', 'skill_index', 'frame_start', 'frame_end', 'length')
    metadata = [{name: int(arrays[name][i]) for name in fields} for i in range(len(arrays['tokens']))]
    by_ep = {}
    for i, row in enumerate(metadata):
        by_ep.setdefault(row['episode_id'], []).append(i)
    states, actions = [None] * len(metadata), [None] * len(metadata)
    seen = set()
    for path in sorted((Path(dataset) / 'data').rglob('*.parquet')):
        table = pq.read_table(path, columns=['episode_index', 'frame_index', 'observation.state', 'action']).to_pandas()
        for ep, group in table.groupby('episode_index', sort=False):
            if ep not in by_ep:
                continue
            if ep in seen:
                raise ValueError(f'Sealed source needs complete episodes per parquet: {ep}')
            seen.add(ep)
            group = group.sort_values('frame_index')
            if not np.array_equal(group.frame_index, np.arange(len(group))):
                raise ValueError(f'Noncontiguous sealed source episode: {ep}')
            state = np.stack(group['observation.state']).astype(np.float32)
            action = np.stack(group.action).astype(np.float32)
            for i in by_ep[ep]:
                row = metadata[i]; start, end = row['frame_start'], row['frame_end']
                if not 0 <= start < end <= len(group) or end - start != row['length']:
                    raise ValueError(f'Invalid sealed skill interval: {row}')
                states[i], actions[i] = state[start:end], action[start:end]
    if any(value is None for value in actions):
        raise ValueError('Missing episodes for sealed FSQ source')
    return states, states, actions, metadata


def build_report(manifest_path, *, dataset_dir=None, skillset_dir=None, device='cpu'):
    """Adapt a sealed single-checkpoint replay; leave its artifacts untouched."""
    import fcntl
    import torch
    from threadpoolctl import threadpool_limits
    manifest_path = Path(manifest_path).resolve()
    original = json.loads(manifest_path.read_text())
    if not original.get('completed') or not original.get('records'):
        raise ValueError('Motion analysis requires a completed replay manifest')
    signature = original['signature']
    model_path, clean = Path(signature['model_path']), Path(signature['latents_path'])
    checkpoint_dir = manifest_path.parents[1]
    directory = checkpoint_dir / 'analysis'
    proxy = checkpoint_dir / '.motion_source'
    proxy.mkdir(exist_ok=True)
    core = runpy.run_path(str(DROID / 'comparison_metrics.py'))
    expected = dict(format='libero_fsq_motion_analysis_v1', checkpoint_sha256=sha(model_path),
        encoded_sha256=sha(clean), replay_sha256=sha(manifest_path),
        implementation_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in [
            Path(__file__), DROID / 'comparison_metrics.py', DROID / 'continuous_latents.py',
            DROID / 'comparison_report.html', DROID / 'representative_videos.js',
            DROID / 'latent_distribution.js'])).hexdigest())
    with (proxy / 'analysis.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        request = proxy / 'analysis_request.json'
        if request.is_file() and json.loads(request.read_text()) == expected and (directory / 'analysis_complete.json').is_file():
            return directory / 'index.html'
        if dataset_dir is None or skillset_dir is None:
            dataset_dir, skillset_dir = sources(model_path)
        dataset, skillset = Path(dataset_dir).resolve(), Path(skillset_dir).resolve()
        sys.path[:0] = [str(FSQ_SRC), str(HERE)]
        from FSQ import load_fsq_encoder
        from train_FSQ import load_skill_files
        from action_representation import prepare_fsq_actions
        torch.set_num_threads(4)
        model, cfg = load_fsq_encoder(model_path, device)
        with np.load(clean, allow_pickle=False) as encoded:
            arrays = {key: encoded[key].copy() for key in encoded.files}
        if signature.get('source_intervals') == 'main_pt_encoded':
            if cfg.action_space != 'dataset':
                raise ValueError('Main PT recorded-interval adapter requires dataset action space')
            segments, states, actions, metadata = sealed_dataset_source(dataset, arrays)
        else:
            segments, states, actions, metadata = align_source(arrays, load_skill_files(skillset / 'skills'))
        for name in core['META']:
            actual = np.asarray([r[name] for r in metadata])
            if name in arrays and not np.array_equal(arrays[name], actual):
                raise ValueError(f'FSQ source ordering differs from sealed encoding: {name}')
            arrays[name] = actual
        if len(arrays['tokens']) != len(metadata):
            raise ValueError('FSQ latent/source skill counts differ')
        artifacts = proxy / 'artifacts'; artifacts.mkdir(exist_ok=True)
        target = artifacts / 'skill_latents.npz'
        # Normalize only the private analysis adapter; never edit source latents.
        if not target.exists():
            temporary = artifacts / '.latents.tmp.npz'
            np.savez_compressed(temporary, **arrays); temporary.replace(target)
        else:
            with np.load(target, allow_pickle=False) as previous:
                if set(previous.files) != set(arrays) or any(not np.array_equal(previous[k], v) for k, v in arrays.items()):
                    raise ValueError('Analysis adapter belongs to different latents; preserve and inspect it')
        source = actions if cfg.encoder_arch == 'action_seq' else segments
        if cfg.encoder_arch == 'action_seq' and cfg.action_space in {'delta_joint', 'delta_pose'}:
            source = [prepare_fsq_actions(a, s, cfg.action_space, cfg.action_gripper_indices)
                      for a, s in zip(actions, states, strict=True)]
        encoder = module(HERE.parents[3] / 'train_skillVLA/build_data/src/encode_FSQ_skills.py', 'libero_motion_encoder')
        row = dict(run_name=original['run_name'], checkpoint=int(original['epoch_tag'].removeprefix('epoch')),
            model_path=str(model_path), output=str(proxy), collection=str(checkpoint_dir),
            dataset_dir=str(dataset), skillset=str(skillset), action_space='libero_standard',
            levels=list(original['levels']), episode_ids=None,
            coordinate_frame='LIBERO 기록 좌표',
            display_name=original.get('display_name', 'LIBERO 표준 FSQ'), gallery_available=(checkpoint_dir / 'index.html').is_file())
        with threadpool_limits(limits=1):
            continuous = module(DROID / 'continuous_latents.py', 'libero_motion_continuous')
            continuous.ensure(row, model, source, encoder, device)
        del model
        # Validate every gallery clip against the full sealed encoding.
        keys = {(int(ep), int(skill), int(start), int(end)): int(token) for ep, skill, start, end, token
            in zip(arrays['episode_id'], arrays['skill_index'], arrays['frame_start'], arrays['frame_end'], arrays['tokens'], strict=True)}
        records, video_assets = {}, {}
        from evaluate import _EpisodeFrameReader
        reader = _EpisodeFrameReader(dataset)
        reader.materialize_videos = True
        for uid, record in original['records'].items():
            key = tuple(int(record[k]) for k in ['episode_id', 'skill_index', 'frame_start', 'frame_end'])
            if keys.get(key) != int(record['token']):
                raise ValueError(f'Gallery code/interval differs from checkpoint encoding: {uid}')
            ep = key[0]
            if ep not in video_assets:
                video_assets[ep] = reader.browser_video_asset(ep, checkpoint_dir)
            enriched = {**record, **video_assets[ep]}
            video = checkpoint_dir / enriched['video_path']
            if not video.is_file():
                raise FileNotFoundError(video)
            records[uid] = {**enriched, 'video_path': os.path.relpath(video, proxy)}
        core['json_write'](proxy / 'metrics/manifest.json', {**original, 'records': records})
        core['json_write'](proxy / 'evaluation_contract.json', dict(checkpoint_sha256=expected['checkpoint_sha256'], source=expected))
        core['json_write'](proxy / 'evaluation_complete.json', dict(verified=True, source='completed LIBERO replay', skills=len(arrays['tokens'])))
        sweep = original.get('boundary_sweep_path')
        if sweep and Path(sweep).is_file():
            destination = artifacts / 'skill_boundary_jitter_sweep.npz'
            if not destination.exists():
                import shutil
                shutil.copy2(sweep, destination)
        result = core['build_report'](dict(output=str(checkpoint_dir), models=[row]))
        core['json_write'](request, expected)
        return directory / 'index.html'


def standard_report(output_dir=None):
    """One atlas for the actual main PT FSQ, with all original skill videos."""
    import yaml
    sys.path.insert(0, str(HERE))
    from evaluate import _EpisodeFrameReader
    common = ROOT / 'lerobot/skillVLA/libero/configs/train_skillVLA/PT/stage1_common_config.yaml'
    global_config = yaml.safe_load((ROOT / 'lerobot/skillVLA/libero/configs/global_config.yaml').read_text())
    cfg = yaml.safe_load(common.read_text())['dataset']
    built = ROOT / global_config['dataset_root'] / cfg['skillvla_root'] / cfg['source'] / cfg['run']
    provenance = json.loads((built / 'fsq_source.json').read_text())
    model = Path(provenance['source_fsq_model_path'])
    if not model.is_file():
        model = ROOT / global_config['outputs_root'] / 'FSQ' / provenance['source_fsq_run_name'] / f"FSQ_epoch{int(provenance['source_fsq_checkpoint']):04d}.pt"
    if sha(model) != sha(built / 'FSQ.pt'):
        raise ValueError('Main PT copied FSQ and source checkpoint SHA differ')
    print(f'LIBERO main PT source verified: {model}', flush=True)
    dataset, skillset = sources(model)
    output = Path(output_dir or HERE.parent / f"outputs/libero_main_standard_epoch{int(provenance['source_fsq_checkpoint']):04d}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    clean = built / 'skill_latents.npz'
    reader = _EpisodeFrameReader(dataset)
    reader.materialize_videos = True
    records, videos = {}, {}
    with np.load(clean, allow_pickle=False) as z:
        for i in range(len(z['tokens'])):
            ep = int(z['episode_id'][i])
            if ep not in videos:
                videos[ep] = reader.browser_video_asset(ep, output)
            uid = f"ep{ep}_skill{int(z['skill_index'][i])}"
            records[uid] = {key: int(z[key][i]) for key in ['episode_id', 'task_id', 'skill_index', 'frame_start', 'frame_end', 'length']}
            records[uid].update(token=int(z['tokens'][i]), **videos[ep])
    levels = json.loads((model.parent / 'fsq_meta.json').read_text())['fsq_levels']
    print(f'Original video streams linked: {len(videos)} episodes / {len(records)} skills; no re-encoding', flush=True)
    manifest = dict(completed=True, run_name=provenance['source_fsq_run_name'],
        epoch_tag=f"epoch{int(provenance['source_fsq_checkpoint']):04d}", levels=levels, records=records,
        signature=dict(model_path=str(model), latents_path=str(clean), target_task='libero_90',
            main_pt_source=str(built), main_pt_fsq_sha256=sha(model), source_intervals='main_pt_encoded'))
    path = output / 'metrics/manifest.json'; path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    return build_report(path, dataset_dir=dataset, skillset_dir=skillset)


def model_report(model_path, output_dir, *, device='cuda', display_name=None):
    """Analyze every clean skill from a checkpoint's recorded training skillset."""
    import torch
    model = Path(model_path).resolve()
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested for FSQ analysis but no CUDA device is available')
    dataset, skillset = sources(model)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    artifacts = output / 'artifacts'
    artifacts.mkdir(exist_ok=True)
    clean = artifacts / 'skill_latents.npz'
    contract = artifacts / 'encoding_source.json'
    expected = dict(checkpoint_sha256=sha(model), skillset=str(skillset),
                    manifest_sha256=sha(skillset / 'skillset_manifest.json'))
    if clean.exists():
        if not contract.exists() or json.loads(contract.read_text()) != expected:
            raise ValueError('Existing analysis encoding belongs to a different checkpoint or skillset')
    else:
        encoder = module(HERE.parents[3] / 'train_skillVLA/build_data/src/encode_FSQ_skills.py',
                         'libero_atlas_encoder')
        encoder.main(encoder.Args(skills_dir=str(skillset / 'skills'), model_path=str(model),
                                  output_path=str(clean), device=device))
        contract.write_text(json.dumps(expected, indent=2))
    records = {}
    with np.load(clean, allow_pickle=False) as z:
        for i in range(len(z['tokens'])):
            ep, skill = int(z['episode_id'][i]), int(z['skill_index'][i])
            uid = f'ep{ep}_skill{skill}'
            if uid in records:
                raise ValueError(f'Duplicate FSQ skill identity: {uid}')
            records[uid] = {key: int(z[key][i]) for key in
                           ['episode_id', 'task_id', 'skill_index', 'frame_start', 'frame_end', 'length']}
            records[uid]['token'] = int(z['tokens'][i])
    epoch = int(model.stem.removeprefix('FSQ_epoch'))
    levels = json.loads((model.parent / 'fsq_meta.json').read_text())['fsq_levels']
    manifest = dict(completed=True, run_name=model.parent.name, epoch_tag=f'epoch{epoch:04d}',
        levels=levels, records=records, display_name=display_name or model.parent.name,
        signature=dict(model_path=str(model), latents_path=str(clean), source_intervals='training_skillset'))
    path = output / 'metrics/manifest.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    print(f'FSQ motion analysis: {len(records)} skills from {skillset}', flush=True)
    return build_report(path, dataset_dir=dataset, skillset_dir=skillset, device=device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--standard', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--display-name')
    args = parser.parse_args()
    if sum([args.standard, args.manifest is not None, args.model_path is not None]) != 1:
        parser.error('Specify exactly one of --standard, --manifest or --model-path')
    if args.standard:
        print(standard_report(args.output))
    elif args.manifest:
        print(build_report(args.manifest))
    elif args.model_path:
        if args.output is None:
            parser.error('--model-path requires --output')
        print(model_report(args.model_path, args.output, device=args.device, display_name=args.display_name))
    else:
        parser.error('Specify --standard, --manifest or --model-path')
