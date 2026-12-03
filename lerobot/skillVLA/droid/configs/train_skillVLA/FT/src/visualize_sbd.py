"""CPU-only FT SBD gallery plus a saved-target external/wrist inspection movie."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import yaml
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'lerobot/src/lerobot').is_dir())
CONFIGS = ROOT/'lerobot/skillVLA/droid/configs'
FT = Path(__file__).resolve().parents[1]
SHARED = ROOT/'lerobot/skillVLA/libero/configs'
DATA = runpy.run_path(str(FT/'src/data.py'))
TRAIN = runpy.run_path(str(CONFIGS/'train_skills/src/train_skills_config.py'))


def selection(common_path, *, selected=False):
    config = TRAIN['load_config'](common_path)
    resolved = DATA['plan'](config)
    run = Path(resolved['output'])
    builder = runpy.run_path(str(CONFIGS/'train_skillVLA/build_data/src/build_dataset.py'))
    builder['verify'](run)
    shared = runpy.run_path(str(SHARED/'train_skillVLA/FT/src/visualize_sbd.py'))
    raw = Path(resolved['sbd']['raw_dataset_dir'])
    with np.load(run/'skill_latents.npz',allow_pickle=False) as arrays:
        bounds = {key:arrays[key].copy() for key in ('episode_id','task_id','skill_index','frame_start','frame_end','tokens')}
    build = dict(label=f"PCA {resolved['choices']['pca_source'].upper()} · mean {resolved['choices']['mean_source'].upper()}",
        run=run,skillset=Path(resolved['sbd']['skillset_dir']),raw=raw,
        manifest=json.loads((Path(resolved['sbd']['skillset_dir'])/'skillset_manifest.json').read_text()),
        metadata=shared['episode_metadata'](raw),bounds=bounds,
        info=json.loads((run/'skillvla/meta/info.json').read_text()))
    episodes = sorted(map(int,np.unique(bounds['episode_id'])))
    if selected:
        loader = runpy.run_path(str(SHARED/'train_skills/src/train_skills_config.py'))
        ids = loader['resolve_training_episodes'](config,run/'skillvla')
        if ids is not None:
            episodes = [ep for ep in episodes if ep in ids]
    groups,ordinals = [],{}
    for ep in episodes:
        result = shared['saved_episode'](build,ep)
        task = result['task_id'];ordinal=ordinals.get(task,0);ordinals[task]=ordinal+1
        groups.append(dict(episode_id=ep,original=[raw.name,ep],task_id=task,task_episode=ordinal,
                           reference=result,variants=[result]))
    output = FT/'outputs'/('sbd_preview_'+raw.name+'_'+run.name+('_selected' if selected else ''))
    plan = dict(config=str(common_path),output=str(output),episodes=episodes,
        scope='selected' if selected else 'source',reuse_source_videos=True,
        title=f'DROID FT SBD · {len(episodes)} episodes',**resolved['choices'])
    return plan,build,[build],groups,shared


def run(common_path, episode_id, *, selected=False, dry_run=False):
    plan,reference,builds,groups,shared=selection(common_path,selected=selected)
    print(json.dumps(plan,indent=2),flush=True)
    if dry_run:
        return Path(plan['output'])
    shared['render'](plan,reference,builds,groups)
    output=Path(plan['output'])
    movie_config=output/'target_movie.yaml'
    movie_config.write_text(yaml.safe_dump(dict(dataset_build=str(reference['run']),
        episode_id=episode_id,target_mode='recorded_training',tcp_offset_m=[0.,0.,.15]),sort_keys=False))
    path=CONFIGS/'train_skillVLA/build_data/eval/src/visualize_video.py'
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('droid_ft_saved_target_movie',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    movie=module.run(movie_config)
    page=output/'index.html'
    link=os.path.relpath(movie/'index.html',output)
    content=page.read_text().replace('</h1>',f'</h1><p><a href="{link}">Episode {episode_id}: 현재 EEF · 종료 UV · External/Wrist patch 영상</a></p>',1)
    page.write_text(content)
    (output/'evaluation_complete.json').write_text(json.dumps(dict(verified=True,episodes=len(groups),
        source_build=str(reference['run']),target_movie=str(movie/'index.html'),
        source_videos_reencoded=False,annotated_movie_created=True,gpu_used=False),indent=2)+'\n')
    print('FT SBD + target movie: '+str(page),flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--episode-id',type=int)
    parser.add_argument('--selected-episodes','--target',action='store_true')
    parser.add_argument('--all-episodes',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    defaults=yaml.safe_load((FT/'visualize_config.yaml').read_text())
    common=args.config or FT/defaults['common_config']
    episode=defaults['episode_id'] if args.episode_id is None else args.episode_id
    if episode<0:
        parser.error('episode-id must be nonnegative')
    run(common,episode,selected=args.selected_episodes,dry_run=args.dry_run)


if __name__=='__main__':
    main()
