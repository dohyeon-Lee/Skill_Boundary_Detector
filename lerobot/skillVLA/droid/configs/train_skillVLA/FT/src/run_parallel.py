"""DROID FT: freeze, validate shared raw signals, then submit enabled recipes."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import runpy
import sys
import uuid

import yaml

FT = Path(__file__).resolve().parents[1]
CONFIGS = FT.parents[1]
ROOT = next(p for p in FT.parents if (p/'lerobot/src/lerobot').is_dir())
SHARED = ROOT/'lerobot/skillVLA/libero/configs'
HELPERS = runpy.run_path(str(SHARED/'train_skillVLA/FT/src/run_parallel.py'))
PI05 = runpy.run_path(str(CONFIGS/'train_pi05/PT/src/train_pi05_config.py'))
COMPONENTS = {
    'pi05': (CONFIGS/'train_pi05/FT', 'pi05_FT_config.yaml', 'TRAIN_PI05_CONFIG', None),
    'vsa': (FT/'VSA', 'vsa_ft_config.yaml', 'NEWTASK_FT_VSA_CONFIG',
            SHARED/'train_skillVLA/FT/VSA/src/newtask_ft_vsa_config.py'),
    'predictor': (FT/'Predictor', 'predictor_ft_config.yaml', 'SKILL_AUX_TRAIN_CONFIG',
                  SHARED/'train_skillVLA/PT/src/auxiliary/auxiliary_train_config.py'),
}


def signals(dataset, episodes, *, raw=False):
    """Hash the selected 15Hz joint commands/states, not FSQ/EEF auxiliary labels."""
    import numpy as np
    import pandas as pd
    dataset = Path(dataset)
    frames = pd.concat([pd.read_parquet(p) for p in sorted((dataset/'data').rglob('*.parquet'))], ignore_index=True)
    if episodes is not None:
        frames = frames[frames.episode_index.isin(episodes)]
    if frames.empty or frames.duplicated(['episode_index', 'frame_index']).any():
        raise ValueError(f'Empty or duplicate training frames: {dataset}')
    frames = frames.sort_values(['episode_index', 'frame_index'])
    ids = sorted(map(int, frames.episode_index.unique()))
    if episodes is not None and ids != sorted(episodes):
        raise ValueError(f'Selected episodes are missing: {dataset}')
    info = json.loads((dataset/'meta/info.json').read_text())
    if info['fps'] != 15:
        raise ValueError('Parallel DROID FT requires the same 15Hz data')
    values = {key: np.asarray(frames[key].tolist(), dtype='<i8') for key in ('episode_index', 'frame_index', 'task_index')}
    def array(key):
        return np.asarray(frames[key].tolist(), dtype='<f4').reshape(len(frames), -1)
    if raw:
        key = ('derived.action.joint_velocity' if not info.get('droid', {}).get('commanded_joint_velocity_available', True)
               else 'source.action.joint_velocity')
        values['action'] = np.c_[array(key), array('source.action.gripper_position')]
        values['observation.state'] = np.c_[array('observation.states.joint_state'), array('observation.states.gripper_state')]
    else:
        values.update(action=array('action'), **{'observation.state': array('observation.state')})
    digest = hashlib.sha256()
    for key, value in values.items():
        if not np.isfinite(value).all():
            raise ValueError(f'Nonfinite {key}: {dataset}')
        value[value == 0] = 0
        digest.update(key.encode());digest.update(str(value.shape).encode());digest.update(value.tobytes())
    return dict(episodes=ids, frames=len(frames), signals_sha256=digest.hexdigest())


def prepare(common_path, bundle, env):
    common = HELPERS['read_yaml'](common_path)
    active = HELPERS['training_destinations'](common)
    # Reject destinations before any training is submitted.
    for entry in active.values():
        if entry['target'] == 'runpod':
            raise ValueError('DROID parallel FT supports slurm, yonsei or an existing lab allocation')
    bundle.mkdir(parents=True, exist_ok=False)
    HELPERS['freeze_layers'](common_path, bundle)
    PI05['GROUPS']['freeze'](bundle/'global_config.yaml')
    layer = {k: v for k, v in common.items() if k != 'parallel_training'}
    jobs, selections = [], []
    for name, (directory, filename, variable, resolver) in COMPONENTS.items():
        if name not in active:
            continue
        component = HELPERS['read_yaml'](directory/filename)
        if name == 'pi05':
            # Explicit flattened recipe: independent of future common YAML edits.
            base = PI05['GLOBAL']['load_global_config'](bundle/'global_config.yaml', resolve_dataset=False)
            base.update(component)
            cfg = PI05['apply_common'](base, common)
            cfg = {key: value for key, value in cfg.items() if key in component or key in
                   ('dataset', 'ft_episode_selection', 'pretrained_model', 'dataset_root', 'outputs_root')}
        else:
            cfg = HELPERS['merge'](layer, component)
        cfg.pop('newtask_ft_common', None)
        cfg.pop('stage1_common', None)
        cfg = HELPERS['apply_training_overrides'](common, name, cfg)
        path = bundle/filename
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        if name == 'pi05':
            plan = PI05['resolve'](PI05['load_config'](path))
            if plan['missing_prerequisites']:
                raise FileNotFoundError('pi05 prerequisites missing: '+', '.join(plan['missing_prerequisites']))
            if plan['action_space'] != 'joint_velocity':
                raise ValueError('Common-data comparison requires pi05 joint_velocity, matching SkillVLA')
            cfg['pretrained_model'] = plan['pretrained_model']
            checkpoint, output = plan['pretrained_model'], plan['output']
            selected = signals(plan['source_dataset'], plan['episode_ids'], raw=True)
        else:
            settings = HELPERS['resolve_script'](resolver, path, env)
            HELPERS['pin_checkpoint'](name, cfg, settings)
            checkpoint, output = settings[name+'_checkpoint_path'], settings['output_dir']
            ids = settings['dataset_episodes']
            ids = json.loads(ids) if isinstance(ids, str) else ids
            selected = signals(settings['skillvla_dataset_dir'], ids)
        selections.append(selected)
        if selected != selections[0]:
            raise ValueError('Enabled recipes resolved different episode IDs/action/state signals; no jobs submitted')
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        jobs.append(dict(component=name, target=active[name]['target'], script=str(directory/'submit_train.sh'),
                         args=HELPERS['target_args'](active[name]['target']), config_variable=variable,
                         config=str(path), checkpoint=str(checkpoint), output=str(output)))
    return dict(common_config=str(common_path), selection=selections[0], jobs=jobs,
                data_verified=True, training_submitted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=FT/'newtask_ft_common_config.yaml')
    parser.add_argument('--plan', action='store_true', help='Freeze/preflight only; no GPU or training submission')
    args = parser.parse_args()
    bundle = FT/'.parallel_runs'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
    env = HELPERS['launch_environment']()
    try:
        manifest = prepare(args.config.resolve(), bundle, env)
        (bundle/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(json.dumps(manifest, indent=2), flush=True)
        print('Manifest: '+str(bundle/'manifest.json'), flush=True)
        return 0 if args.plan else HELPERS['submit'](manifest, bundle, env)
    except (OSError, ValueError, KeyError) as error:
        print('DROID parallel FT failed: '+str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
