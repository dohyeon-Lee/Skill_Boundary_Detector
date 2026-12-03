"""Derive a reusable full-corpus FT build from the selected PT codebook/SBD.

Training episode counts are deliberately excluded from this build's identity.
PCA/mean switches describe the complete FT build corpus, not training starts.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal

import yaml

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'lerobot/src/lerobot').is_dir())
CONFIGS = ROOT/'lerobot/skillVLA/droid/configs'
SHARED = ROOT/'lerobot/skillVLA/libero/configs'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def portable(config, path, kind):
    """Remap a recorded other-server path under this checkout's global roots."""
    root = Path(config['project_root'])
    path = Path(path)
    if not path.is_absolute():
        return root/path
    if path.is_relative_to(root):
        return path
    marker = Path(config[kind]).name
    if marker not in path.parts:
        raise ValueError(f'Cannot relocate PT {kind} path: {path}')
    return root/Path(config[kind])/Path(*path.parts[path.parts.index(marker)+1:])


def source_policy(config):
    root = Path(config['project_root'])
    shared = runpy.run_path(str(SHARED/'train_skills/src/train_skills_config.py'))
    # Building labels needs the shared codebook's provenance, not VSA weights.
    # Prefer the selected Predictor so a still-training VSA does not block data
    # preparation. Actual VSA FT independently requires its exact chosen step.
    for role in ('predictor', 'vsa'):
        selector = config.get('warm_start', {}).get(role+'_checkpoint')
        if not selector:
            continue
        if isinstance(selector, dict):
            path = shared['resolve_run_checkpoint'](root/config['outputs_root'],
                'VSA' if role=='vsa' else 'Predictor', selector)
        else:
            path = portable(config, selector, 'outputs_root')
        if path is None:
            continue
        policy = json.loads((path/'config.json').read_text())
        expected = 'skill_expert' if role=='vsa' else 'skill_aux'
        if policy.get('type') != expected:
            raise ValueError(f'{role} warm start must be a {expected} PT checkpoint')
        return path, policy, role
    raise ValueError('Select a PT warm_start.vsa_checkpoint or predictor_checkpoint first')


def references(config):
    """Resolve original FSQ weights and their exact SBD provenance, by hash."""
    root = Path(config['project_root'])
    prior, policy, role = source_policy(config)
    identity = policy.get('skill_code_space_id')
    fsq_root = root/config['outputs_root']/'FSQ'
    pt_build = portable(config,policy['fsq_path'],'dataset_root').parent/'build_contract.json'
    build_contract = json.loads(pt_build.read_text())
    if build_contract.get('fsq_sha256') != identity:
        raise ValueError('PT build and checkpoint disagree about their FSQ code space')
    if build_contract.get('tcp_offset_m') != [0.,0.,.15] or build_contract.get('spatial_frame') != 'tcp':
        raise ValueError('FT calibrated targets require the corrected TCP150 PT build')
    contract_hash = build_contract['fsq_training_contract_sha256']
    candidates = [p for p in sorted(fsq_root.glob('*/FSQ_epoch*.pt'))
                  if (fsq_root/'.contracts'/(p.parent.name+'.json')).is_file()
                  and sha(fsq_root/'.contracts'/(p.parent.name+'.json'))==contract_hash]
    matches = [p for p in candidates if sha(p)==identity]
    if not matches:
        raise ValueError(f'Original PT FSQ checkpoint with SHA {identity} and matching training contract is missing')
    # Byte-identical mirrors are interchangeable only with the same pinned
    # training contract; never substitute another dataset's FSQ by run label.
    weights = matches[0]
    contract = fsq_root/'.contracts'/(weights.parent.name+'.json')
    saved = json.loads(contract.read_text())
    dataset_name = Path(saved['dataset']).name
    skillset = root/config['dataset_root']/'FSQ_dataset'/dataset_name/'FSQ_inputs'/saved['skillset_seg_name']/'skillset'
    manifest = skillset/'skillset_manifest.json'
    if sha(manifest) != saved['skillset_manifest_sha256']:
        raise ValueError('Original PT SBD manifest changed since FSQ training')
    if not (skillset/'.complete').is_file():
        raise FileNotFoundError(f'Original PT SBD is incomplete: {skillset}')
    return dict(prior=str(prior), role=role, policy=policy, fsq=str(weights),
                source_skillset=str(skillset), manifest=json.loads(manifest.read_text()),
                manifest_sha256=sha(manifest), contract=str(contract))


def choices(data):
    result = {key:str(data.get(key, 'pt')).lower() for key in ('pca_source','mean_source')}
    if any(value not in {'pt','ft'} for value in result.values()):
        raise ValueError('dataset.pca_source and mean_source must be pt|ft')
    if data.get('prepare_selected', False):
        raise ValueError('DROID FT builds the complete corpus once; select training episodes with n_episodes/episode_ids')
    return result


def plan(config):
    root = Path(config['project_root'])
    ref = references(config)
    selected = choices(config.get('dataset', {}))
    manifest = ref['manifest']
    action, probe, detector = (manifest[key] for key in ('action','probe','detector'))
    policy_path = portable(config, manifest['policy_path'], 'outputs_root')
    if not (policy_path/'config.json').is_file():
        raise FileNotFoundError(f'Original PT SBD DP checkpoint is missing: {policy_path}')
    source = Path(ref['source_skillset'])
    recipe = {**config, 'mode':'pt', 'skillset_mode':manifest['mode'],
              'dp_run_name':policy_path.parents[2].name, 'dp_checkpoint':policy_path.parent.name,
              'skillset_action_mode':action['mode'], 'initial_mask':detector['initial_mask_frames']>0,
              'skillset_gripper_mode':action['gripper_mode'],
              'skillset_gripper_indices':action['gripper_indices'],
              'skillset_gripper_values':action['gripper_values'],
              'skillset_gripper_threshold':action['gripper_threshold'],
              'skillset_relative_exclude_joints':action['relative_exclude_joints'],
              'skillset_boundary_threshold_mode':'global_mean', 'skillset_single_gpu_workers':8,
              'skillset_cpus_per_task':16}
    for origin,dest in dict(count='probe_count',alpha='probe_alpha',pca_variance='pca_variance',
            pca_stride='pca_stride',exclude_indices='probe_exclude_indices',generation='probe_generation',
            gaussian_sampling='gaussian_sampling',gaussian_include_mean='gaussian_include_mean',
            gaussian_seed='gaussian_seed',denoise_steps='denoise_steps',denoise_output='denoise_output').items():
        recipe['skillset_'+dest] = probe[origin]
    for origin,dest in dict(eval_at_step='dn_step',n_gmm_components='n_gmm',replan_interval='replan_interval',
            smooth_window='smooth_window',savgol_polyorder='savgol_polyorder',nms_dist='nms_dist',
            min_skill_len='min_skill_len',min_skills='min_skills',score_metric='score_metric',
            score_power='score_power',gmm_covariance='gmm_covariance',gmm_n_init='gmm_n_init',
            gmm_max_iter='gmm_max_iter',gmm_weighted='gmm_weighted',min_effective_samples='min_effective_samples',
            terminal_mask_frames='terminal_mask_frames',terminal_mask_mode='terminal_mask_mode',
            terminal_release_pre_offset_frames='terminal_release_pre_offset_frames').items():
        recipe['skillset_'+dest] = detector[origin]
    proof = dict(manifest_sha256=ref['manifest_sha256'], **selected)
    if selected['pca_source']=='pt':
        pca = source/probe['pca_artifact']
        proof['pca_sha256'] = sha(pca)
        recipe.update(skillset_pca_reference_path=str(pca),skillset_pca_reference_sha256=proof['pca_sha256'])
    else:
        recipe.update(skillset_pca_reference_path='',skillset_pca_reference_sha256='')
    if selected['mean_source']=='pt':
        threshold = source/'global_boundary_threshold.json'
        proof['threshold_sha256'] = sha(threshold)
        threshold_data = json.loads(threshold.read_text())
        recipe.update(skillset_global_threshold_source=str(threshold),
                      skillset_boundary_threshold_scale=threshold_data['boundary_threshold_scale'])
    else:
        recipe.update(skillset_global_threshold_source='',skillset_boundary_threshold_scale=1.0)
    tag = f"pc{selected['pca_source']}_mean{selected['mean_source']}"
    digest = hashlib.sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest()[:10]
    recipe['skillset_output_suffix'] = f'_ft_{tag}_{digest}'
    shared = runpy.run_path(str(SHARED/'train_skills/src/train_skills_config.py'))
    sbd = shared['build_data_settings'](recipe)
    levels = ''.join(map(str,ref['policy']['skill_fsq_levels']))
    name = f"FSQ{levels}_{json.loads(Path(ref['contract']).read_text())['fsq_action_space']}_{int(Path(ref['fsq']).stem.removeprefix('FSQ_epoch'))}_ft_tcp150_{tag}_{digest}"
    output = root/config['dataset_root']/config.get('dataset',{}).get('skillvla_root','skillvla')/config['target_dataset']/name
    return dict(references=ref,choices=selected,proof=proof,recipe=recipe,
        sbd={k:str(v) if isinstance(v,Path) else v for k,v in sbd.items()},
        output_name=name,output=str(output),build_scope='all_dataset_episodes',
        cpus=sbd['skillset_cpus_per_task'],memory=sbd['skillset_mem'],time=sbd['skillset_time'])


def encoding_config(config, resolved):
    result = copy.deepcopy(config)
    result['dataset'].update(run=resolved['output_name'],n_episodes='all',episode_ids=[])
    result['build'] = dict(fsq_checkpoint=resolved['references']['fsq'],skillset=resolved['sbd']['skillset_dir'],
        reference_checkpoint=resolved['references']['prior'],reference_component=resolved['references']['role'])
    return result


def materialized_config(config):
    resolved = plan(config)
    output = Path(resolved['output'])
    if not (output/'build_verified.json').is_file():
        raise FileNotFoundError(f'FT dataset is not built yet: {output}. Run FT/prepare_dataset.sh first.')
    saved = json.loads((output/'build_verified.json').read_text())
    if not saved.get('verified') or saved.get('contract_sha256') != sha(output/'build_contract.json'):
        raise ValueError(f'FT build completion proof is invalid: {output}')
    result = copy.deepcopy(config)
    result['dataset']['run'] = resolved['output_name']
    source = Path(resolved['references']['source_skillset'])
    prior_fsq = portable(config,resolved['references']['policy']['fsq_path'],'dataset_root')
    result['ft_reference_inputs'] = [resolved['references']['fsq'],resolved['references']['contract'],
        str(prior_fsq),str(prior_fsq.parent/'build_contract.json'),
        str(prior_fsq.parent/'build_verified.json'),str(source/'skillset_manifest.json'),
        str(source/'.complete'),str(Path(resolved['sbd']['dp_policy_path'])/'config.json')]
    for key in ('skillset_pca_reference_path','skillset_global_threshold_source'):
        if resolved['sbd'].get(key):
            result['ft_reference_inputs'].append(resolved['sbd'][key])
    return result


def prepare(config, resolved):
    """Run existing episode workers once; encode only after complete SBD."""
    import fcntl
    import pandas as pd
    out = Path(resolved['output'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_name('.'+out.name+'.prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sbd = resolved['sbd']
        if not Path(sbd['skillset_done_path']).is_file():
            runtime = out.parent/('.'+out.name+'.preparation')
            runtime.mkdir(exist_ok=True)
            config_path = runtime/'sbd.yaml'
            config_path.write_text(yaml.safe_dump(resolved['recipe'],sort_keys=False))
            tasks = pd.read_parquet(Path(sbd['raw_dataset_dir'])/'meta/tasks.parquet').reset_index()
            frames = pd.concat([pd.read_parquet(p,columns=['episode_index']) for p in
                (Path(sbd['raw_dataset_dir'])/'meta/episodes').rglob('file-*.parquet')])
            env = dict(os.environ, **{k.upper():str(v).lower() if isinstance(v,bool) else ','.join(map(str,v)) if isinstance(v,list) else str(v) for k,v in sbd.items()})
            env.update(TRAIN_SKILLS_CONFIG=str(config_path),TRAIN_DATA='',
                       LIBERO_SINGLE_GPU_BUILD='true',
                       LIBERO_EXPECTED_EPISODES=str(len(frames)),
                       LIBERO_TASK_INDICES_JSON=json.dumps(sorted(map(int,tasks.task_index.unique()))))
            for key in ('DROID_SELECTION_PATH','DROID_SELECTION_SHA256','DROID_SELECTED_EPISODES'):
                env.pop(key,None)
            if sbd.get('droid_selection_sha256'):
                groups = runpy.run_path(str(CONFIGS/'src/dataset_groups.py'))
                selection = groups['select'](resolved['recipe'],sbd['raw_dataset_dir'])
                if selection['selection_sha256'] != sbd['droid_selection_sha256']:
                    raise ValueError('DROID FT group selection changed after preflight')
                selection_path = runtime/'dataset_selection.json'
                groups['write_selection'](selection_path,selection)
                env.update(DROID_SELECTION_PATH=str(selection_path),
                           LIBERO_EXPECTED_EPISODES=str(len(selection['episode_ids'])))
            # Reuse the same validated per-episode worker tree, cancellation and OOM handling.
            runner = runpy.run_path(str(SHARED/'train_skills/build_data/src/run_single_gpu_workers.py'))
            builder = runner['LIBEROSharedGPUBuilder'](env,log_dir=runtime/'logs')
            previous = {}
            for signum in (signal.SIGTERM,signal.SIGINT):
                previous[signum] = signal.signal(signum,lambda *_:builder.stop('FT preparation interrupted'))
            try:
                builder.run()
            finally:
                builder.stop()
                for signum,handler in previous.items():
                    signal.signal(signum,handler)
        return encoding_config(config,resolved)
