"""Build missing SBD preview inputs in one GPU job, then render HTML; never train."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import uuid

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selected_ft_data as selected
import visualize_sbd as preview

parallel = selected.parallel


def description(config_path, *, target=False, compare_builds=False):
    raw = parallel.read_yaml(config_path)
    cfg = preview._merge_global(config_path, {'dataset': raw['dataset']})
    data = deepcopy(cfg['dataset'])
    choices = selected.build_choices(data)
    source = Path(cfg['project_root']) / cfg['dataset_root'] / data['source']
    subset = selected.selection_spec(cfg) if target and data.get('prepare_selected', False) else None
    if subset:
        recipe = subset['build_recipe']
        data.update(source=subset['subset_name'], prepare_selected=False, n_episodes=1,
                    episode_ids=[], combination_id=[])
    else:
        recipe = parallel.read_yaml(selected.BUILD / 'train_skillVLA_config.yaml')
        recipe.update(source_dataset=data['source'], PCA=choices['pca_source'],
                      skillvla_data_mode=choices['mode'], cleanup_intermediate=False,
                      skillvla_dataset_root=data.get('skillvla_root', 'skillvla'))
        recipe.pop('skillvla_output_suffix', None)
    data['run'] = choices['run_tag']
    recipe['skillset_single_gpu_workers'] = max(1, int(recipe.get('skillset_single_gpu_workers', 1)))
    if not target:
        data.update(prepare_selected=False, n_episodes='all', episode_ids=[])
    for key in ('project_root', 'dataset_root', 'outputs_root'):
        recipe[key] = cfg[key]
    return dict(raw=raw, cfg=cfg, data=data, choices=choices, recipe=recipe, subset=subset,
                raw_source=source, target=target, compare_builds=compare_builds)


def native_settings(desc):
    helper = selected.BUILD / 'src/train_skillVLA_config.py'
    settings = runpy.run_path(str(helper))['build_settings']({**desc['cfg'], **desc['recipe']})
    if settings['run_tag'] != desc['data']['run']:
        raise ValueError(f"Configured FSQ family does not match native build: {settings['run_tag']}")
    return settings


def resolved_settings(config_path, *, target=False, compare_builds=False):
    """Native build inputs plus this report's destination for Yonsei staging/collection."""
    desc = description(config_path, target=target, compare_builds=compare_builds)
    settings = native_settings(desc)
    # A selected raw corpus is created on the worker. Transfer its original
    # source, not a nonexistent alias, and retain all native DP/FSQ/PT inputs.
    settings['preview_raw_source'] = desc['raw_source']
    comparisons = desc['raw'].get('sbd_preview', {}).get('builds', []) if compare_builds else []
    settings['output_dir'] = preview.output_path(desc['data'], comparisons)
    episodes = None
    if desc['subset']:
        episodes = desc['subset']['source_episode_ids']
    elif target:
        episodes = preview.resolve_training_episodes(desc['cfg'], desc['raw_source'])
    settings['n_episodes'] = (len(episodes) if episodes is not None
                            else len(preview.episode_metadata(desc['raw_source'])))
    if compare_builds:
        root = Path(desc['cfg']['project_root']) / desc['cfg']['dataset_root']
        settings['preview_comparisons'] = [
            {'raw': root / item['source'],
             'saved_labels': root / desc['data'].get('skillvla_root', 'skillvla') / item['source'] / item['run'],
             'saved_curves': root / desc['data'].get('skillvla_root', 'skillvla') / item['source'] / '_work'}
            for item in comparisons]
    return settings


def prepare(config_path, *, target=False, compare_builds=False, bundle=None):
    desc = description(config_path, target=target, compare_builds=compare_builds)
    bundle = bundle or parallel.FT / '.parallel_runs' / ('preview-' + datetime.now().strftime('%Y%m%d-%H%M%S')
                                                        + '-' + uuid.uuid4().hex[:8])
    bundle.mkdir(parents=True)
    parallel.freeze_layers(config_path, bundle)
    # Freeze native recipe/profile roots before queueing, and never resolve
    # unrelated VSA/Predictor warm-start checkpoints for a CPU/GPU preview.
    frozen = {**desc['raw'], 'dataset': desc['data']}
    render_config = bundle / 'preview_config.yaml'
    render_config.write_text(yaml.safe_dump(frozen, sort_keys=False, allow_unicode=True))
    build_config = bundle / 'train_skillVLA_config.yaml'
    build_config.write_text(yaml.safe_dump(desc['recipe'], sort_keys=False, allow_unicode=True))
    settings = parallel.resolve_script(selected.BUILD / 'src/train_skillVLA_config.py', build_config,
        {**os.environ, 'SBD_GLOBAL_CONFIG': str(bundle / 'global_config.yaml')})
    if settings['run_tag'] != desc['data']['run']:
        raise ValueError('The frozen preview recipe resolves to a different run')
    destination = (os.environ.get('SBD_SRUN_JOB_ID') or
                   ('slurm' if os.environ.get('SBD_REMOTE_ACTIVE') == '1' else
                    desc['raw'].get('selected_data_build', {}).get('target', 'slurm')))
    args = parallel.target_args(destination)
    if args in (['--yonsei'], ['--runpod']):
        raise ValueError('Use visualize_sbd.sh --yonsei for remote preview builds, or --JOB_ID for a lab GPU')
    spec = dict(desc['subset'] or {})
    spec.pop('build_recipe', None)
    spec.update(target=destination, args=args, preview_config=str(render_config),
        selected_episodes=target, compare_builds=compare_builds,
        build_config=str(build_config), build_run=str(settings['skillvla_run_dir']),
        pca_file=str(Path(settings['skillset_dir']) / 'action_probe_pca.npz'),
        pca_source=desc['choices']['pca_source'], mean_source=desc['choices']['mean_source'],
        pca_reference_sha256=settings['skillset_pca_reference_sha256'],
        mean_reference=settings['skillset_global_threshold_source'],
        build_settings={key: settings['skillvla_' + key] for key in
                        ['partition', 'qos', 'gres', 'cpus_per_task', 'mem', 'time', 'nodelist', 'exclude_nodes']})
    selected.write_json(bundle / 'preparation.json', spec)
    return spec, bundle


def submit(config_path, *, target=False, compare_builds=False):
    spec, bundle = prepare(config_path, target=target, compare_builds=compare_builds)
    print(f'Build/HTML record: {bundle}', flush=True)
    return selected.submit_preparation(spec, bundle, {**os.environ, 'FT_PREPARATION_KIND': 'preview'})


def run(bundle):
    spec = json.loads((bundle / 'preparation.json').read_text())
    status = bundle / 'preparation_status.json'
    try:
        if not os.environ.get('SLURM_JOB_ID'):
            raise ValueError('Preview builds must run inside their submitted Slurm GPU job')
        directory = Path(spec.get('subset_dir', spec['build_run']))
        directory.parent.mkdir(parents=True, exist_ok=True)
        with (directory.parent / ('.' + directory.name + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if spec.get('subset_dir'):
                selected.write_json(status, {'state': 'PREPARING_RAW', 'training_submitted': False})
                selected.materialize_raw(spec)
            selected.write_json(status, {'state': 'BUILDING_LABELS', 'training_submitted': False})
            env = {**os.environ, 'TRAIN_SKILLVLA_CONFIG': spec['build_config'],
                   'SBD_GLOBAL_CONFIG': str(bundle / 'global_config.yaml')}
            env.pop('SOURCE_DATA', None)
            env.pop('SKILLVLA_ENV_SNAPSHOT', None)
            subprocess.run(['bash', str(selected.BUILD / 'submit_build_all.sh')],
                           cwd=selected.BUILD, env=env, check=True)
            if spec.get('subset_dir'):
                selected.verify_build(spec)
        selected.write_json(status, {'state': 'RENDERING', 'training_submitted': False})
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        plan, reference, builds, groups = preview.selection(Path(spec['preview_config']),
            selected_episodes=spec['selected_episodes'], compare_builds=spec['compare_builds'])
        if spec.get('render_output'):
            plan['output'] = spec['render_output']
        preview.render(plan, reference, builds, groups)
        selected.write_json(status, {'state': 'COMPLETED', 'training_submitted': False,
                                     'html': str(Path(plan['output']) / 'index.html')})
        return 0
    except Exception as error:
        selected.write_json(status, {'state': 'FAILED', 'reason': str(error), 'training_submitted': False})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    raise SystemExit(run(parser.parse_args().bundle.resolve()))
