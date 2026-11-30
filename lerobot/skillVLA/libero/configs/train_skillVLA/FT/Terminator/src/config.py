"""Resolve a fixed-VSA Term retrofit without touching the normal PT/FT recipes."""
from __future__ import annotations

import argparse
import copy
from dataclasses import fields
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'lerobot/src/lerobot').is_dir())
sys.path.insert(0, str(ROOT / 'lerobot/src'))
WORKFLOW = ROOT / 'lerobot/skillVLA/libero/configs/train_skillVLA'
spec = importlib.util.spec_from_file_location('_retrofit_vsa_config', WORKFLOW / 'FT/VSA/src/newtask_ft_vsa_config.py')
FT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FT)
from train_skills_config import load_config, print_shell  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'terminator_ft_config.yaml'


def resolve(path=DEFAULT_CONFIG):
    recipe = load_config(path)
    if recipe.get('skillvla_backbone', 'pi05') != 'pi05':
        raise ValueError('This legacy-VSA retrofit currently supports pi05 only.')
    mode = recipe['training_mode']
    if mode not in {'pt_then_ft', 'ft_only'}:
        raise ValueError('training_mode must be pt_then_ft|ft_only')
    checkpoint = FT._checkpoint_dir(Path(recipe['project_root']),
                                   Path(recipe['project_root']) / recipe['outputs_root'],
                                   recipe['warm_start']['vsa_checkpoint'])
    source = json.loads((checkpoint / 'config.json').read_text())
    from lerobot.configs.uv_fullskill import DUAL_BOTTLENECK_NOPROPRIO_LABEL
    if (source.get('architecture_label') != DUAL_BOTTLENECK_NOPROPRIO_LABEL
            or source.get('vlm_termination_enabled', False)
            or source.get('termination_only_training', False)):
        raise ValueError('Select the original nonproprio VSA without integrated termination.')
    if source.get('skillvla_backbone', 'pi05') != 'pi05':
        raise ValueError('The selected VSA is not pi05.')
    if source.get('newtask_ft_dsbc_enabled', False) or source.get('newtask_joint_enabled', False):
        raise ValueError('Select a standalone VSA without DSBC/joint adapters.')
    schedule = recipe['training']['schedule']
    phases = ['pt', 'ft'] if mode == 'pt_then_ft' else ['ft']
    resolved = {}
    for phase in phases:
        cfg = copy.deepcopy(recipe)
        cfg['stage1_component'] = 'VSA'
        cfg['dataset'] = cfg['datasets'][phase]
        cfg['adaptation'] = {'freeze_expert': True, 'skill_flow_loss': False,
                             'visual_aux_loss': False, 'termination_loss': True}
        cfg['training']['schedule']['steps'] = int(schedule[phase + '_steps'])
        resolved[phase] = FT.build_settings(cfg)
        if resolved[phase]['num_gpus'] != 1:
            raise ValueError('Term retrofit currently requires dataloader.gpus: 1')
    # Resource/logging changes can resume the same experiment; source/data,
    # objective and optimizer/schedule changes select another output instead.
    identity = {key: recipe[key] for key in ('warm_start', 'training_mode', 'datasets', 'termination')}
    identity['training'] = {key: recipe['training'][key] for key in ('optimizer', 'schedule')}
    identity['transition_randomization'] = {
        key: value for key, value in source.items() if key.startswith('transition_jitter_')}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:10]
    _, source_step = FT._checkpoint_run_and_step(checkpoint)
    name = f'separate_vsa{source_step}_termbn_{mode}_{digest}'
    outputs = Path(recipe['project_root']) / recipe['outputs_root'] / 'skillVLA_FT'
    output = outputs / 'Terminator' / name
    for phase, settings in resolved.items():
        # Normal FT evaluation selects this compact save via vsa_dir; its
        # loader composes the referenced fixed VSA with the new Term branch.
        settings['output_dir'] = outputs / 'VSA' / (name + '_' + phase)
        settings['run_name'] = name + '_' + phase
    return recipe, source, checkpoint, resolved, output


def pipeline(recipe, source, settings, checkpoint):
    from lerobot.configs.default import DatasetConfig, WandBConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.skill_expert.configuration_skill_expert import SkillExpertConfig
    from lerobot.policies.skill_expert.termination_adapter import portable_base

    names = {f.name for f in fields(SkillExpertConfig) if f.init}
    params = {k: v for k, v in SkillExpertConfig._migrate_legacy_config(copy.deepcopy(source)).items() if k in names}
    for group in ('input_features', 'output_features'):
        params[group] = {key: PolicyFeature(FeatureType(value['type']), tuple(value['shape']))
                         for key, value in params[group].items()}
    from lerobot.configs.types import NormalizationMode
    params['normalization_mapping'] = {key: NormalizationMode(value)
                                       for key, value in params['normalization_mapping'].items()}
    params['optimizer_betas'] = tuple(params['optimizer_betas'])
    for key in ('fsq_path', 'dino_model_path', 'tokenizer_path'):
        params[key] = str(settings[key])
    # Normalization and every VSA architectural/conditioning setting stay
    # source-owned. Only the new branch and training controls are added.
    params.update(termination_only_training=True, vlm_termination_enabled=True,
                  termination_base_checkpoint=portable_base(settings['vsa_checkpoint_path']),
                  vlm_termination_loss_weight=1.0, newtask_ft_enabled=True,
                  pretrained_path=str(checkpoint), device='cuda', push_to_hub=False,
                  optimizer_lr=settings['lr'], scheduler_mode=settings['scheduler_mode'],
                  scheduler_warmup_steps=settings['scheduler_warmup_steps'],
                  scheduler_decay_steps=settings['scheduler_decay_steps'],
                  vsa_debug_steps=0, vsa_debug_schedule=[], compile_model=False)
    for key in ('target_sigma', 'positive_weight', 'post_end_steps'):
        params['vlm_termination_' + key] = recipe['termination'][key]
    # Inherit transition randomization, including gripper preservation, from
    # the frozen VSA. Never import a caller's DROID/other workflow switches.
    for key in ('gradient_checkpointing', 'vlm_checkpointing', 'vision_checkpointing',
                'action_expert_checkpointing', 'skill_planner_checkpointing'):
        value = settings[key]
        params[key] = json.loads(value) if isinstance(value, str) else value
    cfg = SkillExpertConfig(**params)
    return TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=settings['repo_id'], root=str(settings['skillvla_dataset_dir']),
                              episodes=json.loads(settings['dataset_episodes']), video_backend='pyav'),
        policy=cfg, output_dir=settings['output_dir'], job_name=settings['run_name'],
        steps=settings['steps'], batch_size=settings['batch_size'], num_workers=settings['num_workers'],
        dataloader_persistent_workers=settings['num_workers'] > 0,
        dataloader_multiprocessing_context='spawn' if settings['num_workers'] else None,
        dataloader_prefetch_factor=settings['dataloader_prefetch_factor'],
        save_freq=settings['save_freq'], log_freq=settings['log_freq'], eval_freq=0,
        keep_checkpoints=settings['keep_checkpoints'],
        protect_checkpoints=[n for n in json.loads(settings['protect_checkpoints']) if n <= settings['steps']],
        wandb=WandBConfig(enable=settings['wandb_enable'], project=settings['wandb_project']))


def shell_settings(recipe, checkpoint, resolved, output):
    settings = dict(resolved['ft'])
    settings.update(output_dir=output, vsa_checkpoint_path=checkpoint,
                    retrofit_phases=' '.join(resolved), retrofit_output=output)
    # Input discovery for remote dispatch includes both phase datasets.
    for phase, values in resolved.items():
        settings[phase + '_dataset_path'] = values['skillvla_dataset_dir']
        settings[phase + '_fsq_path'] = values['fsq_path']
        settings[phase + '_output_dir'] = values['output_dir']
    return settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--shell', action='store_true')
    args = parser.parse_args()
    recipe, source, checkpoint, resolved, output = resolve(args.config)
    # Validate actual saved-config migration and both stage policies before a
    # submission. Does not instantiate a VLM or request a GPU.
    for phase, settings in resolved.items():
        pipeline(recipe, source, settings, checkpoint)
    settings = shell_settings(recipe, checkpoint, resolved, output)
    if args.shell:
        print_shell(settings)
    else:
        print(json.dumps(settings, default=str, indent=2))


if __name__ == '__main__':
    main()
