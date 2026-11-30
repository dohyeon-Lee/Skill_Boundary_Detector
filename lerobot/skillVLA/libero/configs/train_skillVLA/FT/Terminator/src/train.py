"""Train only the appended Term branch; save compact weights over a fixed VSA."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from config import resolve, pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=['pt', 'ft'])
    parser.add_argument('--print-only', action='store_true')
    args = parser.parse_args()
    recipe, source, checkpoint, resolved, output = resolve(args.config)
    if args.phase not in resolved:
        raise ValueError('This training_mode does not include the requested phase.')
    settings = resolved[args.phase]
    if args.phase == 'ft' and 'pt' in resolved:
        # Same VSA weights, now carrying the trained branch. Keep each phase's
        # optimizer/RNG/schedule independent, as in ordinary PT -> FT.
        pt = resolved['pt']
        checkpoint = pt['output_dir'] / 'checkpoints' / f"{pt['steps']:06d}" / 'pretrained_model'
        if not args.print_only:
            step = checkpoint.parent / 'training_state/training_step.json'
            if not step.is_file() or json.loads(step.read_text())['step'] != pt['steps']:
                raise FileNotFoundError('Complete the configured Term PT phase before FT: ' + str(checkpoint))
    cfg = pipeline(recipe, source, settings, checkpoint)
    if args.print_only:
        print(json.dumps(cfg.to_dict(), indent=2))
        return
    last = cfg.output_dir / 'checkpoints/last/pretrained_model/train_config.json'
    if last.is_file():
        from lerobot.configs.train import TrainPipelineConfig
        previous = json.loads(last.read_text())
        if not previous['policy'].get('termination_only_training', False):
            raise ValueError('Refusing to resume a run that trains the VSA.')
        step = last.parent.parent / 'training_state/training_step.json'
        if json.loads(step.read_text())['step'] >= cfg.steps:
            print(f'{args.phase}: already complete, skipping.')
            return
        restored = TrainPipelineConfig.from_pretrained(last, cli_args=['--resume=true'])
        if restored.dataset.root != cfg.dataset.root or restored.dataset.episodes != cfg.dataset.episodes:
            raise ValueError('Resume dataset selection differs; use a new experiment.')
        restored.output_dir, restored.steps = cfg.output_dir, cfg.steps
        for key in ('num_workers', 'dataloader_persistent_workers', 'dataloader_multiprocessing_context',
                    'dataloader_prefetch_factor', 'keep_checkpoints', 'protect_checkpoints',
                    'save_freq', 'log_freq'):
            setattr(restored, key, getattr(cfg, key))
        for key in ('gradient_checkpointing', 'vlm_checkpointing', 'vision_checkpointing',
                    'action_expert_checkpointing', 'skill_planner_checkpointing'):
            setattr(restored.policy, key, getattr(cfg.policy, key))
        restored.policy.pretrained_path = last.parent
        cfg = restored
        sys.argv = [sys.argv[0], '--config_path=' + str(last), '--resume=true']
    else:
        sys.argv = [sys.argv[0]]
    output.mkdir(parents=True, exist_ok=True)
    (output / 'retrofit_recipe.json').write_text(json.dumps({
        'source_vsa': recipe['warm_start']['vsa_checkpoint'],
        'training_mode': recipe['training_mode'], 'datasets': recipe['datasets'],
        'termination': recipe['termination'],
        'frozen': 'all VSA parameters and buffers; only model.vlm_termination_bottleneck trains',
    }, indent=2))
    # Execute the native CLI after resolving the recipe. Its memory guard can
    # then restart the exact saved config with --resume/--config_path; those
    # native retry arguments must never be sent to this recipe parser.
    native = Path(sys.executable).parent / 'lerobot-train'
    if last.is_file():
        command = [sys.executable, str(native), '--config_path=' + str(last), '--resume=true']
        for key in ('output_dir', 'steps', 'num_workers', 'dataloader_persistent_workers',
                    'dataloader_prefetch_factor', 'keep_checkpoints', 'protect_checkpoints',
                    'save_freq', 'log_freq'):
            value = getattr(cfg, key)
            command.append('--' + key + '=' + (str(value) if isinstance(value, Path) else json.dumps(value)))
        if cfg.dataloader_multiprocessing_context:
            command.append('--dataloader_multiprocessing_context=' + cfg.dataloader_multiprocessing_context)
        for key in ('gradient_checkpointing', 'vlm_checkpointing', 'vision_checkpointing',
                    'action_expert_checkpointing', 'skill_planner_checkpointing'):
            command.append('--policy.' + key + '=' + json.dumps(getattr(cfg.policy, key)))
    else:
        launch = output / (args.phase + '_launch')
        cfg.save_pretrained(launch)
        command = [sys.executable, str(native), '--config_path=' + str(launch / 'train_config.json')]
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
