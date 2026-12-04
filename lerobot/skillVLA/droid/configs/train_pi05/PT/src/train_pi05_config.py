"""Ordinary DROID pi05 PT/FT: frozen plans and the existing native trainer."""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import sys

import numpy as np
import yaml

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'lerobot/src/lerobot').is_dir())
CONFIGS = ROOT / 'lerobot/skillVLA/droid/configs'
GLOBAL = runpy.run_path(str(CONFIGS / 'src/global_config_loader.py'))
GROUPS = runpy.run_path(str(CONFIGS / 'src/dataset_groups.py'))
VIEW = runpy.run_path(str(CONFIGS / 'src/dataset_view.py'))
IDLE = runpy.run_path(str(CONFIGS / 'src/idle_filter.py'))
CAMERAS = {'exterior_1': 'observation.images.image', 'exterior_2': 'observation.images.image2'}
IMAGE_KEYS = ('observation.images.base_0_rgb', 'observation.images.left_wrist_0_rgb')
LEGACY_EMPTY_CAMERA = 'observation.images.right_wrist_0_rgb'


def common_path(path, local):
    selected = local.get('newtask_ft_common', False)
    if selected is False or selected is None:
        return None
    frozen = path.parent / 'newtask_ft_common_config.yaml'
    if frozen.is_file():
        return frozen
    if selected is True:
        return CONFIGS / 'train_skillVLA/FT/newtask_ft_common_config.yaml'
    if not isinstance(selected, str) or not selected.strip():
        raise ValueError('newtask_ft_common must be true or a YAML path')
    candidate = Path(selected)
    return candidate if candidate.is_absolute() else path.parent / candidate


def apply_common(cfg, common):
    """Share FT source and episode selection, without loading SkillVLA labels/weights."""
    if cfg.get('stage') != 'ft':
        raise ValueError('newtask_ft_common is only supported by pi05 FT')
    if any(key in cfg for key in ('dataset', 'episode_ids', 'pretrained_model', 'ft_episode_selection')):
        raise ValueError('With newtask_ft_common, select dataset/episodes/pi05 checkpoint only in the common YAML')
    result = copy.deepcopy(cfg)
    for key in ('dataset_root', 'outputs_root'):
        if key in common:
            result[key] = common[key]
    data = common['dataset']
    result['dataset'] = {key: data[key] for key in ('name', 'group')}
    result['ft_episode_selection'] = {key: copy.deepcopy(data[key]) for key in
                                    ('episode_selection', 'n_episodes', 'episode_ids') if key in data}
    selected = common.get('warm_start', {}).get('pi05_checkpoint')
    if not isinstance(selected, dict) or set(selected) - {'run', 'checkpoint', 'outputs_root'}:
        raise ValueError('warm_start.pi05_checkpoint requires {run, checkpoint}')
    run, step = str(selected.get('run', '')).strip(), str(selected.get('checkpoint', '')).strip()
    if not run or not step or any(Path(value).name != value or value in {'.', '..'} for value in (run, step)):
        raise ValueError('warm_start.pi05_checkpoint.run/checkpoint must be folder names')
    root = Path(result.get('project_root', ROOT))
    outputs = root / selected.get('outputs_root', result['outputs_root'])
    checkpoint = outputs / 'pi05_PT' / run / 'checkpoints' / step / 'pretrained_model'
    result['pretrained_model'] = str(checkpoint.resolve() if step == 'last' else checkpoint)
    return result


def freeze_common(path, destination):
    path = Path(path).resolve()
    local = yaml.safe_load(path.read_text()) or {}
    common = common_path(path, local)
    if common is not None:
        data = yaml.safe_load(common.read_text())
        # A queued job must never follow a later-moving `last` symlink.
        selected = data.get('warm_start', {}).get('pi05_checkpoint', {})
        if selected.get('checkpoint') == 'last':
            checkpoint = Path(load_config(path)['pretrained_model'])
            selected['checkpoint'] = checkpoint.parent.name
        target = Path(destination) / 'newtask_ft_common_config.yaml'
        if common.resolve() != target.resolve():
            target.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def load_config(path):
    path = Path(path).resolve()
    global_path = next(p / 'global_config.yaml' for p in path.parents if (p / 'global_config.yaml').is_file())
    cfg = GLOBAL['load_global_config'](global_path, resolve_dataset=False)
    local = yaml.safe_load(path.read_text()) or {}
    if 'idle_filter' in local:
        raise ValueError('Set PT_PI05 / FT_PI05 idle_filter only in DROID global_config.yaml')
    shared = common_path(path, local)
    if shared is not None:
        applied = apply_common({**cfg, **local}, yaml.safe_load(shared.read_text()))
        local.update({key: applied[key] for key in
                      ('dataset', 'ft_episode_selection', 'pretrained_model', 'dataset_root', 'outputs_root')})
    # Optional per-stage selection; the default is exactly the active global name/group.
    if 'dataset' in local:
        choice = local['dataset']
        if not isinstance(choice, dict) or set(choice) != {'name', 'group'}:
            raise ValueError('dataset must contain name and group')
        cfg['droid_dataset'] = {**cfg['droid_dataset'], **choice}
    cfg.update(local)
    registry = runpy.run_path(str(CONFIGS / 'src/dataset_registry.py'))
    return registry['configure'](cfg)


def local_path(value, root):
    value = Path(value).expanduser()
    return value if value.is_absolute() else root / value


def positive(value, name, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f'{name} must be a {"nonnegative" if zero else "positive"} integer')
    return value


def resolve(cfg):
    root = Path(cfg.get('project_root', ROOT))
    stage = cfg.get('stage')
    if stage not in {'pt', 'ft'}:
        raise ValueError('stage must be pt or ft')
    if cfg['droid_action_space'] != 'joint_velocity' or cfg['droid_proprio_space'] != 'joint_position' or cfg['droid_fps'] != 15:
        raise ValueError('pi05_droid requires 15Hz, joint velocity actions and joint position proprioception')
    action_space = cfg.get('action_space', 'joint_velocity')
    if action_space not in {'joint_velocity', 'joint_position'}:
        raise ValueError('pi05 action_space must be joint_velocity or joint_position (absolute targets)')
    source = root / cfg['dataset_root'] / cfg['source_dataset']
    dataset = root / cfg['dataset_root'] / cfg['target_dataset']
    if action_space == 'joint_position':
        dataset = dataset.with_name(cfg['source_dataset'] + '_pi05_joint_position')
    pretrained = local_path(cfg['pretrained_model'], root)
    tokenizer = local_path(cfg['tokenizer'], root)
    required = [source / 'conversion_manifest.json', source / 'meta/info.json',
                pretrained / 'config.json', pretrained / 'policy_preprocessor.json',
                pretrained / 'policy_postprocessor.json', tokenizer / 'tokenizer_config.json']
    index = pretrained / 'model.safetensors.index.json'
    if index.is_file():
        weights = set(json.loads(index.read_text())['weight_map'].values())
        if not weights or any(Path(name).name != name for name in weights):
            raise ValueError('Invalid pretrained model shard paths')
    else:
        weights = {'model.safetensors'}
    required.extend(pretrained / name for name in weights)
    if pretrained.joinpath('config.json').is_file() and json.loads((pretrained / 'config.json').read_text()).get('type') != 'pi05':
        raise ValueError('pretrained_model must be an ordinary pi05 checkpoint, not SkillVLA')
    external = cfg.get('external_camera', 'exterior_1')
    prompt = cfg.get('language_prompt')
    if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
        raise ValueError('language_prompt must be a nonempty string or null (recorded tasks)')
    if external not in CAMERAS:
        raise ValueError('external_camera must be exterior_1 or exterior_2')
    rename = {CAMERAS[external]: 'observation.images.base_0_rgb',
              'observation.images.wrist_image': 'observation.images.left_wrist_0_rgb'}
    if source.joinpath('meta/info.json').is_file():
        info = json.loads((source / 'meta/info.json').read_text())
        if info['fps'] != 15 or any(key not in info['features'] for key in rename):
            raise ValueError('Selected converted dataset lacks the required external/wrist cameras or 15Hz timing')
        if action_space == 'joint_position' and info['features'].get('source.action.joint_position', {}).get('shape') != [7]:
            raise ValueError('joint_position requires recorded 7D absolute joint targets')
        if action_space == 'joint_velocity' and not info.get('droid', {}).get('commanded_joint_velocity_available', True) and not info['droid'].get('derived_joint_velocity_available'):
            raise ValueError('Converted data has no recorded or explicitly derived joint velocity commands')
    selection = GROUPS['select'](cfg, source) if source.is_dir() else None
    allowed = None if selection is None else selection['episode_ids']
    if 'ft_episode_selection' in cfg:
        helper = runpy.run_path(str(ROOT / 'lerobot/skillVLA/libero/configs/train_skills/src/train_skills_config.py'))
        episodes = helper['resolve_training_episodes']({**cfg, 'dataset': cfg['ft_episode_selection']}, source)
        episodes = [] if episodes is None else episodes
    else:
        episodes = cfg.get('episode_ids', [])
    if not isinstance(episodes, list) or any(type(ep) is not int or ep < 0 for ep in episodes) or len(set(episodes)) != len(episodes):
        raise ValueError('episode_ids must be unique nonnegative converted episode indices')
    if episodes:
        if allowed is not None and set(episodes) - set(allowed):
            raise ValueError('episode_ids contains episodes outside the selected global group')
        if source.joinpath('meta/info.json').is_file() and max(episodes) >= info['total_episodes']:
            raise ValueError('episode_ids contains a missing converted episode')
    else:
        episodes = allowed
    if episodes is not None:
        # Do not fit a few-shot normalizer on demonstrations held out of FT.
        tag = hashlib.sha256(json.dumps(episodes).encode()).hexdigest()[:16]
        dataset = dataset.with_name(dataset.name + '_pi05_sel' + tag)
    training = cfg['training']; schedule = training['schedule']; loader = training['dataloader']
    steps = positive(schedule['steps'], 'steps')
    batch = positive(loader['batch_size'], 'batch_size')
    positive(loader['workers'], 'workers', zero=True)
    positive(schedule['save_every'], 'save_every'); positive(schedule['log_every'], 'log_every')
    positive(schedule['warmup_steps'], 'warmup_steps', zero=True)
    if schedule['warmup_steps'] > steps or schedule['lr_mode'] not in {'warmup_constant', 'cosine_decay'}:
        raise ValueError('Invalid warmup length or lr_mode')
    if float(training['optimizer']['base_lr']) <= 0:
        raise ValueError('base_lr must be positive')
    from lerobot.utils.pi05_checkpointing import checkpointing_components
    checkpointing_components(training['gradient_checkpointing'])
    norm = training.get('normalization_stats', 'dataset')
    if norm not in {'dataset', 'pretrained'}:
        raise ValueError('normalization_stats must be dataset or pretrained')
    if action_space == 'joint_position' and norm != 'dataset':
        raise ValueError('joint_position requires dataset normalization; pi05_droid statistics describe velocity actions')
    keep = training.get('keep_checkpoints', -1)
    if type(keep) is not int or (keep != -1 and keep < 1):
        raise ValueError('keep_checkpoints must be -1 or a positive integer')
    protected = training.get('protect_checkpoints', [])
    if not isinstance(protected, list) or any(type(step) is not int or not 0 <= step <= steps for step in protected):
        raise ValueError('protect_checkpoints must contain steps within the training target')
    if norm == 'pretrained' and pretrained.is_dir():
        from lerobot.utils.ft_normalization import checkpoint_normalization_stats
        checkpoint_normalization_stats(pretrained)  # Released bare weights may have no saved normalizer tensors.
    idle_stage = stage.upper() + '_PI05'
    idle = IDLE['TrainingIdleFilter'](cfg, idle_stage).contract()
    warm_label = (pretrained.parents[2].name + '_' + pretrained.parent.name
                  if pretrained.name == 'pretrained_model' else pretrained.name)
    name = f'bs{batch}_{cfg["source_dataset"]}_from_{warm_label}'
    if action_space == 'joint_position': name += '_joint_position'
    if episodes is not None:
        name += '_ep' + str(len(episodes)) + '_' + hashlib.sha256(json.dumps(episodes).encode()).hexdigest()[:8]
    name = GROUPS['tagged'](name, cfg)
    if idle['enabled']: name += '_idle'
    if stage == 'ft' and norm == 'pretrained': name += '_ptstats'
    name = cfg.get('run_name') or name
    if Path(name).name != name or name in {'', '.', '..'}:
        raise ValueError('run_name must be a single folder name')
    source_sha = hashlib.sha256((source / 'conversion_manifest.json').read_bytes()).hexdigest() if (source / 'conversion_manifest.json').is_file() else ''
    mask_key = hashlib.sha256(json.dumps([source_sha, episodes, IDLE['RULE']], sort_keys=True).encode()).hexdigest()[:16]
    mask = root / cfg['dataset_root'] / '.pi05_inputs' / (cfg['source_dataset'] + '_' + mask_key + '.npz')
    chunk = positive(cfg['vla_chunk_size'], 'vla_chunk_size')
    replan = positive(cfg['vla_replan_steps'], 'vla_replan_steps')
    if replan > chunk: raise ValueError('vla_replan_steps exceeds chunk size')
    return {'stage': stage, 'project_root': str(root), 'source_dataset': str(source), 'dataset': str(dataset),
            'pretrained_model': str(pretrained), 'tokenizer': str(tokenizer), 'source_sha256': source_sha,
            'output': str(root / cfg['outputs_root'] / ('pi05_' + stage.upper()) / name),
            'work_dir': str(root / 'lerobot/skillVLA/droid/configs/train_pi05' / stage.upper()),
            'chunk_size': chunk, 'n_action_steps': replan, 'fps': 15, 'action_dim': 8, 'state_dim': 8,
            'action_space': action_space, 'language_prompt': prompt,
            'rename_map': rename, 'idle_filter': idle, 'episode_ids': episodes,
            'selection': selection, 'nonidle_cache_path': str(mask) if idle['enabled'] else '',
            'normalization_stats': norm, 'batch_size': batch, 'workers': loader['workers'], 'steps': steps,
            'cpus': positive(cfg['slurm']['cpus'], 'slurm.cpus'), 'memory': cfg['slurm']['memory'],
            'time': cfg['slurm']['time'], 'missing_prerequisites': [str(p) for p in required if not p.is_file()]}


def prepare_inputs(plan):
    if plan['missing_prerequisites']:
        raise FileNotFoundError('Missing prerequisites: ' + ', '.join(plan['missing_prerequisites']))
    if not plan['nonidle_cache_path']: return
    path = Path(plan['nonidle_cache_path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                if str(data['source_sha256']) != plan['source_sha256'] or data['keep'].dtype != np.bool_:
                    raise ValueError('Portable idle cache contract differs; preserve and inspect: ' + str(path))
            return
        source = Path(plan['source_dataset'])
        info = json.loads((source / 'meta/info.json').read_text())
        episodes = plan['episode_ids'] if plan['episode_ids'] is not None else range(info['total_episodes'])
        adapter = runpy.run_path(str(CONFIGS / 'src/training_filter.py'))
        masks = [adapter['raw_episode_mask'](source, ep) for ep in episodes]
        if not any(mask.any() for mask in masks):
            raise ValueError('Idle filtering selects no training starts; review global pi05 idle_filter')
        temporary = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
        with temporary.open('xb') as stream:
            np.savez_compressed(stream, source_sha256=plan['source_sha256'],
                episode_id=np.concatenate([np.full(len(mask), ep, np.int64) for ep, mask in zip(episodes, masks, strict=True)]),
                frame_index=np.concatenate([np.arange(len(mask)) for mask in masks]), keep=np.concatenate(masks))
        temporary.replace(path)


def build_train_config(cfg, plan):
    from lerobot.configs.default import DatasetConfig, WandBConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.configuration_pi05 import PI05Config  # register pi05 before decoding
    from lerobot.utils.pi05_checkpointing import checkpointing_components
    policy = PreTrainedConfig.from_pretrained(plan['pretrained_model'])
    policy.pretrained_path = Path(plan['pretrained_model'])
    policy.tokenizer_path = plan['tokenizer']
    policy.language_prompt = plan.get('language_prompt')
    policy.device = cfg.get('device', 'cuda'); policy.dtype = 'bfloat16'
    policy.chunk_size = plan['chunk_size']; policy.n_action_steps = plan['n_action_steps']
    policy.compile_model = False; policy.push_to_hub = False; policy.use_peft = False
    policy.n_obs_steps = 1; policy.num_inference_steps = 10
    policy.use_relative_actions = False; policy.proprio_grounding = 'none'
    policy.freeze_action_expert = policy.freeze_vision_encoder = policy.freeze_language_model = policy.train_expert_only = False
    flags = checkpointing_components(cfg['training']['gradient_checkpointing'])
    policy.gradient_checkpointing = any(flags.values())
    for key, flag in flags.items(): setattr(policy, 'gradient_checkpointing_' + key, flag)
    # Like SkillVLA/LIBERO, encode only the selected exterior and real wrist.
    # Keep the pretrained weights; camera count does not change their shapes.
    policy.empty_cameras = 0
    policy.input_features = {key: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for key in IMAGE_KEYS}
    policy.input_features['observation.state'] = PolicyFeature(FeatureType.STATE, (8,))
    policy.output_features = {'action': PolicyFeature(FeatureType.ACTION, (8,))}
    policy.normalization_mapping = {'VISUAL': NormalizationMode.IDENTITY,
                                    'STATE': NormalizationMode.QUANTILES, 'ACTION': NormalizationMode.QUANTILES}
    train = cfg['training']; schedule = train['schedule']
    policy.optimizer_lr = float(train['optimizer']['base_lr'])
    policy.scheduler_mode = schedule['lr_mode']; policy.scheduler_warmup_steps = schedule['warmup_steps']
    policy.scheduler_decay_steps = schedule.get('lr_decay_steps', max(plan['steps'], 30000))
    policy.scheduler_decay_lr = float(schedule.get('decay_lr', 2.5e-6))
    idle_settings = {'workflow_domain': 'droid', 'stage': plan['idle_filter']['stage'],
        'idle_filter': {plan['idle_filter']['stage']: plan['idle_filter']['enabled']}}
    if plan['nonidle_cache_path']:
        idle_settings.update(nonidle_cache_path=plan['nonidle_cache_path'],
            nonidle_cache_sha256=hashlib.sha256(Path(plan['nonidle_cache_path']).read_bytes()).hexdigest())
    saves = sorted(set(range(schedule['save_every'], plan['steps'] + 1, schedule['save_every'])) |
                   set(train.get('protect_checkpoints', [])) | {plan['steps']})
    log = cfg.get('logging', {}).get('wandb', {})
    return TrainPipelineConfig(dataset=DatasetConfig(repo_id='droid/' + Path(plan['dataset']).name,
        root=plan['dataset'], episodes=plan['episode_ids'], video_backend='pyav', use_imagenet_stats=False),
        policy=policy, output_dir=Path(plan['output']), job_name=Path(plan['output']).name,
        rename_map=plan['rename_map'], droid_idle_filter=idle_settings,
        normalization_stats='ft' if plan['normalization_stats'] == 'dataset' else 'pt',
        batch_size=plan['batch_size'], num_workers=plan['workers'], steps=plan['steps'], seed=42,
        eval_freq=0, log_freq=schedule['log_every'], save_freq=schedule['save_every'], save_steps=saves,
        dataloader_multiprocessing_context='spawn', dataloader_persistent_workers=plan['workers'] > 0,
        dataloader_pin_memory=True, dataloader_prefetch_factor=4,
        wandb=WandBConfig(enable=log.get('enable', True), project=log.get('project', 'DROID_pi05')))


def prepare_training_view(plan):
    result = VIEW['prepare_view'](plan['source_dataset'], plan['dataset'], fps=15,
                                  mode=plan.get('action_space', 'joint_velocity'))
    import pyarrow.parquet as pq
    identity = {'source_sha256': plan['source_sha256'], 'episode_ids': plan['episode_ids']}
    identity.update(action_space=plan.get('action_space', 'joint_velocity'),
                    action_statistics='exact_dataset_quantiles_v1')
    marker = Path(result) / 'pi05_exact_statistics.json'
    with marker.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            if json.loads(marker.read_text()) != identity:
                raise ValueError('pi05 normalization data/action selection changed')
            print(f'pi05 action statistics: reusing exact {identity["action_space"]} statistics at {marker}', flush=True)
            return result
        # Compute action quantiles from actual training targets, rather than
        # averaging per-episode quantiles. Keep full-dataset state statistics;
        # few-shot views select both action and state statistics.
        values = {'action': []}
        if plan['episode_ids'] is not None:
            values['observation.state'] = []
        for part in sorted((Path(result) / 'data').rglob('*.parquet')):
            table = pq.read_table(part, columns=['episode_index', *values])
            keep = (np.ones(len(table), dtype=bool) if plan['episode_ids'] is None else
                    np.isin(np.asarray(table['episode_index'].to_pylist()).reshape(-1), plan['episode_ids']))
            for key in values:
                if keep.any(): values[key].append(np.asarray(table[key].to_pylist(), dtype=np.float64)[keep])
        stats_path = Path(result) / 'meta/stats.json'
        stats = json.loads(stats_path.read_text())
        for key, chunks in values.items():
            if not chunks: raise ValueError('Selected pi05 episodes contain no frames')
            array = np.concatenate(chunks)
            block = {name: fn(array, axis=0).tolist() for name, fn in
                     [('min', np.min), ('max', np.max), ('mean', np.mean), ('std', np.std)]}
            block.update({f'q{int(q*100):02d}': np.quantile(array, q, axis=0).tolist() for q in [.01, .1, .5, .9, .99]})
            block['count'] = [len(array)]; stats[key] = block
        VIEW['atomic_json'](stats_path, stats)
        VIEW['atomic_json'](marker, identity)
        print(f'pi05 action statistics: computed exact {identity["action_space"]} statistics '
              f'from {stats["action"]["count"][0]} frames at {stats_path}', flush=True)
    return result


def resume_config(desired, checkpoint):
    from lerobot.configs.train import TrainPipelineConfig
    saved = TrainPipelineConfig.from_pretrained(checkpoint)
    for key in ('chunk_size', 'n_action_steps', 'use_relative_actions', 'proprio_grounding'):
        default = False if key == 'use_relative_actions' else None
        if getattr(saved.policy, key, default) != getattr(desired.policy, key, default):
            raise ValueError(f'Resume {key} differs; use a new run_name')
    if saved.dataset.episodes != desired.dataset.episodes or saved.rename_map != desired.rename_map:
        raise ValueError('Resume episode/camera selection differs; use a new run_name')
    old_images, new_images = saved.policy.image_features, desired.policy.image_features
    if old_images != new_images:
        # Earlier DROID launches unconditionally added an absent right-wrist
        # slot. Only remove that exact masked slot; reject real camera changes.
        legacy = {**new_images, LEGACY_EMPTY_CAMERA: next(iter(new_images.values()))}
        if tuple(new_images) != IMAGE_KEYS or old_images != legacy:
            raise ValueError('Resume image features differ; only removal of the legacy empty DROID camera is allowed')
        saved.policy.input_features = {
            key: feature for key, feature in saved.policy.input_features.items() if key != LEGACY_EMPTY_CAMERA
        }
        print('DROID camera resume: removed masked right-wrist slot; real cameras, model and training state retained', flush=True)
    saved.policy.empty_cameras = 0
    if saved.policy.language_prompt != desired.policy.language_prompt:
        print('DROID prompt resume: ' + repr(saved.policy.language_prompt) + ' -> ' +
              repr(desired.policy.language_prompt) + '; recorded dataset tasks retained', flush=True)
    saved.policy.language_prompt = desired.policy.language_prompt
    saved.resume = True
    saved.dataset = desired.dataset; saved.output_dir = desired.output_dir; saved.job_name = desired.job_name
    saved.policy.tokenizer_path = desired.policy.tokenizer_path; saved.policy.device = desired.policy.device
    saved.droid_idle_filter = desired.droid_idle_filter
    for key in ('steps', 'batch_size', 'num_workers', 'dataloader_multiprocessing_context',
                'dataloader_persistent_workers', 'dataloader_pin_memory', 'dataloader_prefetch_factor',
                'log_freq', 'save_freq', 'save_steps'):
        setattr(saved, key, getattr(desired, key))
    for key in ('gradient_checkpointing', 'gradient_checkpointing_expert', 'gradient_checkpointing_llm', 'gradient_checkpointing_vision'):
        setattr(saved.policy, key, getattr(desired.policy, key))
    return saved


def run_training(cfg, plan):
    import torch
    from types import SimpleNamespace
    from lerobot.utils import gpu_memory_guard
    code = gpu_memory_guard.supervise_if_needed(SimpleNamespace(policy=SimpleNamespace(device=cfg.get('device', 'cuda'))))
    if code is not None: return code
    if cfg.get('device', 'cuda') != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    gpu_memory_guard.apply_budget()
    device = torch.device(cfg.get('device', 'cuda'))
    if device.type == 'cuda':
        # is_available() only discovers devices; a Slurm-assigned GPU can still
        # reject context creation. Check actual CUDA work before W&B/model load.
        print('CUDA preflight: ' + json.dumps({
            'host': os.uname().nodename, 'job_id': os.environ.get('SLURM_JOB_ID'),
            'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'device': str(device), 'name': torch.cuda.get_device_name(device),
        }), flush=True)
        probe = torch.ones(1, device=device)
        torch.cuda.synchronize(device)
        del probe
        print('CUDA preflight passed', flush=True)
    prepare_inputs(plan)
    prepare_training_view(plan)
    desired = build_train_config(cfg, plan)
    output = Path(plan['output'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name('.' + output.name + '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from lerobot.utils.checkpoint_retention import _is_training_checkpoint
        complete = sorted((p for p in (output / 'checkpoints').glob('[0-9]*')
                           if _is_training_checkpoint(p, policy_type='pi05')), key=lambda p: int(p.name))
        checkpoint = complete[-1] / 'pretrained_model/train_config.json' if complete else None
        if output.exists() and checkpoint is None:
            raise FileExistsError('Output exists without a valid full-state checkpoint; preserved: ' + str(output))
        contract = {k: plan[k] for k in ('source_sha256', 'stage', 'chunk_size', 'n_action_steps', 'rename_map', 'episode_ids', 'idle_filter', 'normalization_stats')}
        contract['warm_start'] = str(Path(plan['pretrained_model']).relative_to(Path(plan['project_root'])))
        if plan.get('action_space', 'joint_velocity') != 'joint_velocity':
            contract['action_space'] = plan['action_space']
        contract_file = output.parent / '.contracts' / (output.name + '.json')
        if contract_file.exists() and json.loads(contract_file.read_text()) != contract:
            raise ValueError('Run contract changed; choose a new run_name')
        VIEW['atomic_json'](contract_file, contract)
        current = resume_config(desired, checkpoint) if checkpoint else desired
        if checkpoint:
            step = json.loads((checkpoint.parents[1] / 'training_state/training_step.json').read_text())['step']
            if step >= current.steps:
                print(f'Already complete: {step} / {current.steps}; no training restarted', flush=True)
                return 0
        from lerobot.scripts import lerobot_train as native
        # Reuse LIBERO's pi05 retention; the native trainer still saves every
        # model/optimizer/scheduler/RNG state before updating last and pruning.
        retention = runpy.run_path(str(ROOT / 'lerobot/skillVLA/libero/configs/train_pi05/FT/src/train.py'))
        retention['install_retention'](native, {'ft_output_dir': plan['output'],
            'ft_keep_checkpoints': cfg['training'].get('keep_checkpoints', -1),
            'ft_protect_checkpoints': cfg['training'].get('protect_checkpoints', [])})
        sys.argv = [sys.argv[0]] + (['--config_path=' + str(checkpoint)] if checkpoint else [])
        print('DROID pi05 plan: ' + json.dumps(plan), flush=True)
        native.train(current)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--shell', action='store_true'); parser.add_argument('--check', action='store_true')
    parser.add_argument('--prepare-inputs', action='store_true'); parser.add_argument('--run', action='store_true')
    parser.add_argument('--freeze-common', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.freeze_common:
        freeze_common(args.config, args.freeze_common)
        return 0
    cfg = load_config(args.config); plan = resolve(cfg)
    if args.check and plan['missing_prerequisites']:
        raise FileNotFoundError('Missing prerequisites (nothing submitted): ' + ', '.join(plan['missing_prerequisites']))
    if args.prepare_inputs: prepare_inputs(plan)
    if args.run:
        if plan['missing_prerequisites']: raise FileNotFoundError(str(plan['missing_prerequisites']))
        return run_training(cfg, plan)
    if args.shell:
        values = {'PROJECT_ROOT': plan['project_root'], 'PI05_STAGE': plan['stage'].upper(),
            'PI05_WORK_DIR': plan['work_dir'], 'PI05_CPUS': plan['cpus'], 'PI05_MEMORY': plan['memory'],
            'PI05_TIME': plan['time'], 'PI05_PARTITION': cfg.get('train_partition', ''),
            'PI05_QOS': cfg.get('train_qos', ''), 'PI05_NODELIST': cfg.get('train_nodelist', ''),
            'PI05_EXCLUDE': cfg.get('train_exclude_nodes', []), 'DATASET_DIR': plan['source_dataset'],
            'PI_BASE': plan['pretrained_model'], 'PI05_TOKENIZER': plan['tokenizer'],
            'PI05_NONIDLE_CACHE': plan['nonidle_cache_path'], 'OUTPUT_DIR': plan['output'],
            'RUN_NAME': Path(plan['output']).name, 'STEPS': plan['steps']}
        for key, value in values.items():
            if isinstance(value, list): value = ','.join(map(str, value))
            print('export ' + key + '=' + shlex.quote(str(value)))
    else:
        print(json.dumps(plan, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
