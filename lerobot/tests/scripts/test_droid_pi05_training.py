"""DROID pi05 plans/processors and resume without model allocation or Slurm."""
import copy
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from test_droid_realworld import source, realworld

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'lerobot/skillVLA/droid/configs/train_pi05'
M = runpy.run_path(str(BASE / 'PT/src/train_pi05_config.py'))


@pytest.fixture
def prepared(source, tmp_path):
    cfg, _ = source
    cfg['action_mode'] = 'joint_velocity'
    info, selected, excluded, hashes = realworld.discover(cfg)
    converted = realworld.convert(cfg, info, selected, excluded, hashes)
    config = M['load_config'](BASE / 'PT/pi05_PT_config.yaml')
    config.update(project_root=str(tmp_path), dataset_root=str(converted.parent),
        source_dataset=converted.name, target_dataset=converted.name + '_joint_velocity',
        outputs_root='outputs_DROID', pretrained_model=str(ROOT / 'models/pi05_droid'),
        tokenizer=str(ROOT / 'models/paligemma-3b-pt-224-tokenizer'))
    config['idle_filter'].update(PT_PI05=False, FT_PI05=False)
    config['training']['dataloader']['workers'] = 0
    config['droid_dataset']['group'] = 'all'
    return config, M['resolve'](config)


def test_default_pt_ft_follow_active_global_selection():
    for stage, total in [('PT', 100000), ('FT', 50000)]:
        cfg = M['load_config'](BASE / stage / f'pi05_{stage}_config.yaml')
        plan = M['resolve'](cfg)
        assert plan['stage'] == stage.lower() and plan['steps'] == total
        if stage == 'PT':
            assert plan['pretrained_model'].endswith('/models/pi05_droid')
        else:
            common = yaml.safe_load((BASE.parent/'train_skillVLA/FT/newtask_ft_common_config.yaml').read_text())
            selector = common['warm_start']['pi05_checkpoint']
            assert plan['pretrained_model'].endswith('/pi05_PT/'+selector['run']+'/checkpoints/'+selector['checkpoint']+'/pretrained_model')
            assert plan['episode_ids'] == sorted(common['dataset']['episode_ids'])
        assert (plan['chunk_size'], plan['n_action_steps'], plan['fps']) == (15, 8, 15)
        assert plan['idle_filter']['stage'] == stage + '_PI05'
        assert not plan['missing_prerequisites']


@pytest.mark.parametrize('ids', [[30,32,24,18,15], [30,32,24,18,15,36,20,27,31,33]])
def test_pi05_common_shares_dataset_and_ids_without_skillvla_weights(ids):
    common = dict(dataset=dict(name='coffee_making_v3_noops',group='all',n_episodes='all',episode_ids=ids),
                  warm_start=dict(pi05_checkpoint=dict(run='play_pi05',checkpoint='100000'),
                                  vsa_checkpoint='',predictor_checkpoint=''))
    cfg = dict(stage='ft', project_root='/project', outputs_root='outputs_DROID', training={'test': True})
    result = M['apply_common'](cfg, common)
    assert result['dataset'] == {'name':'coffee_making_v3_noops','group':'all'}
    assert result['ft_episode_selection']['episode_ids'] == ids
    assert result['pretrained_model'] == '/project/outputs_DROID/pi05_PT/play_pi05/checkpoints/100000/pretrained_model'
    assert result['training'] == cfg['training']
    assert 'dataset' not in cfg
    with pytest.raises(ValueError,match='only in the common'):
        M['apply_common']({**cfg,'episode_ids':[0]},common)


def test_pi05_common_snapshot_does_not_follow_later_live_edits(tmp_path, monkeypatch):
    live, bundle = tmp_path/'live', tmp_path/'frozen'
    live.mkdir();bundle.mkdir()
    global_cfg = M['GLOBAL']['load_global_config'](BASE.parent/'global_config.yaml',resolve_dataset=False)
    monkeypatch.setitem(M['GLOBAL'],'load_global_config',lambda *a,**kw:copy.deepcopy(global_cfg))
    for directory in (live,bundle):
        (directory/'global_config.yaml').write_text('{}')
    common = dict(dataset=dict(name='coffee_making_v3_noops',group='all',episode_ids=[30,32,24,18,15]),
                  warm_start={'pi05_checkpoint':{'run':'play_pi05','checkpoint':'100000'}})
    path = live/'pi05_FT_config.yaml'
    local = dict(stage='ft',newtask_ft_common='newtask_ft_common_config.yaml')
    path.write_text(yaml.safe_dump(local))
    (live/'newtask_ft_common_config.yaml').write_text(yaml.safe_dump(common))
    (bundle/path.name).write_text(path.read_text())
    M['freeze_common'](path,bundle)
    common['dataset']['episode_ids']=[0]
    common['warm_start']['pi05_checkpoint']['run']='changed'
    (live/'newtask_ft_common_config.yaml').write_text(yaml.safe_dump(common))
    frozen=M['load_config'](bundle/path.name)
    assert frozen['ft_episode_selection']['episode_ids']==[30,32,24,18,15]
    assert '/play_pi05/checkpoints/100000/' in frozen['pretrained_model']
    assert M['load_config'](path)['ft_episode_selection']['episode_ids']==[0]


def test_enabled_external_relative_actions_cannot_be_silently_dropped():
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    with pytest.raises(ValueError, match='relative_actions'):
        PI05Config._migrate_legacy_config({'use_relative_actions': True})


def test_build_uses_velocity_8d_and_only_two_real_cameras(prepared):
    cfg, plan = prepared
    train = M['build_train_config'](cfg, plan)
    assert train.policy.type == 'pi05' and not train.policy.use_peft
    assert train.policy.proprio_grounding == 'none' and not train.policy.use_relative_actions
    assert train.policy.chunk_size == 15 and train.policy.n_action_steps == 8
    assert train.policy.input_features['observation.state'].shape == (8,)
    assert train.policy.output_features['action'].shape == (8,)
    assert tuple(train.policy.image_features) == M['IMAGE_KEYS']
    assert train.policy.empty_cameras == 0
    assert train.policy.language_prompt == 'Interact with objects'
    assert len(train.rename_map) == 2
    assert not any([train.policy.freeze_action_expert, train.policy.freeze_vision_encoder, train.policy.freeze_language_model])
    assert train.dataset.episodes is None and train.dataloader_multiprocessing_context == 'spawn'
    assert train.save_steps == list(range(10000, 100001, 10000))
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    fake = SimpleNamespace(config=train.policy, parameters=lambda: iter([torch.zeros(1)]))
    images, masks = PI05Policy._preprocess_images(fake, {
        'observation.images.base_0_rgb': torch.zeros(2, 3, 32, 32),
        'observation.images.left_wrist_0_rgb': torch.ones(2, 3, 32, 32)})
    assert [image.shape for image in images] == [torch.Size([2, 3, 224, 224])] * 2
    assert [mask.all().item() for mask in masks] == [True, True]


def test_episode_selection_is_separate_and_missing_camera_fails(prepared):
    cfg, plan = prepared
    cfg['episode_ids'] = [1]
    chosen = M['resolve'](cfg)
    assert chosen['episode_ids'] == [1] and chosen['output'] != plan['output']
    view = M['prepare_training_view'](chosen)
    stats = json.loads((view / 'meta/stats.json').read_text())
    assert stats['action']['count'] == [4]
    assert stats['observation.state']['count'] == [4]
    assert (view / 'videos').is_symlink()
    cfg['episode_ids'] = [2]
    with pytest.raises(ValueError, match='missing converted episode'): M['resolve'](cfg)
    cfg['episode_ids'] = []; cfg['external_camera'] = 'exterior_2'
    with pytest.raises(ValueError, match='cameras'): M['resolve'](cfg)


def test_bare_official_checkpoint_cannot_invent_pretrained_stats(prepared):
    cfg, _ = prepared
    cfg['training']['normalization_stats'] = 'pretrained'
    with pytest.raises(ValueError, match='normalization'): M['resolve'](cfg)


def test_absolute_joint_targets_use_separate_view_and_matching_statistics(prepared):
    import pyarrow.parquet as pq
    cfg, velocity = prepared
    cfg['action_space'] = 'joint_position'
    position = M['resolve'](cfg)
    assert position['dataset'] != velocity['dataset'] and position['output'] != velocity['output']
    assert position['nonidle_cache_path'] == velocity['nonidle_cache_path']
    result = M['prepare_training_view'](position)
    actions = []
    for part in (result / 'data').rglob('*.parquet'):
        table = pq.read_table(part)
        action = np.asarray(table['action'].to_pylist())
        actions.append(action)
        np.testing.assert_array_equal(action[:, :7], table['source.action.joint_position'].to_pylist())
        np.testing.assert_array_equal(action[:, 7], table['source.action.gripper_position'].to_pylist())
        np.testing.assert_array_equal(np.asarray(table['observation.state'].to_pylist())[:, :7],
                                      table['observation.states.joint_state'].to_pylist())
    stats = json.loads((result / 'meta/stats.json').read_text())
    original = json.loads((Path(position['source_dataset']) / 'meta/stats.json').read_text())
    actions = np.concatenate(actions)
    for q in [.01, .1, .5, .9, .99]:
        np.testing.assert_allclose(stats['action'][f'q{int(q*100):02d}'], np.quantile(actions, q, axis=0))
    assert stats['action']['count'] == [len(actions)]
    assert stats['observation.state']['q01'][:7] == original['observation.states.joint_state']['q01']
    before = (result / 'meta/stats.json').read_bytes()
    M['prepare_training_view'](position)
    assert (result / 'meta/stats.json').read_bytes() == before
    assert (result / 'videos').resolve() == Path(position['source_dataset']) / 'videos'
    train = M['build_train_config'](cfg, position)
    assert train.dataset.root == str(result) and not train.policy.use_relative_actions
    cfg['training']['normalization_stats'] = 'pretrained'
    with pytest.raises(ValueError, match='dataset normalization'): M['resolve'](cfg)


def test_absolute_joint_targets_require_recorded_targets(prepared):
    cfg, plan = prepared
    source = Path(plan['source_dataset']); path = source / 'meta/info.json'
    info = json.loads(path.read_text()); info['features'].pop('source.action.joint_position')
    path.write_text(json.dumps(info))
    cfg['action_space'] = 'joint_position'
    with pytest.raises(ValueError, match='recorded 7D'): M['resolve'](cfg)


def test_velocity_action_statistics_are_exact_and_cached(prepared):
    import pyarrow.parquet as pq
    cfg, plan = prepared
    view = M['prepare_training_view'](plan)
    actions = np.concatenate([np.asarray(pq.read_table(part, columns=['action'])['action'].to_pylist())
                              for part in sorted((view / 'data').rglob('*.parquet'))])
    stats = json.loads((view / 'meta/stats.json').read_text())
    for q in [.01, .1, .5, .9, .99]:
        np.testing.assert_allclose(stats['action'][f'q{int(q*100):02d}'], np.quantile(actions, q, axis=0))
    marker = json.loads((view / 'pi05_exact_statistics.json').read_text())
    assert marker['action_space'] == 'joint_velocity'
    assert marker['source_sha256'] == plan['source_sha256']
    before = (view / 'meta/stats.json').stat().st_mtime_ns
    M['prepare_training_view'](plan)
    assert (view / 'meta/stats.json').stat().st_mtime_ns == before


def test_portable_idle_cache_does_not_need_original_raw_h5_on_yonsei(prepared, monkeypatch):
    cfg, _ = prepared
    cfg['idle_filter']['PT_PI05'] = True
    plan = M['resolve'](cfg)
    # Fixture episodes are intentionally shorter than the official 16-frame
    # minimum; supply a nonempty reference mask to exercise portable transport.
    adapter_path = M['CONFIGS'] / 'src/training_filter.py'
    original = runpy.run_path
    def load(path, *a, **k):
        if Path(path) == adapter_path:
            return {'raw_episode_mask': lambda _r, ep: np.ones(5 if ep == 0 else 4, bool)}
        return original(path, *a, **k)
    monkeypatch.setattr(runpy, 'run_path', load)
    M['prepare_inputs'](plan)
    path = Path(plan['nonidle_cache_path']); before = path.read_bytes()
    M['prepare_inputs'](plan)
    assert path.read_bytes() == before
    train = M['build_train_config'](cfg, plan)
    assert train.droid_idle_filter['nonidle_cache_sha256'] == hashlib.sha256(before).hexdigest()
    from datasets import Dataset
    dataset = SimpleNamespace(root=plan['source_dataset'], meta=SimpleNamespace(info={}),
        hf_dataset=Dataset.from_dict({'episode_index': [0]*5+[1]*4, 'frame_index': [0,1,2,3,4,0,1,2,3]}))
    class Wrapped:
        root=dataset.root; meta=dataset.meta; hf_dataset=dataset.hf_dataset
        def __len__(self): return 9
    adapter = original(str(adapter_path))
    assert adapter['dataset_mask'](Wrapped(), train.droid_idle_filter, 'PT_PI05').all()


def test_realworld_idle_uses_preserved_derived_commands(prepared):
    _, plan = prepared
    adapter = runpy.run_path(str(M['CONFIGS'] / 'src/training_filter.py'))
    mask = adapter['raw_episode_mask'](plan['source_dataset'], 0)
    assert mask.shape == (5,) and mask.dtype == np.bool_
    assert not mask.any()  # official minimum active run is 16 frames


def test_resume_retains_optimizer_scheduler_and_wandb(prepared, monkeypatch, tmp_path):
    cfg, plan = prepared
    desired = M['build_train_config'](cfg, plan)
    saved = copy.deepcopy(desired)
    from lerobot.optim.optimizers import AdamWConfig
    saved.optimizer = AdamWConfig(lr=1.23e-5)
    saved.scheduler = saved.policy.get_scheduler_preset()
    saved.wandb.run_id = 'same-history'
    saved.normalization_stats = 'ft'
    desired.policy.optimizer_lr = 9e-5
    from lerobot.configs.train import TrainPipelineConfig
    monkeypatch.setattr(TrainPipelineConfig, 'from_pretrained', lambda *_a, **_k: saved)
    resumed = M['resume_config'](desired, tmp_path / 'train_config.json')
    assert resumed.resume and resumed.optimizer.lr == 1.23e-5
    assert resumed.scheduler is saved.scheduler and resumed.wandb.run_id == 'same-history'
    changed = copy.deepcopy(desired); changed.rename_map = {}
    with pytest.raises(ValueError, match='camera selection'): M['resume_config'](changed, tmp_path / 'train_config.json')


def test_resume_drops_only_legacy_empty_camera_and_retains_training_state(prepared, monkeypatch, tmp_path):
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.optim.optimizers import AdamWConfig
    cfg, plan = prepared
    desired = M['build_train_config'](cfg, plan)
    saved = copy.deepcopy(desired)
    saved.policy.language_prompt = None
    saved.policy.input_features[M['LEGACY_EMPTY_CAMERA']] = copy.deepcopy(
        saved.policy.input_features[M['IMAGE_KEYS'][0]])
    saved.optimizer = AdamWConfig(lr=1.23e-5)
    saved.scheduler = saved.policy.get_scheduler_preset()
    saved.wandb.run_id = 'same-history'
    scheduler = saved.scheduler
    monkeypatch.setattr(TrainPipelineConfig, 'from_pretrained', lambda *_a, **_k: saved)
    resumed = M['resume_config'](desired, tmp_path / 'train_config.json')
    assert tuple(resumed.policy.image_features) == M['IMAGE_KEYS']
    assert resumed.resume and resumed.optimizer.lr == 1.23e-5
    assert resumed.scheduler is scheduler and resumed.wandb.run_id == 'same-history'
    assert resumed.policy.empty_cameras == 0
    assert resumed.policy.language_prompt == 'Interact with objects'
    # Resuming must not silently drop an unexpected real camera or change shapes.
    for key in ('observation.images.other_camera', M['LEGACY_EMPTY_CAMERA']):
        saved = copy.deepcopy(desired)
        feature = copy.deepcopy(saved.policy.input_features[M['IMAGE_KEYS'][0]])
        if key == M['LEGACY_EMPTY_CAMERA']:
            feature.shape = (3, 256, 256)
        saved.policy.input_features[key] = feature
        with pytest.raises(ValueError, match='image features differ'):
            M['resume_config'](desired, tmp_path / 'train_config.json')


def test_prompt_override_preserves_recorded_task_and_state_and_serializes(tmp_path):
    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.types import TransitionKey
    from lerobot.configs.policies import PreTrainedConfig
    state = torch.tensor([[0., .5, -1., 1., -.5, .25, .75, 0.]])
    recorded = ['Freely interact with the objects on the table']
    batch = {TransitionKey.OBSERVATION: {'observation.state': state},
             TransitionKey.COMPLEMENTARY_DATA: {'task': recorded}}
    original = Pi05PrepareStateTokenizerProcessorStep()(batch)
    step = Pi05PrepareStateTokenizerProcessorStep(language_prompt='Interact with objects')
    changed = step(batch)
    first = original[TransitionKey.COMPLEMENTARY_DATA]['task'][0]
    second = changed[TransitionKey.COMPLEMENTARY_DATA]['task'][0]
    assert second.startswith('Task: Interact with objects, State: ')
    assert first.split('State: ', 1)[1] == second.split('State: ', 1)[1]
    assert batch[TransitionKey.COMPLEMENTARY_DATA]['task'] == recorded
    assert changed[TransitionKey.OBSERVATION]['observation.state'] is state
    restored = Pi05PrepareStateTokenizerProcessorStep(**step.get_config())
    assert restored(batch)[TransitionKey.COMPLEMENTARY_DATA]['task'] == [second]
    cfg = PI05Config(device='cpu', language_prompt='Interact with objects')
    cfg.save_pretrained(tmp_path)
    assert PreTrainedConfig.from_pretrained(tmp_path).language_prompt == cfg.language_prompt
    for invalid in ('', '   ', 123):
        with pytest.raises(ValueError, match='language_prompt'):
            PI05Config(language_prompt=invalid)
