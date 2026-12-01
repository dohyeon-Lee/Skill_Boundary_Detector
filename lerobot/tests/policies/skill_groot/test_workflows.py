"""The real LIBERO recipes share a dataset but keep backend checkpoints distinct."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / 'skillVLA/libero/configs/train_skillVLA'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runtime = load(WORKFLOW / 'PT/src/groot/train.py', 'groot_workflow_runtime')


@pytest.mark.parametrize('variant', ['groot_integrate', 'groot_seperate'])
def test_gated_proprio8_recipe_has_distinct_output_and_saved_bridge_contract(tmp_path, variant):
    path = WORKFLOW / 'PT/VSA/vsa_train_config.yaml'
    recipe, _ = runtime.resolved(path, 'pt', 'VSA')
    recipe = copy.deepcopy(recipe)
    recipe['skillvla_backbone'] = variant
    recipe['bspline']['gripper_action'] = False
    recipe['groot_training']['bridge'] = dict(mode='gated', heads=8, gate_init=.01)
    resolver = load(WORKFLOW / 'PT/src/stage1_train_config.py', 'gated_recipe_resolver')
    gated = runtime.pipeline(recipe, resolver.build_settings(recipe), 'pt', 'VSA')
    recipe['groot_training']['bridge']['mode'] = 'native'
    native = runtime.pipeline(recipe, resolver.build_settings(recipe), 'pt', 'VSA')
    assert gated.output_dir != native.output_dir
    assert '_gatedbridge_h8_g0p01_proprio8' in gated.output_dir.name
    assert gated.policy.skill_plan_state_dim == 8 and not gated.policy.bspline_gripper_action
    assert gated.policy.optimizer_lr == native.policy.optimizer_lr == 1.6e-5
    gated.policy.save_pretrained(tmp_path)
    from lerobot.configs.policies import PreTrainedConfig
    restored = PreTrainedConfig.from_pretrained(tmp_path)
    assert restored.skillvla_backbone == variant
    assert restored.groot_bottleneck_bridge == 'gated'
    assert restored.groot_bridge_heads == 8 and restored.groot_bridge_gate_init == .01
    assert restored.skill_plan_state_dim == 8 and not restored.bspline_gripper_action
    saved = gated.to_dict()
    saved['policy'].pop('groot_bottleneck_bridge')
    previous = tmp_path / 'train_config.json'
    previous.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='different groot_bottleneck_bridge'):
        runtime.resume_config(gated, previous, 'VSA')


@pytest.mark.parametrize('component', ['VSA', 'Predictor'])
def test_pt_backend_selection_and_serialized_training_config(component, tmp_path):
    recipe = WORKFLOW / ('PT/VSA/vsa_train_config.yaml' if component == 'VSA'
                         else 'PT/Predictor/predictor_train_config.yaml')
    original, _ = runtime.resolved(recipe, 'pt', component)
    resolver = load(WORKFLOW / ('PT/src/stage1_train_config.py' if component == 'VSA'
                                else 'PT/src/auxiliary/auxiliary_train_config.py'), 'backend_pt_' + component)
    from skillvla_backend import prepare
    # The live common YAML may currently select either backend. Start this
    # three-way comparison from an explicit pi0.5 recipe, not an already
    # expanded GR00T warm-start path.
    original['skillvla_backbone'] = 'pi05'
    # Compare historical native-reader backends independently of the current
    # live integrated gated-bridge experiment.
    original.get('groot_training', {}).pop('bridge', None)
    if component == 'VSA':
        original['vlm_termination']['proprio_conditioning'] = 'none'
    original['warm_start']['pi_base'] = str(ROOT.parent / 'models/pi05_base')
    baseline = resolver.build_settings(original)
    outputs = []
    for selected in ['pi05', 'groot_integrate', 'groot_seperate']:
        config = copy.deepcopy(original)
        config['skillvla_backbone'] = selected
        config = prepare(config, recipe)
        settings = resolver.build_settings(config)
        pipeline = runtime.pipeline(config, settings, 'pt', component)
        destination = pipeline.output_dir
        pipeline.output_dir = tmp_path / selected
        pipeline.validate()
        pipeline.output_dir = destination
        assert pipeline.dataset.root == str(baseline['skillvla_dataset_dir'])
        assert pipeline.policy.skillvla_backbone == selected
        if component == 'VSA':
            assert pipeline.policy.vlm_termination_start_proprio == original['vlm_termination'].get('start_proprio', False)
        assert pipeline.to_dict()['policy']['type'] == ('skill_expert' if component == 'VSA' else 'skill_aux')
        assert pipeline.policy.transition_jitter_pmax_percent == 25
        outputs.append(pipeline.output_dir)
        if selected == 'pi05':
            assert pipeline.output_dir == baseline.get('pt_output_dir', baseline.get('output_dir'))
        else:
            optimizer = pipeline.policy.get_optimizer_preset()
            assert optimizer.lr == 1.6e-5
            assert optimizer.weight_decay == 1e-5
            assert optimizer.betas == (0.9, 0.999)
            assert optimizer.eps == 1e-8 and optimizer.grad_clip_norm == 1.0
            assert pipeline.policy.groot_optimizer_grouping == 'native_n17'
            assert pipeline.policy.scheduler_mode == 'warmup_constant'
            assert pipeline.policy.scheduler_warmup_steps == 1000
            assert selected in pipeline.output_dir.name
            assert str(pipeline.policy.pretrained_path).endswith('models/groot_n1_7_base')
            if component == 'VSA':
                assert pipeline.policy.groot_use_bf16 is True
                assert '_planpos1' not in pipeline.output_dir.name
                assert pipeline.policy.groot_fullskill_position_encoding == 'native_v1'
                assert pipeline.policy.groot_vsa_adapter_revision == 'memorynorm_crop_uv256_v2'
                assert pipeline.policy.groot_bottleneck_readout_revision == 'pi05_v1'
                assert pipeline.policy.groot_training_revision == 'pi05_aligned_v1'
                native = pipeline.policy.groot_native_settings
                assert (native['expert_layers'], native['early_expert_layers'], native['vlm_layers']) == (32, 16, 16)
                assert native['max_action_dim'] == native['max_state_dim'] == 132
                assert native['image_processing']['crop_fraction'] == .95
                assert native['image_processing']['image_target_size'] == [256, 256]
                assert pipeline.policy.num_inference_steps == native['inference_steps'] == 4
                assert '_aligned1' in pipeline.output_dir.name
    assert len(set(outputs)) == 3


@pytest.mark.parametrize('component', ['VSA', 'Predictor'])
@pytest.mark.parametrize('selected', ['groot_integrate', 'groot_seperate'])
@pytest.mark.parametrize('legacy_positions', [False, True])
def test_ft_inherits_matching_pt_contract(tmp_path, component, selected, legacy_positions):
    from skillvla_backend import prepare
    pt_path = WORKFLOW / ('PT/VSA/vsa_train_config.yaml' if component == 'VSA'
                          else 'PT/Predictor/predictor_train_config.yaml')
    config, settings = runtime.resolved(pt_path, 'pt', component)
    config.get('groot_training', {}).pop('bridge', None)
    if component == 'VSA':
        settings['groot_bottleneck_bridge'] = 'native'
    config['skillvla_backbone'] = selected
    config = prepare(config, pt_path)
    settings['skillvla_backbone'] = selected
    settings['groot_base_path'] = str(ROOT.parent / 'models/groot_n1_7_base')
    pt = runtime.pipeline(config, settings, 'pt', component)
    checkpoint = tmp_path / 'skillVLA_PT' / component / 'matching' / 'checkpoints/100000/pretrained_model'
    checkpoint.mkdir(parents=True)
    pt.policy.save_pretrained(checkpoint)
    if component == 'VSA' and legacy_positions:
        saved = json.loads((checkpoint / 'config.json').read_text())
        saved.pop('groot_fullskill_position_encoding')
        saved.pop('groot_vsa_adapter_revision')
        saved.pop('groot_bottleneck_readout_revision')
        (checkpoint / 'config.json').write_text(json.dumps(saved))
    (checkpoint / 'model.safetensors').touch()  # resolver validates existence; no weights needed here
    (checkpoint / 'policy_preprocessor.json').write_text('{}')
    ft_path = WORKFLOW / ('FT/VSA/vsa_ft_config.yaml' if component == 'VSA'
                          else 'FT/Predictor/predictor_ft_config.yaml')
    resolver = load(WORKFLOW / ('FT/VSA/src/newtask_ft_vsa_config.py' if component == 'VSA'
                                else 'PT/src/auxiliary/auxiliary_train_config.py'), 'backend_ft_' + component)
    ft = resolver.load_stage1_component_config(ft_path)
    ft['dataset'].update(source='libero_10_full_full',
                         run='FSQ333_contrastive_2000_ft_grounded_pcapt',
                         episode_selection='per_task', n_episodes=1, episode_ids=[])
    ft['skillvla_backbone'] = selected
    ft['outputs_root'] = str(tmp_path)
    key = 'vsa_checkpoint' if component == 'VSA' else 'predictor_checkpoint'
    ft['warm_start']['backend_sources'] = {selected: {key: {'run': 'matching', 'checkpoint': '100000'}}}
    ft = prepare(ft, ft_path)
    resolved = resolver.build_settings(ft)
    pipeline = runtime.pipeline(ft, resolved, 'ft', component)
    pipeline.validate()
    assert pipeline.optimizer.lr == 1.6e-5
    assert pipeline.optimizer.weight_decay == 1e-5
    assert pipeline.optimizer.betas == (0.9, 0.999)
    assert pipeline.policy.groot_optimizer_grouping == 'native_n17'
    assert pipeline.policy.scheduler_warmup_steps == 500
    assert pipeline.policy.skillvla_backbone == selected
    assert str(pipeline.policy.pretrained_path) == str(checkpoint)
    assert pipeline.policy.transition_jitter_pmax_percent == pt.policy.transition_jitter_pmax_percent
    assert len(pipeline.dataset.episodes) == 10
    if component == 'VSA':
        assert pipeline.policy.groot_use_bf16 is True
        assert pipeline.policy.groot_fullskill_position_encoding == ('legacy_none' if legacy_positions else 'native_v1')
        assert pipeline.policy.groot_vsa_adapter_revision == ('legacy_v0' if legacy_positions else 'memorynorm_crop_uv256_v2')
        assert pipeline.policy.groot_bottleneck_readout_revision == ('legacy_v0' if legacy_positions else 'pi05_v1')
        assert pipeline.policy.newtask_ft_freeze_expert
        assert pipeline.policy.newtask_ft_skill_flow_loss
        assert pipeline.policy.newtask_ft_visual_aux_loss
        assert pipeline.policy.bspline_gripper_action == pt.policy.bspline_gripper_action
        assert pipeline.policy.vlm_termination_proprio_conditioning == pt.policy.vlm_termination_proprio_conditioning
        assert pipeline.policy.groot_training_revision == pt.policy.groot_training_revision
        assert pipeline.policy.groot_native_settings == pt.policy.groot_native_settings
    else:
        assert pipeline.policy.skill_predictor_mode == pt.policy.skill_predictor_mode == 'mode2'
        assert pipeline.policy.dataset_source_lineage[-1] == 'libero_10_full_full'
    # A wrong backbone must fail before loading tensors or submitting a job.
    saved = json.loads((checkpoint / 'config.json').read_text())
    saved['skillvla_backbone'] = 'pi05'
    (checkpoint / 'config.json').write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='belongs to pi05'):
        prepare(ft, ft_path)


@pytest.mark.parametrize('component', ['VSA', 'Predictor'])
def test_ft_default_automatically_selects_matching_groot_pt_run(tmp_path, monkeypatch, component):
    from skillvla_backend import prepare
    import train_skills_config
    # This fixture exercises the native separate reader, independently of a
    # live PT recipe selecting the integrated-only gated experiment.
    original_loader = train_skills_config.load_stage1_component_config
    def native_recipe(path):
        config = original_loader(path)
        config.get('groot_training', {}).pop('bridge', None)
        return config
    monkeypatch.setattr(train_skills_config, 'load_stage1_component_config', native_recipe)
    recipe = WORKFLOW / ('FT/VSA/vsa_ft_config.yaml' if component == 'VSA'
                         else 'FT/Predictor/predictor_ft_config.yaml')
    resolver = load(WORKFLOW / ('FT/VSA/src/newtask_ft_vsa_config.py' if component == 'VSA'
                                else 'PT/src/auxiliary/auxiliary_train_config.py'), 'auto_ft_' + component)
    config = resolver.load_stage1_component_config(recipe)
    config['skillvla_backbone'] = 'groot_seperate'
    source = tmp_path / 'pretrained_model'
    source.mkdir()
    (source / 'config.json').write_text(json.dumps({'skillvla_backbone': 'groot_seperate'}))
    selected = []
    def checkpoint(root, comp, selector, **kwargs):
        selected.append((comp, selector))
        return source
    monkeypatch.setattr(train_skills_config, 'resolve_run_checkpoint', checkpoint)
    resolved = prepare(config, recipe)
    assert selected[0][0] == component
    assert 'groot_seperate' in selected[0][1]['run']
    assert selected[0][1]['checkpoint'] == '100000'
    key = 'vsa_checkpoint' if component == 'VSA' else 'predictor_checkpoint'
    assert resolved['warm_start'][key] == str(source)


def test_submission_snapshot_pins_auto_source_without_touching_live_yaml(tmp_path, monkeypatch):
    from skillvla_backend import freeze_ft_source
    import train_skills_config
    import yaml
    folder = tmp_path / '.config_snapshots' / 'submission'
    folder.mkdir(parents=True)
    path = folder / 'vsa_ft_config.yaml'
    path.write_text('newtask_ft_common: true\nstage1_component: VSA\n')
    checkpoint = tmp_path / 'outputs/skillVLA_PT/VSA/groot_pt_run/checkpoints/100000/pretrained_model'
    monkeypatch.setattr(train_skills_config, 'load_stage1_component_config', lambda p: {
        'skillvla_backbone': 'groot_integrate', 'stage1_component': 'VSA',
        'warm_start': {'vsa_checkpoint': str(checkpoint)}})
    freeze_ft_source(path)
    assert yaml.safe_load(path.read_text())['warm_start']['backend_sources']['groot_integrate'] == {
        'vsa_checkpoint': {'run': 'groot_pt_run', 'checkpoint': '100000'}}
    with pytest.raises(ValueError, match='private submission snapshots'):
        freeze_ft_source(tmp_path / 'live.yaml')


def test_resume_never_silently_changes_fullskill_position_contract(tmp_path):
    recipe, settings = runtime.resolved(WORKFLOW / 'PT/VSA/vsa_train_config.yaml', 'pt', 'VSA')
    cfg = runtime.pipeline(recipe, settings, 'pt', 'VSA')
    saved = cfg.to_dict()
    saved['policy'].pop('groot_fullskill_position_encoding')
    path = tmp_path / 'train_config.json'
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='different full-skill position encoding'):
        runtime.resume_config(cfg, path, 'VSA')
    cfg.policy.groot_fullskill_position_encoding = 'legacy_none'
    restored = runtime.resume_config(cfg, path, 'VSA')
    assert restored.resume
    assert restored.policy.groot_fullskill_position_encoding == 'legacy_none'
    saved['policy']['groot_fullskill_position_encoding'] = 'native_v1'
    path.write_text(json.dumps(saved))
    cfg.policy.groot_fullskill_position_encoding = 'native_v1'
    assert runtime.resume_config(cfg, path, 'VSA').policy.groot_fullskill_position_encoding == 'native_v1'


def test_resume_never_silently_adds_memory_norm_or_changes_wrist_targets(tmp_path):
    recipe, settings = runtime.resolved(WORKFLOW / 'PT/VSA/vsa_train_config.yaml', 'pt', 'VSA')
    cfg = runtime.pipeline(recipe, settings, 'pt', 'VSA')
    saved = cfg.to_dict()
    saved['policy'].pop('groot_vsa_adapter_revision')
    path = tmp_path / 'train_config.json'
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='different GR00T VSA adapter revision'):
        runtime.resume_config(cfg, path, 'VSA')
    cfg.policy.groot_vsa_adapter_revision = 'legacy_v0'
    restored = runtime.resume_config(cfg, path, 'VSA')
    assert restored.policy.groot_vsa_adapter_revision == 'legacy_v0'


def test_resume_rejects_old_optimizer_recipe_instead_of_ignoring_new_defaults(tmp_path):
    recipe, settings = runtime.resolved(WORKFLOW / 'PT/VSA/vsa_train_config.yaml', 'pt', 'VSA')
    cfg = runtime.pipeline(recipe, settings, 'pt', 'VSA')
    cfg.output_dir = tmp_path / 'new_training'
    cfg.validate()
    saved = cfg.to_dict()
    saved['policy'].pop('groot_optimizer_grouping')
    saved['policy']['optimizer_weight_decay'] = .01
    saved['policy']['optimizer_betas'] = [.9, .95]
    path = tmp_path / 'train_config.json'
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='different optimizer/scheduler recipe'):
        runtime.resume_config(cfg, path, 'VSA')
    path.write_text(json.dumps(cfg.to_dict()))
    assert runtime.resume_config(cfg, path, 'VSA').policy.groot_optimizer_grouping == 'native_n17'


def test_resume_preserves_saved_bottleneck_and_readout_contract(tmp_path):
    recipe, settings = runtime.resolved(WORKFLOW / 'PT/VSA/vsa_train_config.yaml', 'pt', 'VSA')
    cfg = runtime.pipeline(recipe, settings, 'pt', 'VSA')
    saved = cfg.to_dict()
    saved['policy'].pop('groot_bottleneck_readout_revision')
    path = tmp_path / 'train_config.json'
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='different GR00T bottleneck/readout revision'):
        runtime.resume_config(cfg, path, 'VSA')
    cfg.policy.groot_bottleneck_readout_revision = 'legacy_v0'
    restored = runtime.resume_config(cfg, path, 'VSA')
    assert restored.policy.groot_bottleneck_readout_revision == 'legacy_v0'


def test_uv_ffn_selects_distinct_output_and_ft_inherits_source_mode(tmp_path):
    from skillvla_backend import finalize, prepare
    pt = WORKFLOW / 'PT/VSA/vsa_train_config.yaml'
    recipe, _ = runtime.resolved(pt, 'pt', 'VSA')
    original = {'lr':1.6e-5, 'run_name':'pt_groot_integrate', 'output_dir':tmp_path/'pt_groot_integrate',
                'pi_base':ROOT.parent/'models/groot_n1_7_base'}
    outputs = []
    for mode in ['attention', 'attention_ffn']:
        config = copy.deepcopy(recipe)
        config['groot_training']['uv_conditioning'] = mode
        resolved = finalize(config, copy.deepcopy(original))
        outputs.append(resolved['output_dir'])
        assert resolved['groot_uv_conditioning'] == mode
        assert ('_uvffn' in resolved['run_name']) == (mode == 'attention_ffn')
    assert outputs[0] != outputs[1]
    # A baseline FT source must override the currently selected UV-strong PT recipe.
    source = tmp_path/'skillVLA_PT/VSA/source/checkpoints/100000/pretrained_model'
    source.mkdir(parents=True)
    (source/'config.json').write_text(json.dumps({'skillvla_backbone':'groot_integrate'}))
    (source/'model.safetensors').touch()
    ft = copy.deepcopy(recipe)
    ft['warm_start']['backend_sources'] = {'groot_integrate':{'vsa_checkpoint':{'run':'source','checkpoint':'100000'}}}
    ft['outputs_root'] = str(tmp_path)
    selected = prepare(ft, WORKFLOW/'FT/VSA/vsa_ft_config.yaml')
    assert selected['groot_uv_conditioning'] == 'attention'
    assert not finalize(selected, copy.deepcopy(original))['run_name'].endswith('_uvffn')


def test_resume_rejects_different_uv_conditioning(tmp_path):
    recipe, settings = runtime.resolved(WORKFLOW/'PT/VSA/vsa_train_config.yaml', 'pt', 'VSA')
    cfg = runtime.pipeline(recipe, settings, 'pt', 'VSA')
    cfg.policy.groot_uv_conditioning = 'attention_ffn'
    saved = cfg.to_dict()
    saved['policy'].pop('groot_uv_conditioning')
    path = tmp_path/'train_config.json'
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='different GR00T UV conditioning'):
        runtime.resume_config(cfg, path, 'VSA')
    cfg.policy.groot_uv_conditioning = 'attention'
    assert runtime.resume_config(cfg, path, 'VSA').policy.groot_uv_conditioning == 'attention'


def test_native_constants_and_new_revision_cannot_silently_change(tmp_path):
    from skillvla_backend import finalize
    recipe, settings = runtime.resolved(WORKFLOW/'PT/VSA/vsa_train_config.yaml', 'pt', 'VSA')
    recipe['groot_training']['native']['inference_steps'] = 10
    with pytest.raises(ValueError, match='must match pretrained GR00T'):
        finalize(recipe, settings, run_key='pt_run_name', output_key='pt_output_dir')
    recipe['groot_training']['native']['inference_steps'] = 4
    cfg = runtime.pipeline(recipe, settings, 'pt', 'VSA')
    saved = cfg.to_dict()
    saved['policy'].pop('groot_training_revision')
    path = tmp_path/'train_config.json'
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='different GR00T training revision'):
        runtime.resume_config(cfg, path, 'VSA')


def test_pi05_optimizer_is_not_overridden_by_groot_common_settings():
    from skillvla_backend import prepare, finalize
    config = {'skillvla_backbone': 'pi05', 'stage1_component': 'VSA',
              'training': {'optimizer': {'base_lr': 2.5e-5}},
              'groot_training': {'optimizer': {'base_lr': 1.6e-5}}}
    before = copy.deepcopy(config)
    settings = {'lr': 2.5e-5, 'optimizer_weight_decay': .01}
    assert prepare(config, WORKFLOW / 'PT/VSA/vsa_train_config.yaml') == before
    assert finalize(config, settings)['lr'] == 2.5e-5
    assert settings['optimizer_weight_decay'] == .01


def test_termination_proprio_selects_distinct_output_and_rejects_pi05(tmp_path):
    recipe = WORKFLOW / 'PT/VSA/vsa_train_config.yaml'
    original, _ = runtime.resolved(recipe, 'pt', 'VSA')
    resolver = load(WORKFLOW / 'PT/src/stage1_train_config.py', 'proprio_pt_config')
    original['skillvla_backbone'] = 'groot_integrate'
    outputs = {}
    for mode in ('none', 'adaln'):
        cfg = copy.deepcopy(original)
        cfg['vlm_termination']['proprio_conditioning'] = mode
        settings = resolver.build_settings(cfg)
        pipeline = runtime.pipeline(cfg, settings, 'pt', 'VSA')
        assert pipeline.policy.vlm_termination_proprio_conditioning == mode
        outputs[mode] = pipeline.output_dir
    assert outputs['none'] != outputs['adaln']
    assert '_termproprio_adaln' in outputs['adaln'].name
    assert '_termproprio_' not in outputs['none'].name
    original['skillvla_backbone'] = 'pi05'
    original['warm_start']['pi_base'] = str(ROOT.parent / 'models/pi05_base')
    original['vlm_termination']['proprio_conditioning'] = 'adaln'
    with pytest.raises(ValueError, match='requires GR00T'):
        resolver.build_settings(original)
