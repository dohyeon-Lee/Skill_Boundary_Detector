"""DROID new-task FT plans and real tiny cross-corpus FSQ encoding, without a GPU."""
import copy
import json
from pathlib import Path
import runpy
import shutil

import numpy as np
import pandas as pd
import pytest

from test_newtask_ft_config import VSA, AUX, _vsa_setup, _aux_setup
from test_droid_fsq_eval import evaluated_models
from test_droid_fsq_action_space import skills
from test_droid_training import view, source, CONFIGS

FT = CONFIGS / 'train_skillVLA/FT'
ADAPT = runpy.run_path(str(FT/'src/adaptation.py'))
BUILD = runpy.run_path(str(CONFIGS/'train_skillVLA/build_data/src/build_dataset.py'))
DATA = runpy.run_path(str(FT/'src/data.py'))
SHARED = CONFIGS.parents[1] / 'libero/configs'


def droid_setup(tmp_path, component='VSA'):
    cfg = (_vsa_setup(tmp_path, label='uv_bspline_denoising_dualbottleneck_pi05vlm_9_9_noproprio_termbn_detach')
           if component == 'VSA' else _aux_setup(tmp_path, component))
    cfg.update(workflow_domain='droid', mode='ft', droid_dataset_group='all',
               idle_filter={'PT_VSA':False,'FT_VSA':True,'PT_PRED':False,'FT_PRED':True})
    for p in tmp_path.glob('dataset/**/meta/info.json'):
        info = json.loads(p.read_text())
        info.update(environment_type='droid', proprio_grounding='none',
                    skill_spatial_state_key='observation.states.ee_state', fps=15, skill_pmax=30)
        for direction in ('early_start','late_start','early_end','late_end'):
            info['skill_jitter_'+direction+'_pmax']=30
        info['features']['action']['shape'] = [8]
        p.write_text(json.dumps(info))
    for p in tmp_path.glob('outputs/**/pretrained_model/config.json'):
        policy = json.loads(p.read_text()); policy['proprio_grounding']='none'
        policy['output_features'] = {'action': {'shape':[8]}}
        if component == 'VSA':
            policy.update(visual_bridge_last_n_layers=9, chunk_size=15,
                transition_jitter_pmax=12, transition_jitter_distribution='half_normal',
                transition_jitter_preserve_gripper=False, vlm_termination_enabled=True,
                vlm_termination_start_proprio=True, bspline_trajectory='eef_pose')
        elif component == 'Predictor':
            policy.update(AUX._predictor_contract({'skill_predictor':{'mode':'mode2','spatial_target':'uv'}}))
        p.write_text(json.dumps(policy))
    return cfg


@pytest.mark.parametrize('variant', list(ADAPT['VARIANTS']))
def test_vsa_recipes_keep_droid_targets_and_ft_filter(tmp_path, variant):
    cfg = droid_setup(tmp_path)
    if variant == 'frozen_skill_core':
        # This older recipe is intentionally gated to the original independent
        # planner family by the shared LIBERO resolver, not the Dual family.
        path = Path(cfg['project_root'])/cfg['warm_start']['vsa_checkpoint']/'config.json'
        policy = json.loads(path.read_text());policy['architecture_label']='uv_bspline_skill_denoising_none'
        path.write_text(json.dumps(policy))
    cfg['adaptation'] = dict(variant=variant, skill_flow_loss=variant != 'action_suffix',
                             visual_aux_loss=True, termination_loss=True)
    before = {p:p.read_bytes() for p in tmp_path.glob('outputs/**/config.json')}
    settings = VSA.build_settings(ADAPT['configure'](cfg))
    assert json.loads(settings['droid_idle_filter']) == {
        'workflow_domain':'droid','stage':'FT_VSA','idle_filter':{'FT_VSA':True}}
    assert settings['dataset_staging_dereference'] is True
    assert settings['output_dir'].parent.name == 'VSA'
    assert settings['output_dir'].parent.parent.name == 'skillVLA_FT'
    assert settings['visual_aux_loss'] and settings['termination_loss']
    assert settings['transition_jitter_pmax'] == 12
    assert settings['transition_jitter_distribution'] == 'half_normal'
    assert settings['transition_jitter_preserve_gripper'] is False
    assert settings['pi_base'] == settings['vsa_checkpoint_path']
    assert before == {p:p.read_bytes() for p in before}


def test_unselected_and_conflicting_recipe_cannot_launch():
    for variant in ['', None, 'unknown']:
        with pytest.raises(ValueError, match='Select adaptation.variant'):
            ADAPT['configure']({'stage1_component':'VSA','adaptation':{'variant':variant}})
    with pytest.raises(ValueError, match='freeze switches'):
        ADAPT['configure']({'stage1_component':'VSA','adaptation':{'variant':'full_unfreeze','freeze_expert':True}})
    for variant, loss in [('action_suffix',True),('skill_route',False)]:
        with pytest.raises(ValueError, match='requires skill_flow_loss'):
            ADAPT['configure']({'stage1_component':'VSA','adaptation':{'variant':variant,'skill_flow_loss':loss}})


def test_unsupported_dual_skill_core_recipe_stays_rejected(tmp_path):
    cfg=droid_setup(tmp_path)
    cfg['adaptation']={'variant':'frozen_skill_core','skill_flow_loss':True}
    with pytest.raises(ValueError,match='requires standalone independent-planner'):
        VSA.build_settings(ADAPT['configure'](cfg))


def test_predictor_inherits_contract_and_uses_ft_group(tmp_path):
    cfg = droid_setup(tmp_path, 'Predictor')
    result = AUX.build_settings(cfg)
    assert json.loads(result['droid_idle_filter'])['stage'] == 'FT_PRED'
    assert result['dataset_staging_dereference'] is True
    assert result['initialization_mode'] == 'ft'


@pytest.mark.parametrize('corrected', [False, True])
def test_predictor_ft_requires_matching_saved_uv_coordinate_frame(tmp_path, corrected):
    cfg = droid_setup(tmp_path, 'Predictor')
    for p in tmp_path.glob('dataset/**/meta/info.json'):
        info = json.loads(p.read_text())
        info.update(skill_focus_uv_pixel_convention='image_edges_after_letterbox', skill_target_image_size=224)
        p.write_text(json.dumps(info))
    if not corrected:
        with pytest.raises(ValueError, match='retrain the PT Predictor'):
            AUX.build_settings(cfg)
        return
    checkpoint = Path(cfg['warm_start']['predictor_checkpoint']) / 'config.json'
    policy = json.loads(checkpoint.read_text())
    policy['skill_predictor_uv_coordinate_frame'] = 'letterbox_edge'
    checkpoint.write_text(json.dumps(policy))
    result = AUX.build_settings(cfg)
    assert result['skill_predictor_uv_coordinate_frame'] == 'letterbox_edge'
    assert 'uvletterbox' in result['run_name']


def test_ft_label_preparation_does_not_require_pending_vsa_weights(tmp_path):
    cfg=droid_setup(tmp_path,'Predictor')
    cfg['warm_start']['vsa_checkpoint']={'run':'not_saved_yet','checkpoint':'100000'}
    path,policy,role=DATA['source_policy'](cfg)
    assert role=='predictor' and policy['type']=='skill_aux'
    assert path==Path(cfg['project_root'])/cfg['warm_start']['predictor_checkpoint']


def test_ft_loader_keeps_checkpoint_architecture_and_local_dataset_choice(monkeypatch, tmp_path):
    shared = runpy.run_path(str(SHARED/'train_skills/src/train_skills_config.py'))
    function = shared['_merge_global']
    base = dict(workflow_domain='droid', project_root=str(tmp_path), dataset_root='dataset_DROID',
        outputs_root='outputs_DROID', droid_fps=15, vla_chunk_size=15, vla_replan_steps=8,
        droid_dataset={'name':'play','group':'all','sources':{
            name:dict(raw_root='/raw',calibration_root='/calibration',converted_dataset=name,
                      training_dataset=name+'_joint_velocity') for name in ['play','coffee']}})
    monkeypatch.setitem(function.__globals__, '_load_global', lambda _:copy.deepcopy(base))
    path = tmp_path/'FT/VSA/test.yaml';path.parent.mkdir(parents=True)
    (tmp_path/'global_config.yaml').touch()
    cfg = function(path, dict(stage1_component='VSA',mode='ft',dataset={
        'name':'coffee','group':'all','run':'built_ft'},adaptation={'variant':'frozen_expert'}))
    assert cfg['source_dataset']=='coffee' and cfg['target_dataset']=='coffee_joint_velocity'
    assert cfg['droid_dataset']['name']=='coffee'
    assert 'architecture' not in cfg and cfg['adaptation']['freeze_expert']
    assert base['droid_dataset']['name']=='play'


def test_cross_corpus_ft_build_reuses_pt_codebook_without_touching_pt(evaluated_models, tmp_path):
    cfg, original, skillset = evaluated_models
    target = original.with_name('coffee_joint_velocity')
    shutil.copytree(original, target, symlinks=True)
    ft_skills = target.parent/'FSQ_dataset'/target.name/'FSQ_inputs/ft_segments/skillset'
    shutil.copytree(skillset, ft_skills)
    checkpoint = Path(cfg['outputs_root'])/'FSQ/tiny_delta_pose_actual/FSQ_epoch0001.pt'
    prior = tmp_path/'prior/checkpoints/100000/pretrained_model';prior.mkdir(parents=True)
    prior.joinpath('config.json').write_text(json.dumps({'skill_code_space_id':BUILD['sha'](checkpoint),
        'skill_fsq_levels':[3,3,3]}))
    config = dict(cfg,mode='ft',target_dataset=target.name,source_dataset=target.name,
        dataset={'n_episodes':1},build={'fsq_checkpoint':str(checkpoint),'skillset':str(ft_skills)},
        warm_start={'vsa_checkpoint':str(prior)},output_name='tiny_ft')
    before = BUILD['sha'](next((original/'data').rglob('*.parquet')))
    plan = BUILD['settings'](config)
    assert plan['dataset_dir']==str(target) and plan['episode_ids']==[0]
    output = BUILD['build'](plan,device='cpu')
    assert BUILD['verify'](output)['episode_count']==1
    assert BUILD['sha'](output/'FSQ.pt')==BUILD['sha'](checkpoint)
    assert json.loads((output/'build_contract.json').read_text())['stage']=='ft'
    assert BUILD['sha'](next((original/'data').rglob('*.parquet')))==before
    policy = json.loads((prior/'config.json').read_text());policy['skill_code_space_id']='another-codebook'
    (prior/'config.json').write_text(json.dumps(policy))
    with pytest.raises(ValueError,match='PT codebook'):
        BUILD['settings'](config)


@pytest.fixture
def reusable_ft_plan(tmp_path,monkeypatch):
    """Small reference artifacts exercise PCA/mean forwarding, with no DP inference."""
    source=tmp_path/'dataset_DROID/pt_skills';source.mkdir(parents=True)
    (source/'action_probe_pca.npz').write_bytes(b'original PT PCA')
    (source/'global_boundary_threshold.json').write_text(json.dumps({'boundary_threshold_scale':1.0,'global_mean':.07}))
    policy=tmp_path/'outputs_DROID/DP/play/checkpoints/010000/pretrained_model'
    policy.mkdir(parents=True);(policy/'config.json').write_text('{}')
    contract=tmp_path/'fsq_contract.json';contract.write_text(json.dumps({'fsq_action_space':'delta_pose_actual'}))
    manifest=dict(mode='gaussian_x0hat',policy_path=str(policy),
        action=dict(mode='dataset',gripper_mode='discrete',gripper_indices=[7],gripper_values=[0.,1.],
                    gripper_threshold=.5,relative_exclude_joints=['gripper']),
        probe=dict(count=96,alpha=.1,pca_variance=.95,pca_stride=3,exclude_indices=[],generation='scheduler_gaussian',
                   gaussian_sampling='iid',gaussian_include_mean=False,gaussian_seed=42,denoise_steps=1,
                   denoise_output='pred_original_sample',pca_artifact='action_probe_pca.npz'),
        detector=dict(eval_at_step=7,n_gmm_components=5,replan_interval=8,smooth_window=13,savgol_polyorder=10,
            nms_dist=23,min_skill_len=10,min_skills=1,score_metric='covariance_gated_cosine',score_power=1.,
            gmm_covariance='diag',gmm_n_init=10,gmm_max_iter=300,gmm_weighted=True,min_effective_samples=0.,
            terminal_mask_frames=24,terminal_mask_mode='fixed_frames',terminal_release_pre_offset_frames=8,
            initial_mask_frames=30))
    reference=dict(prior='prior',role='predictor',policy={'skill_fsq_levels':[3,3,3],
        'fsq_path':str(tmp_path/'dataset_DROID/skillvla/play/pt/FSQ.pt')},
        fsq=str(tmp_path/'FSQ/run/FSQ_epoch2000.pt'),source_skillset=str(source),manifest=manifest,
        manifest_sha256='frozen-PT-manifest',contract=str(contract))
    def settings(recipe):
        out=tmp_path/'dataset_DROID/FSQ_dataset/coffee_joint_velocity/FSQ_inputs'/recipe['skillset_output_suffix']/'skillset'
        return dict(skillset_dir=out,skillset_done_path=out/'.complete',dp_policy_path=policy,skillset_cpus_per_task=16,
                    skillset_mem='64G',skillset_time='24:00:00')
    globals_=DATA['plan'].__globals__
    monkeypatch.setitem(globals_,'references',lambda _:copy.deepcopy(reference))
    original=runpy.run_path
    monkeypatch.setattr(runpy,'run_path',lambda p,*a,**kw:
        {'build_data_settings':settings} if str(p).endswith('train_skills_config.py') else original(p,*a,**kw))
    return dict(project_root=str(tmp_path),dataset_root='dataset_DROID',outputs_root='outputs_DROID',
        target_dataset='coffee_joint_velocity',mode='ft',dataset={'n_episodes':1,'episode_ids':[]})


@pytest.mark.parametrize('pca', ['pt','ft'])
@pytest.mark.parametrize('mean', ['pt','ft'])
def test_reusable_ft_build_has_independent_pca_mean_and_no_training_selection(reusable_ft_plan,pca,mean):
    cfg=reusable_ft_plan;cfg['dataset'].update(pca_source=pca,mean_source=mean)
    plan=DATA['plan'](cfg);recipe=plan['recipe']
    assert bool(recipe['skillset_pca_reference_path']) == (pca=='pt')
    assert bool(recipe['skillset_pca_reference_sha256']) == (pca=='pt')
    assert bool(recipe['skillset_global_threshold_source']) == (mean=='pt')
    assert recipe['dp_run_name']=='play' and recipe['dp_checkpoint']=='010000'
    assert recipe['skillset_score_power']==1 and recipe['skillset_smooth_window']==13
    assert recipe['skillset_probe_exclude_indices']==[]
    assert recipe['skillset_gripper_indices']==[7]
    other=copy.deepcopy(cfg);other['dataset'].update(n_episodes='all',episode_ids=[2,4])
    assert DATA['plan'](other)['output']==plan['output']
    encoded=DATA['encoding_config'](cfg,plan)
    assert encoded['dataset']['n_episodes']=='all' and encoded['dataset']['episode_ids']==[]
    assert cfg['dataset']['n_episodes']==1
    assert encoded['build']['fsq_checkpoint']==plan['references']['fsq']


def test_ft_training_reuses_complete_build_and_keeps_its_episode_choice(reusable_ft_plan):
    cfg=reusable_ft_plan
    plan=DATA['plan'](cfg)
    with pytest.raises(FileNotFoundError,match='FT dataset is not built yet'):
        DATA['materialized_config'](cfg)
    out=Path(plan['output']);out.mkdir(parents=True)
    contract=out/'build_contract.json';contract.write_text('{}')
    (out/'build_verified.json').write_text(json.dumps({'verified':True,'contract_sha256':DATA['sha'](contract)}))
    result=DATA['materialized_config'](cfg)
    assert result['dataset']['run']==plan['output_name']
    assert result['dataset']['n_episodes']==1 and result['dataset']['episode_ids']==[]
    assert 'run' not in cfg['dataset']
    contract.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='completion proof is invalid'):
        DATA['materialized_config'](cfg)


def test_ft_reference_switches_validate_values():
    assert DATA['choices']({})=={'pca_source':'pt','mean_source':'pt'}
    with pytest.raises(ValueError,match='pt\\|ft'):
        DATA['choices']({'pca_source':'unknown'})
