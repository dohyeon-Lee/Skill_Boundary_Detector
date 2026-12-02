import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest
import yaml

SOURCE = Path(__file__).resolve().parents[1] / 'yonsei.py'
SPEC = importlib.util.spec_from_file_location('yonsei_remote_test', SOURCE)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def test_remote_selector_preserves_arguments_and_separator():
    args, plan, check = M.parse_flags(['--yonsei', '--12345', '--config', 'a b.yaml',
                                      '$(touch /tmp/no)', '--', '--yonsei'])
    assert args == ['--12345', '--config', 'a b.yaml', '$(touch /tmp/no)', '--', '--yonsei']
    assert not plan and not check
    assert M.parse_flags(['--yonsei-plan'])[1:]==(True,False)


def test_sbd_preview_uses_build_inputs_and_collects_only_its_html():
    script = M.ROOT / 'lerobot/skillVLA/libero/configs/train_skillVLA/FT/visualize_sbd.sh'
    config, resolver, extra = M.config_and_resolver(script, ['--target', '--compare-builds'], {})
    assert config == script.parent / 'newtask_ft_common_config.yaml'
    assert resolver == script.parent / 'src/visualize_sbd.py'
    assert extra == ['--target', '--compare-builds']
    output = script.parent / 'outputs/sbd_preview_source_hash'
    record = M.evaluation_spec(script, {'output_dir': str(output), 'n_episodes': 10}, M.ROOT)
    assert record['output'] == output.relative_to(M.ROOT).as_posix()
    assert record['episodes'] == 10


def test_only_recipe_selectors_travel_not_credentials_or_source_allocation():
    env = {'STAGE1_EVAL_CONFIG':'/src/custom.yaml','HF_TOKEN':'secret','WANDB_API_KEY':'secret',
           'SLURM_JOB_ID':'74311','CUDA_VISIBLE_DEVICES':'4','SBD_SLURM_SUBMIT_MODE':'srun_existing',
           'TRAIN_DATA':'libero_90','NEWTASK_FT_VSA_CONFIG':'a.yaml'}
    assert M.selectors(env)=={k:env[k] for k in ('STAGE1_EVAL_CONFIG','TRAIN_DATA','NEWTASK_FT_VSA_CONFIG')}


def test_abc_dp_uses_native_training_resolver_without_build_stage_flags():
    script = M.ROOT / 'lerobot/skillVLA/abc/configs/train_skills/DP/submit_train_dp.sh'
    config, resolver, extra = M.config_and_resolver(script, [], {})
    assert config == script.parent / 'dp_config.yaml'
    assert resolver == script.parent / 'src/train_dp_config.py'
    assert extra == []


def test_droid_dp_uses_its_own_resolver_and_uppercase_stage():
    script = M.ROOT / 'lerobot/skillVLA/droid/configs/train_skills/DP/submit_train_dp.sh'
    config, resolver, extra = M.config_and_resolver(script, [], {})
    assert config == script.parent / 'dp_config.yaml'
    assert resolver == script.parent.parent / 'src/train_skills_config.py'
    assert extra == ['--stage', 'DP']


@pytest.mark.parametrize('stage', ['PT', 'FT'])
def test_droid_pi05_uses_shared_droid_resolver(stage):
    script = M.ROOT / f'lerobot/skillVLA/droid/configs/train_pi05/{stage}/submit_train.sh'
    config, resolver, extra = M.config_and_resolver(script, [], {})
    assert config == script.parent / f'pi05_{stage}_config.yaml'
    assert resolver == script.parent.parent / 'PT/src/train_pi05_config.py'
    assert extra == []


@pytest.mark.parametrize('selector', ['normalization_stats', 'pca_scope'])
def test_dataset_normalization_selector_is_not_a_dataset_upload(tmp_path, selector):
    (tmp_path / 'dataset').mkdir()
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({selector: 'dataset'}))
    assert not M.configured_file_inputs(config, tmp_path)


def test_dp_eval_file_payload_stages_dataset_and_checkpoint(tmp_path, monkeypatch):
    script = tmp_path / 'lerobot/skillVLA/droid/configs/train_skills/DP/eval/submit_eval.sh'
    script.parent.mkdir(parents=True)
    config, resolver = script.with_name('eval_config.yaml'), script.with_name('config.py')
    config.write_text('{}'); resolver.write_text('')
    dataset = tmp_path / 'dataset_DROID/coffee_joint_velocity'
    model = tmp_path / 'outputs_DROID/DP/coffee/checkpoints/100000/pretrained_model'
    dataset.mkdir(parents=True); model.mkdir(parents=True)
    payload = tmp_path / '.cache/dp_eval_settings/recipe.json'
    payload.parent.mkdir(parents=True)
    payload.write_text(json.dumps({'source_manifest': {'dataset_dir': str(dataset)},
                                   'policy_checkpoint_override': str(model)}))
    monkeypatch.setattr(M, 'config_and_resolver', lambda *a: (config, resolver, []))
    monkeypatch.setattr(M, 'run', lambda *a, **k: subprocess.CompletedProcess([], 0,
        stdout='export DP_ABLATION_SETTINGS_FILE=' + str(payload) + '\n'))
    _, settings = M.resolve_settings(script, [], {}, tmp_path)
    assert set(M.input_paths(settings, tmp_path)) == {dataset, model}


def test_libero_dp_stages_scene_map_and_pca_provenance(tmp_path):
    dataset = tmp_path / 'dataset_filtered/libero_90_full_full'
    dataset.mkdir(parents=True)
    scene_map = dataset.parent / 'skillvla_dataset' / dataset.name / 'eval_init_states.npz'
    scene_map.parent.mkdir(parents=True)
    scene_map.write_bytes(b'scene map')
    pca = dataset.parent / 'FSQ_dataset/libero_90_full_full/FSQ_inputs/run/skillset/action_probe_pca.npz'
    pca.parent.mkdir(parents=True)
    pca.write_bytes(b'basis')
    provenance = pca.with_name('skillset_manifest.json')
    provenance.write_text('{}')
    payload = dict(analysis_domain='libero', task_id_space='suite', source_manifest={
        'dataset_dir': str(dataset), 'pca_reference': {'path': str(pca)}})
    assert set(M.input_paths({'dp_ablation_settings_json': payload}, tmp_path)) == {
        dataset, scene_map, pca, provenance}
    scene_map.unlink()
    with pytest.raises(FileNotFoundError, match='Scene-exact'):
        M.input_paths({'dp_ablation_settings_json': payload}, tmp_path)


def test_droid_preparation_uses_cpu_resolver_with_explicit_source_and_workers():
    script = M.ROOT / 'lerobot/skillVLA/droid/configs/generate_training_dataset/download_dataset/prepare_dataset.sh'
    args = ['--download', '--dataset', 'coffee_making', '--workers', '16']
    config, resolver, extra = M.config_and_resolver(script, args, {})
    assert config == script.parent / 'dataset_config.yaml'
    assert resolver == script.parent / 'src/launch_prepare_dataset.py'
    assert extra == args


def test_preparation_plan_never_uploads_local_download_or_asks_for_gpu(tmp_path, monkeypatch, capsys):
    script = tmp_path / 'lerobot/skillVLA/droid/configs/generate_training_dataset/download_dataset/prepare_dataset.sh'
    script.parent.mkdir(parents=True)
    script.write_text('#!/bin/bash\n')
    config = script.with_name('dataset_config.yaml')
    raw = tmp_path / 'dataset_realworld/coffee'
    raw.mkdir(parents=True)
    (raw / 'partial.mp4').write_bytes(b'partial')
    config.write_text(yaml.safe_dump({'raw_root': str(raw)}))
    frozen = dict(dataset_root=str(tmp_path / 'dataset_DROID'), output_name='coffee',
                  raw_root=str(raw), workers=8, encoder_threads=1)
    monkeypatch.setattr(M, 'resolve_settings', lambda *a: (config, {'droid_prepare_settings': frozen}))
    monkeypatch.setattr(M, 'load_profile', lambda *a: dict(cpu_partition='dell_cpu', cpu_qos='cpu_qos'))
    monkeypatch.setattr(M, 'rpc', lambda *a, **k: pytest.fail('Plan must not use SSH'))
    assert M.launch(script, ['--download', '--yonsei-plan'], tmp_path, {}) == 0
    output = capsys.readouterr().out
    assert '"inputs": []' in output and '"gres": null' in output
    assert '"cpu_budget": 8' in output and '"partition": "dell_cpu"' in output


def test_preparation_freezes_resolved_config_and_preserves_hf_source(tmp_path, monkeypatch):
    root = tmp_path / 'source'; root.mkdir()
    rel = Path('lerobot/skillVLA/droid/configs/generate_training_dataset/download_dataset/dataset_config.yaml')
    config = root / rel; config.parent.mkdir(parents=True); config.write_text('workers: 4\n')
    raw = str(root / 'dataset_realworld/coffee/success/lerobot')
    frozen = dict(source_format='realworld_lerobot', raw_root=raw, workers=16,
                  realworld_action_mode='joint_velocity', hf_source={'repo':'owner/private', 'path':'dataset_realworld/coffee'})
    monkeypatch.setattr(M, 'code_files', lambda _: set())
    packet = tmp_path / 'packet'
    M.freeze(root, '/remote/frozen', {}, packet, config, set(), settings={'droid_prepare_settings':frozen})
    result = yaml.safe_load((packet / rel).read_text())
    assert result['raw_root'] == '/remote/frozen/dataset_realworld/coffee/success/lerobot'
    assert result['workers'] == 16 and result['hf_source'] == frozen['hf_source']


def test_preparation_rejects_missing_remote_hf_auth_before_copy_or_submission(tmp_path, monkeypatch):
    script=tmp_path/'lerobot/skillVLA/droid/configs/generate_training_dataset/download_dataset/prepare_dataset.sh'
    script.parent.mkdir(parents=True); script.write_text('#!/bin/bash\n')
    config=script.with_name('dataset_config.yaml'); config.write_text('{}')
    spec={'repo':'owner/private','path':'dataset_realworld/coffee'}
    settings={'droid_prepare_settings':dict(dataset_root=str(tmp_path/'dataset_DROID'),
        raw_root=str(tmp_path/'dataset_realworld/coffee'),output_name='coffee',workers=4,
        encoder_threads=1,hf_source=spec)}
    monkeypatch.setattr(M,'resolve_settings',lambda *a:(config,settings))
    monkeypatch.setattr(M,'load_profile',lambda *a:dict(cpu_partition='dell_cpu',cpu_qos='cpu_qos'))
    calls=[]
    def probe(host,base,action,**kwargs):
        calls.append(action)
        assert action=='probe' and kwargs['hf_source']==spec
        return {'missing':[],'hf_access':{'logged_in':False,'status':401}}
    monkeypatch.setattr(M,'rpc',probe)
    monkeypatch.setattr(M,'transfer',lambda *a,**k:pytest.fail('Do not copy when HF access fails'))
    with pytest.raises(ValueError,match='no CPU job was submitted'):
        M.launch(script,['--download','--yonsei'],tmp_path,{})
    assert calls==['probe'] and not (tmp_path/'.cache/yonsei_launches').exists()


def test_droid_fsq_uses_native_resolver_and_transfers_both_inputs(tmp_path):
    script = M.ROOT / 'lerobot/skillVLA/droid/configs/train_skills/FSQ/submit_train_fsq.sh'
    config, resolver, extra = M.config_and_resolver(script, [], {})
    assert config == script.parent / 'fsq_config.yaml'
    assert resolver == script.parent.parent / 'src/train_skills_config.py'
    assert extra == ['--stage', 'FSQ']
    dataset = tmp_path / 'dataset_DROID/converted_joint_velocity'
    skills = tmp_path / 'dataset_DROID/FSQ_dataset/converted_joint_velocity/FSQ_inputs/run/skillset'
    output = tmp_path / 'outputs_DROID/FSQ/FSQ3332_delta_pose'
    for path in (dataset, skills, output):
        path.mkdir(parents=True)
    settings = {'dataset_dir': str(dataset), 'skills_dir': str(skills),
                'droid_output_dir': str(output), 'fsq_num_epochs': 2000}
    assert set(M.input_paths(settings, tmp_path)) == {dataset, skills}


def test_droid_fsq_eval_native_resolver_and_frozen_last(tmp_path, monkeypatch):
    script = M.ROOT / 'lerobot/skillVLA/droid/configs/train_skills/FSQ/eval/submit_eval.sh'
    config, resolver, extra = M.config_and_resolver(script, [], {})
    assert resolver == script.parent / 'src/config.py' and extra == []
    assert config == script.parent / 'eval_config.yaml'
    assert M.selectors({'DROID_FSQ_EVAL_CONFIG': str(config)}) == {'DROID_FSQ_EVAL_CONFIG': str(config)}
    monkeypatch.setattr(M, 'code_files', lambda root: set())
    settings = {'droid_fsq_models_json': [{'run_name': 'joint', 'checkpoint': 100},
                 {'run_name': 'pose', 'checkpoint': 200}]}
    M.freeze(M.ROOT, '/remote/frozen', {}, tmp_path, config, set(), settings=settings)
    copied = yaml.safe_load((tmp_path / config.relative_to(M.ROOT)).read_text())
    assert copied['models'] == [{'run_name': 'joint', 'checkpoints': [100]},
                                {'run_name': 'pose', 'checkpoints': [200]}]


def test_droid_builtin_group_is_in_code_snapshot(tmp_path, monkeypatch):
    group = Path('lerobot/skillVLA/droid/configs/dataset_groups/without_deformable.v1.json')
    # A generic dataset_*/ ignore previously dropped this configuration folder.
    assert group in M.code_files(M.ROOT)
    monkeypatch.setattr(M, 'code_files', lambda root: {group})
    M.freeze(M.ROOT, '/remote/frozen', {}, tmp_path, None, set())
    assert (tmp_path / group).read_bytes() == (M.ROOT / group).read_bytes()


def test_fsq_evaluation_assets_travel_with_relocated_sources():
    files = M.code_files(M.ROOT)
    shared = Path('lerobot/skillVLA/libero/configs/train_skills/FSQ/eval')
    assert {shared / name for name in ['submit_eval.sh', 'eval_config.yaml',
        'src/run_eval.sbatch', 'src/skill_video_grid.js', 'src/skill_video_grid.css']} <= files
    assert Path('lerobot/skillVLA/droid/configs/train_skills/FSQ/eval/src/comparison_report.html') in files
    assert Path('lerobot/skillVLA/droid/configs/train_skills/FSQ/eval/src/latent_distribution.js') in files
    assert Path('lerobot/skillVLA/abc/configs/train_skills/DP/eval/src/together_template.html') in files
    assert not any('outputs' in path.parts for path in files)


def test_fsq_training_transfers_selected_skillset_instead_of_existing_parent(tmp_path):
    inputs = tmp_path / 'dataset_filtered/FSQ_dataset/libero_90_full_full/FSQ_inputs'
    selected = inputs / 'seg_power1/skillset'
    selected.mkdir(parents=True)
    raw = tmp_path / 'dataset_filtered/libero_90_full_full'
    raw.mkdir(parents=True)
    settings = dict(fsq_output_dir=str(tmp_path / 'outputs_filtered/FSQ/power1'),
                    fsq_inputs_dir=str(inputs), skillset_dir=str(selected), raw_dataset_dir=str(raw))
    assert set(M.input_paths(settings, tmp_path)) == {selected, raw}


def test_droid_dp_transfers_converted_corpus_not_external_raw_or_derived_view(tmp_path):
    configs = M.ROOT / 'lerobot/skillVLA/droid/configs'
    trainer = runpy.run_path(str(configs / 'train_skills/src/train_skills_config.py'))
    config = trainer['load_config'](configs / 'train_skills/DP/dp_config.yaml')
    source = tmp_path / 'dataset_DROID/converted'
    source.mkdir(parents=True)
    (source / 'conversion_manifest.json').write_text('{}')
    # An existing local derived view must not be sent: its source path is local.
    derived = source.with_name('converted_joint_velocity')
    derived.mkdir()
    config.update(project_root=str(tmp_path), source_dataset='converted',
        target_dataset=derived.name, dataset_root='dataset_DROID')
    config['droid_dataset']['group'] = 'all'
    plan = trainer['resolve'](config, 'DP')
    settings = {'dataset_dir': plan['source_dataset'], 'droid_output_dir': plan['output']}
    assert M.input_paths(settings, tmp_path) == [source]
    assert M.input_paths({'raw_root': '/data4/yeonsumia/raw',
                         'calibration_root': '/data4/yeonsumia/calibration'}, tmp_path) == []


def test_droid_resume_contract_survives_new_frozen_checkout_links(tmp_path):
    configs = M.ROOT / 'lerobot/skillVLA/droid/configs'
    trainer = runpy.run_path(str(configs / 'train_skills/src/train_skills_config.py'))
    dataset = tmp_path / 'persistent/dataset'
    dataset.mkdir(parents=True)
    (dataset / 'training_view_manifest.json').write_text('{"source_sha256":"same-corpus"}')
    aliases = [tmp_path / name for name in ('old-launch', 'new-launch')]
    for path in aliases:
        path.symlink_to(dataset, target_is_directory=True)
    plan = dict(stage='DP', dataset=str(aliases[0]), idle_filter={}, fps=15,
                action_dim=8, state_dim=8, output=str(tmp_path / 'outputs/run'))
    trainer['_contract']({}, plan)
    plan['dataset'] = str(aliases[1])
    trainer['_contract']({}, plan)


def test_mimicgen_eval_ignores_inherited_libero_work_dir(tmp_path, monkeypatch):
    script = tmp_path / 'lerobot/skillVLA/mimicgen/configs/train_skillVLA/FT/eval/submit_eval.sh'
    script.parent.mkdir(parents=True)
    resolver = script.parent / 'config.py'
    resolver.write_text('')
    config = script.parent / 'ft_eval_config.yaml'
    config.write_text('{}')
    monkeypatch.setenv('STAGE1_EVAL_WORK_DIR', '/old/libero/FT/eval')
    monkeypatch.setattr(M, 'config_and_resolver', lambda *a: (config, resolver, []))
    def resolve(command, **kwargs):
        assert kwargs['env']['STAGE1_EVAL_WORK_DIR'] == str(script.parent)
        return subprocess.CompletedProcess(command, 0, stdout='')
    monkeypatch.setattr(M, 'run', resolve)
    assert M.resolve_settings(script, [], {}, tmp_path) == (config, {})


def test_yonsei_resources_replace_local_gpu_and_scheduler_without_changing_model():
    source={'server':'rllab','project_root':'/src','train_nodelist':'node200',
            'train_partition':['debug'],'train_qos':'base_qos','slurm_submit_mode':'srun_existing',
            'slurm':{'gres':'gpu:B200:2','cpus':16,'memory':'128G'},
            'training':{'gradient_checkpointing':True,'checkpoint_archive':'scratch2'},
            'checkpoint':'005000','oracle':{'episode_exact':False},'initial_state_bank':''}
    profile={'train_partition':['a6000'],'train_qos':'big_qos','train_nodelist':'',
             'train_gres':'gpu:1'}
    out=M.portable(source,Path('/src'),'/remote/frozen',profile)
    assert out['slurm']=={'gres':'gpu:2','cpus':16,'memory':'128G'}
    assert out['train_partition']==['a6000'] and out['train_nodelist']==''
    assert out['train_qos']=='big_qos' and out['slurm_submit_mode']=='sbatch'
    assert out['project_root']=='/remote/frozen' and out['server']=='yonsei'
    assert out['checkpoint']=='005000' and out['oracle']==source['oracle']
    assert out['training']=={'gradient_checkpointing':True,'checkpoint_archive':''}


@pytest.mark.parametrize('archive', ['scratch', 'scratch2'])
def test_yonsei_disables_archive_retention_together_with_self_archiving(archive):
    source = {'training': {'checkpoint_archive': archive, 'keep_checkpoints': 1,
                           'gradient_checkpointing': True,
                           'schedule': {'steps': 20000, 'save_steps': [1000, 5000, 20000]}}}
    result = M.portable(source, Path('/src'), '/remote/frozen', {})
    assert result['training']['checkpoint_archive'] == ''
    assert result['training']['keep_checkpoints'] == -1
    assert result['training']['gradient_checkpointing'] is True
    assert result['training']['schedule'] == source['training']['schedule']
    assert source['training']['keep_checkpoints'] == 1
    # A second freeze must retain the safe, already-portable pair.
    assert M.portable(result, Path('/src'), '/remote/frozen', {}) == result


def test_yonsei_preserves_independent_local_checkpoint_retention():
    source = {'training': {'checkpoint_archive': '', 'keep_checkpoints': 1},
              'other': {'keep_checkpoints': 2}}
    assert M.portable(source, Path('/src'), '/remote/frozen', {}) == source


def test_explicit_yonsei_gpu_type_is_preserved_for_large_models():
    profile = {'train_gres': 'gpu:1'}
    source = {'slurm': {'gres': 'gpu:A6000:1'}}
    assert M.portable(source, Path('/src'), '/remote/frozen', profile) == source


def test_inputs_select_checkpoint_and_dataset_not_output_or_whole_roots(tmp_path):
    dataset=tmp_path/'dataset_filtered/train';dataset.mkdir(parents=True)
    output=tmp_path/'outputs_filtered/VSA/run';output.mkdir(parents=True)
    cp=output/'checkpoints/005000/pretrained_model';cp.mkdir(parents=True)
    settings={'dataset_root':str(dataset.parent),'skillvla_dataset_dir':str(dataset),
              'output_dir':str(output),'models_json':json.dumps([{'policy_path':str(cp)}])}
    assert set(M.input_paths(settings,tmp_path))=={dataset,cp}
    cfg=tmp_path/'config.yaml';cfg.write_text(yaml.safe_dump({'dataset_root':'dataset_filtered',
                                                          'output_dir':str(output)}))
    assert not M.configured_file_inputs(cfg,tmp_path)


def test_compact_term_stages_its_fixed_vsa_for_remote_evaluation(tmp_path):
    base = tmp_path / 'outputs_filtered/skillVLA_FT/VSA/base/checkpoints/005000/pretrained_model'
    term = tmp_path / 'outputs_filtered/skillVLA_FT/VSA/term/checkpoints/005000/pretrained_model'
    base.mkdir(parents=True)
    term.mkdir(parents=True)
    (base / 'config.json').write_text('{}')
    (base / 'model.safetensors').touch()
    (term / 'config.json').write_text(json.dumps({'termination_base_checkpoint': base.relative_to(tmp_path).as_posix()}))
    assert set(M.input_paths({'models_json': [{'policy_path': str(term)}]}, tmp_path)) == {base, term}
    (base / 'model.safetensors').unlink()
    with pytest.raises(FileNotFoundError, match='fixed VSA base'):
        M.input_paths({'models_json': [{'policy_path': str(term)}]}, tmp_path)


def test_skillvla_inputs_include_required_iss_beside_the_dataset(tmp_path):
    run = tmp_path / 'dataset_mimicgen/skillvla/coffee/run'
    dataset = run / 'skillvla'
    dataset.mkdir(parents=True)
    iss = run / 'skill_initial_state.npz'
    iss.touch()
    assert set(M.input_paths({'skillvla_dataset_dir': str(dataset)}, tmp_path)) == {dataset, iss}


def test_probe_detects_metadata_only_dataset_and_accepts_completed_copy(tmp_path):
    source = tmp_path / 'source'
    relative = Path('dataset_filtered/libero_10_full_5')
    dataset = source / relative
    (dataset / 'meta/episodes/chunk-000').mkdir(parents=True)
    (dataset / 'meta/info.json').write_text('{}')
    episode = dataset / 'meta/episodes/chunk-000/file-000.parquet'
    episode.write_bytes(b'episode metadata')
    base = tmp_path / 'remote'
    remote_dataset = base / relative
    (remote_dataset / 'meta').mkdir(parents=True)
    (remote_dataset / 'meta/info.json').write_text('{"remote": true}')
    (base / '.venv').symlink_to(sys.prefix, target_is_directory=True)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    sbatch = bin_dir / 'sbatch'
    sbatch.write_text('#!/bin/sh\nexit 0\n')
    sbatch.chmod(0o755)
    request = {'base': str(base), 'action': 'probe', 'inputs': [relative.as_posix()],
               'dataset_files': M.dataset_input_files([dataset], source)}

    def probe():
        result = subprocess.run([sys.executable, '-c', M.RPC], input=json.dumps(request),
            text=True, capture_output=True, check=True,
            env={**os.environ, 'PATH': str(bin_dir) + os.pathsep + os.environ['PATH']})
        return json.loads(result.stdout)

    assert probe()['missing'] == []
    assert probe()['incomplete'] == {relative.as_posix(): ['meta/episodes/chunk-000/file-000.parquet']}
    repaired = remote_dataset / episode.relative_to(dataset)
    repaired.parent.mkdir(parents=True)
    shutil.copy2(episode, repaired)
    assert probe()['incomplete'] == {}
    assert json.loads((remote_dataset / 'meta/info.json').read_text()) == {'remote': True}


def test_partial_dataset_transfer_preserves_existing_files(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(M, 'run', lambda command: calls.append(command))
    M.transfer('host', tmp_path, '/remote/dataset', directory=True, missing_only=True)
    assert '--ignore-existing' in calls[0]
    assert not any(arg.startswith('--delete') for arg in calls[0])


@pytest.mark.parametrize('family', ['groot', 'molmoact2'])
def test_ignored_native_baseline_package_can_import_from_frozen_snapshot(tmp_path, family):
    root, packet = tmp_path / 'repo', tmp_path / 'packet'
    root.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    (root / '.gitignore').write_text('third_party/\n')
    source = root / 'third_party' / ('lerobot_' + family)
    package = source / 'src/lerobot'
    policy = package / 'policies' / family
    policy.mkdir(parents=True)
    (package / '__init__.py').write_text('from .__version__ import __version__\n')
    (package / '__version__.py').write_text('__version__ = "native-fixture"\n')
    (policy / ('modeling_' + family + '.py')).write_text('NATIVE_POLICY = True\n')
    cache = package / '__pycache__'
    cache.mkdir()
    (cache / 'stale.py').write_text('raise RuntimeError("cached source leaked")\n')
    (package / 'model.safetensors').write_bytes(b'not runtime source')
    assert not any('third_party' in path.parts for path in M.code_files(root))

    M.freeze(root, '/remote/frozen', {}, packet, None, set(),
             settings={'baseline': family, 'model_source': str(source)})

    frozen = packet / source.relative_to(root) / 'src'
    code = ('import sys; sys.path.insert(0, sys.argv[1]); import lerobot; '
            f'from lerobot.policies.{family}.modeling_{family} import NATIVE_POLICY; '
            'assert lerobot.__file__ and lerobot.__version__ == "native-fixture"; '
            'assert NATIVE_POLICY')
    subprocess.run([sys.executable, '-I', '-S', '-c', code, str(frozen)], check=True)
    assert not (frozen / 'lerobot/__pycache__/stale.py').exists()
    assert not (frozen / 'lerobot/model.safetensors').exists()


def test_all_skillvla_shells_dispatch_early_and_parse():
    paths=subprocess.check_output(['rg','--files','lerobot/skillVLA','-g','*.sh'],cwd=M.ROOT,text=True).splitlines()
    for rel in paths:
        path=M.ROOT/rel
        subprocess.run(['bash','-n',str(path)],check=True,capture_output=True)
        if path.name=='remote.sh':continue
        code=path.read_text()
        assert '# SkillVLA remote dispatch' in code,rel
        assert code.index('# SkillVLA remote dispatch')<code.index('set -') if 'set -' in code else True


def test_source_helpers_keep_arguments_and_do_not_dispatch(tmp_path):
    script=tmp_path/'caller.sh'
    hook=M.ROOT/'lerobot/skillVLA/remote.sh'
    script.write_text('set -- --yonsei value\nsource '+str(hook)+'\nprintf "%s\\n" "$@"\n')
    # BASH_SOURCE[1] != $0 when sourced from another source helper.
    result=subprocess.run(['bash','-c','source "$1"','bash',str(script)],text=True,capture_output=True,check=True)
    assert result.stdout.splitlines()==['--yonsei','value']


@pytest.mark.parametrize('training,monitoring_failure', [(False, False), (True, False), (True, True)])
def test_real_staging_and_detached_runner_with_fake_transport(tmp_path,monkeypatch,training,monitoring_failure,capsys):
    root=tmp_path/'source';root.mkdir()
    remote=tmp_path/'remote';remote.mkdir()
    (remote/'.venv').symlink_to(sys.prefix,target_is_directory=True)
    entry=Path('lerobot/skillVLA/libero/configs/work') / ('submit_train.sh' if training else 'submit.sh')
    script=root/entry;script.parent.mkdir(parents=True)
    script.write_text('#!/bin/bash\nprintf "%s\\n" "$SBD_SERVER" "$@"\n')
    tool=root/'tools/remote/yonsei.py';tool.parent.mkdir(parents=True);shutil.copy2(SOURCE,tool)
    config=script.with_name('config.yaml');config.write_text('slurm: {gres: "gpu:B200:1"}\n')
    data=root/'dataset_filtered/train/data.txt';data.parent.mkdir(parents=True);data.write_text('tiny training input')
    dep=Path('tools/lerobot-libero/libero/libero')
    (root/dep).mkdir(parents=True)
    (root/dep/'__init__.py').write_text('FROZEN_CODE=True\n')
    (remote/dep/'init_files').mkdir(parents=True)
    (remote/dep/'init_files/fixture.pt').write_bytes(b'runtime states')
    (remote/dep/'__init__.py').write_text('OLD_CODE=True\n')
    unrelated=remote/'untouched.txt';unrelated.write_text('existing remote work')
    profile={'remote_host':'fake','remote_project_root':str(remote),'train_partition':['base'],
             'train_qos':'base_qos','train_nodelist':'','train_gres':'gpu:1'}
    monkeypatch.setattr(M,'load_profile',lambda root:profile)
    monkeypatch.setattr(M,'code_files',lambda root:{entry,tool.relative_to(root),config.relative_to(root),dep/'__init__.py'})
    monkeypatch.setattr(M,'resolve_settings',lambda *a:(config,{'dataset_dir':str(data.parent)}))
    from tools.remote import desk
    watchers=[]
    def monitor(root):
        watchers.append(root)
        if monitoring_failure:
            raise OSError(28, 'No space left on device')
    monkeypatch.setattr(desk,'ensure_daemon',monitor)
    calls=[]
    def rpc(host,base,action,**values):
        calls.append(action)
        result=subprocess.run([sys.executable,'-c',M.RPC],input=json.dumps({'base':base,'action':action,**values}),
                              text=True,capture_output=True,check=True)
        return json.loads(result.stdout)
    def transfer(host,source,target,directory=False):
        if directory:shutil.copytree(source,target,dirs_exist_ok=True)
        else:shutil.copy2(source,target)
    monkeypatch.setattr(M,'rpc',rpc);monkeypatch.setattr(M,'transfer',transfer)
    monkeypatch.chdir(root)
    assert M.launch(script,['--yonsei','a b','$(not a command)'],root,env={})==0
    if monitoring_failure:
        output=capsys.readouterr()
        assert 'Yonsei launch:' in output.out and 'Do not resubmit' in output.err
        assert 'already started' in output.err
        # The detached child is real, but the monitor failed before status polling.
        import time
        for _ in range(100):
            reports=list(remote.glob('.cache/yonsei_launches/*/status.json'))
            try:
                state=json.loads(reports[0].read_text()).get('state') if reports else None
            except json.JSONDecodeError:
                state=None  # The detached child may currently be writing it.
            if state=='COMPLETED':break
            time.sleep(.02)
    audit=next((root/'.cache/yonsei_launches').iterdir())
    manifest=json.loads((audit/'launch.json').read_text())
    work=Path(manifest['project']).parent
    assert (work/'status.json').exists()
    assert json.loads((work/'status.json').read_text())['state']=='COMPLETED'
    assert 'yonsei\na b\n$(not a command)' in (work/'console.log').read_text()
    assert (remote/'dataset_filtered/train/data.txt').read_text()=='tiny training input'
    assert unrelated.read_text()=='existing remote work'
    assert (Path(manifest['project']) / 'outputs_DROID').is_symlink()
    assert (Path(manifest['project']) / 'outputs_DROID').resolve() == remote / 'outputs_DROID'
    frozen=yaml.safe_load((Path(manifest['project'])/config.relative_to(root)).read_text())
    assert frozen['slurm']['gres']=='gpu:1'
    assert (Path(manifest['project'])/dep/'__init__.py').read_text()=='FROZEN_CODE=True\n'
    assert (Path(manifest['project'])/dep/'init_files/fixture.pt').read_bytes()==b'runtime states'
    assert 'start' in calls
    assert calls.count('start') == 1
    assert watchers == ([root] if training else [])
    if training:
        assert manifest['evaluation'] is None
        assert manifest['training']['checkpoint_sync'] is True
        assert manifest['training']['dataset'] == 'dataset_filtered/train'


def test_check_only_does_not_copy_or_launch(tmp_path,monkeypatch):
    script=tmp_path/'lerobot/skillVLA/a.sh';script.parent.mkdir(parents=True);script.write_text('exit 0')
    monkeypatch.setattr(M,'load_profile',lambda _: {})
    monkeypatch.setattr(M,'resolve_settings',lambda *a:(None,{}))
    monkeypatch.setattr(M,'rpc',lambda host,base,action,**kw: {'missing':[],'action':action})
    monkeypatch.setattr(M,'transfer',lambda *a,**kw:pytest.fail('must not copy'))
    assert M.launch(script,['--yonsei-check'],tmp_path,env={})==0
    assert not (tmp_path/'.cache/yonsei_launches').exists()


def test_remote_start_links_eval_results_to_normal_workspace(tmp_path):
    base = tmp_path / 'remote'
    base.mkdir()
    (base / '.venv').symlink_to(sys.prefix, target_is_directory=True)
    work = base / '.cache/yonsei_launches/test'
    project = work / 'project'
    runner = project / 'tools/remote/yonsei.py'
    runner.parent.mkdir(parents=True)
    runner.write_text('')  # No scheduler or GPU work in this staging check.
    relative = 'lerobot/skillVLA/libero/configs/train_skillVLA/FT/eval/outputs/run'
    target = base / relative
    target.mkdir(parents=True)
    (target / 'existing.txt').write_text('preserved')
    manifest = {'evaluation': {'output': relative, 'storage_project': str(base)}}
    request = {'base': str(base), 'action': 'start', 'work': str(work),
               'links': [], 'manifest': manifest}
    subprocess.run([sys.executable, '-c', M.RPC], input=json.dumps(request),
                   text=True, capture_output=True, check=True)
    link = project / relative
    assert link.is_symlink() and link.resolve() == target
    (link / 'index.html').write_text('report')
    assert (target / 'index.html').read_text() == 'report'
    assert (target / 'existing.txt').read_text() == 'preserved'


@pytest.mark.parametrize('relative', [
    'abc/configs/train_skillVLA/PT/eval/submit_eval.sh',
    'abc/configs/train_pi05/PT/eval/submit_eval.sh',
    'abc/configs/train_skills/DP/submit_train_dp.sh',
    'abc/configs/train_skills/FSQ/eval/submit_eval.sh',
    'libero/configs/train_skills/FSQ/eval/submit_eval.sh',
    'abc/configs/train_skillVLA/PT/Predictor/submit_train.sh',
    'libero/configs/train_skillVLA/FT/VSA/submit_train.sh',
    'libero/configs/train_skillVLA/PT/src/auxiliary/submit_auxiliary.sh',
    'libero/configs/train_skillVLA/build_data/src/submit_build_skillset.sh',
    'libero/configs/train_skills/build_data/src/submit_build_skillset.sh',
    'libero/configs/train_cyclic/pi05/FT/submit_train.sh',
    'libero/configs/train_groot/FT/submit_train.sh',
    'libero/configs/train_molmoact2/FT/eval/submit_eval.sh',
])
def test_native_workflow_config_discovery(relative):
    entry=M.ROOT/'lerobot/skillVLA'/relative
    config,resolver,extra=M.config_and_resolver(entry,[],{})
    assert config.is_file(),config
    assert resolver.is_file(),resolver


def test_component_selector_is_not_a_directory_input(tmp_path):
    vsa = tmp_path/'FT/VSA'
    vsa.mkdir(parents=True)
    config = vsa/'vsa_ft_config.yaml'
    config.write_text('stage1_component: VSA\n')
    assert M.configured_file_inputs(config, tmp_path) == set()
