"""Real tiny FSQ train -> encode -> DROID video HTML, with immutable sources."""
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import shutil
import sys

import numpy as np
import pytest

from test_droid_fsq_action_space import skills, config_for
from test_droid_training import source, view, TRAIN, CONFIGS

SRC = CONFIGS / 'train_skills/FSQ/eval/src'
PLAN = runpy.run_path(str(SRC / 'config.py'))
spec = importlib.util.spec_from_file_location('test_droid_fsq_eval_runner', SRC / 'run_eval.py')
RUN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RUN)


@pytest.fixture
def evaluated_models(skills, tmp_path):
    import torch
    torch.set_num_threads(1)
    dataset, original = skills
    skillset = dataset.parent / 'FSQ_dataset' / dataset.name / 'FSQ_inputs/test_segments/skillset'
    shutil.copytree(original, skillset)
    configs = []
    for mode, levels in [('joint_velocity', [3, 3, 3]), ('delta_pose', [3, 3, 3, 2]),
                         ('delta_pose_target', [3, 3, 3]), ('delta_pose_actual', [3, 3, 3])]:
        cfg = config_for(dataset, mode)
        cfg.update(outputs_root=str(tmp_path / 'outputs_DROID'), skillset_seg_name='test_segments',
            fsq_run_name='tiny_' + mode, fsq_quantizer={'type': 'fsq', 'levels': levels},
            fsq_hidden_dim=16, fsq_num_layers=1, fsq_num_epochs=1, fsq_batch_size=1,
            fsq_num_workers=0, fsq_checkpoint_every=1, fsq_wandb_project=None,
            fsq_boundary_aug_pmax_step=1)
        plan = TRAIN['resolve'](cfg, 'FSQ')
        TRAIN['_contract'](cfg, plan)
        TRAIN['run_fsq'](cfg, plan)
        configs.append((cfg, plan))
    cfg = dict(configs[0][0], models=[Path(p['output']).name for _, p in configs], checkpoint='last',
        output_name='tiny_eval', task_ids='all', max_tasks=0, episodes_per_task=1,
        boundary_jitter_sweep=True, resume=True, device='cpu', camera='exterior_2')
    return cfg, dataset, skillset


def test_two_actions_real_encoding_video_gallery_compare_and_resume(evaluated_models):
    cfg, dataset, skillset = evaluated_models
    protected = [*skillset.rglob('*.npz'), *dataset.glob('data/**/*.parquet')]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    plan = PLAN['build_settings'](cfg)
    assert [r['action_space'] for r in plan['models']] == [
        'joint_velocity', 'delta_pose', 'delta_pose_target', 'delta_pose_actual']
    RUN.evaluate(plan)
    assert (Path(plan['output']) / 'compare/index.html').is_file()
    analysis = Path(plan['output']) / 'analysis'
    report = json.loads((analysis / 'report.json').read_text())
    assert report['same_ordered_skills'] and len(report['models']) == 4
    assert (analysis / 'summary.csv').is_file() and (analysis / 'code_profiles.csv').is_file()
    assert (analysis / 'analysis_complete.json').is_file()
    assert 'Code usage' in (Path(plan['output']) / 'compare/index.html').read_text()
    for model, row in zip(report['models'], plan['models'], strict=True):
        assert model['skills'] == 4 and len(model['codes']) == np.prod(row['levels'])
        assert sum(c['count'] for c in model['codes']) == 4
        assert model['motion']['path']['query_count'] == 4
        for code in model['codes']:
            if code['count']:
                assert np.asarray(code['mean_xyz_path_cm']).shape == (16, 3)
                assert len(code['representative_xyz_paths_cm']) == len(code['representatives'])
            for clip in code['representatives']:
                assert (analysis / clip['href'].split('#')[0]).is_file()
                assert clip['group'] in ('near', 'middle', 'far')
                assert 0 <= clip['distance_percentile'] <= 1
            assert len({(r['episode_id'], r['skill_index']) for r in code['representatives']}) == len(code['representatives'])
            continuous = code['continuous_selection']
            assert len(continuous['coordinates']) == code['count']
            assert len(continuous['representatives']) == len(code['representatives'])
            assert len(continuous['representative_xyz_paths_cm']) == len(continuous['representatives'])
    html = (analysis / 'index.html').read_text()
    assert '움직임이 비슷한 스킬끼리' in html and '코드를 눌러서' in html
    assert '높이 · XZ' in html and '수평 · XY' in html and '3차원 · XYZ' in html
    assert 'trajectory-panels' in html and 'wireMotionPlots(c,prefix)' in html
    assert 'setPointerCapture' in html and "addEventListener('wheel'" in html
    assert 'class RepresentativeVideos' in html and 'startWhenReady()' in html
    assert '중심부터 가장 먼 움직임까지' in html and '중간 거리 3개' in html
    assert '② FSQ 연속값 기준' in html and 'latent-detail' in html
    assert 'class FSQDistributionViewer' in html and 'whole-fsq-space' in html
    assert '표본 추출 없음' in html and '반올림 경계면 표시' in html
    assert '__LATENT_DISTRIBUTION_JS__' not in html
    assert '__REPRESENTATIVE_VIDEOS_JS__' not in html
    assert '__FSQ_REPORT_JSON__' not in html and '<script src=' not in html
    snapshots = {}
    for row in plan['models']:
        out = Path(row['output'])
        summary = json.loads((out / 'evaluation_complete.json').read_text())
        assert summary['verified'] and summary['episode_count'] == 2 and summary['skill_occurrences'] == 4
        assert summary['levels'] == row['levels'] and summary['camera'] == 'exterior_2'
        tokens = np.load(out / 'artifacts/skill_latents.npz')['tokens']
        with np.load(out / 'artifacts/continuous_latents.npz') as continuous:
            assert np.array_equal(continuous['tokens'], tokens)
            assert continuous['bounded'].shape == (len(tokens), len(row['levels']))
            assert np.isfinite(continuous['encoder_raw']).all()
            levels = np.asarray(row['levels'])
            strides = np.cumprod(np.r_[1, levels[:-1]])
            recovered = ((np.round(continuous['bounded']) + levels // 2).astype(int) * strides).sum(axis=1)
            assert np.array_equal(recovered, tokens)
        assert len(tokens) == 4 and ((0 <= tokens) & (tokens < np.prod(row['levels']))).all()
        assert (out / 'artifacts/skill_boundary_jitter_sweep.npz').is_file()
        manifest = json.loads((out / 'metrics/manifest.json').read_text())
        for record in manifest['records'].values():
            video = out / record['video_path']
            assert video.is_file() and not video.is_symlink()
        snapshots[out] = (out / 'artifacts/skill_latents.npz').stat().st_mtime_ns
    RUN.evaluate(plan)
    assert (Path(plan['output']) / 'compare/index.html').read_text().count('FSQ_ANALYSIS_START') == 1
    assert all((out / 'artifacts/skill_latents.npz').stat().st_mtime_ns == stamp for out, stamp in snapshots.items())
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    changed = PLAN['build_settings'](dict(cfg, camera='wrist'))
    with pytest.raises(ValueError, match='different request'):
        RUN.evaluate(changed)
    with pytest.raises(FileNotFoundError, match='checkpoint missing'):
        PLAN['build_settings'](dict(cfg, checkpoint=999))
    (skillset / 'skillset_manifest.json').write_text('changed')
    with pytest.raises(ValueError, match='SHA256'):
        PLAN['build_settings'](cfg)


@pytest.mark.parametrize('change', [dict(output_name='../escape'), dict(camera='top'),
    dict(episodes_per_task=0), dict(resume='false'), dict(task_ids=[1, 1])])
def test_invalid_config_before_any_model_or_submission(change):
    cfg = TRAIN['load_config'](CONFIGS / 'train_skills/FSQ/fsq_config.yaml')
    cfg.update(models=['dummy'], **change)
    with pytest.raises(ValueError):
        PLAN['build_settings'](cfg)


def test_gallery_cap_keeps_rare_tasks_and_random_selection_is_reproducible():
    available = {0: [7], 1: [2, 4], 2: [11, 12, 13, 14, 15, 16]}
    plan = dict(task_ids='all', max_tasks=0, seed=42, episodes_per_task=5, episode_selection='first')
    assert RUN.gallery_selection(available, plan) == {0: [7], 1: [2, 4], 2: [11, 12, 13, 14, 15]}
    plan['episode_selection'] = 'random'
    assert RUN.gallery_selection(available, plan) == RUN.gallery_selection(available, plan)
    plan['task_ids'] = [99]
    with pytest.raises(ValueError, match='no selected'):
        RUN.gallery_selection(available, plan)


def test_libero_motion_adapter_reuses_sealed_checkpoint_and_video(evaluated_models):
    cfg, dataset, skillset = evaluated_models
    plan = PLAN['build_settings'](cfg)
    RUN.evaluate(plan)
    row = plan['models'][0]
    output = Path(row['output'])
    protected = [Path(row['model_path']), output / 'artifacts/skill_latents.npz']
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    shared = Path(__file__).resolve().parents[2] / 'skillVLA/libero/configs/train_skills/FSQ/eval/src'
    module = RUN.module(shared / 'motion_analysis.py', 'test_libero_motion_adapter')
    # Natural episode order in a sealed artifact can differ from sorted filenames.
    metadata = [dict(episode_id=i, skill_index=0, frame_start=0, frame_end=3) for i in [0, 2, 10]]
    arrays = {key: np.asarray([r[key] for r in metadata]) for key in metadata[0]}
    permuted = [metadata[i] for i in [2, 0, 1]]
    aligned = module.align_source(arrays, ([10, 0, 2], [10, 0, 2], [10, 0, 2], permuted))
    assert aligned[:3] == ([0, 2, 10], [0, 2, 10], [0, 2, 10])
    assert aligned[3] == metadata
    with pytest.raises(ValueError, match='identities differ'):
        module.align_source(arrays, ([0], [0], [0], metadata[:1]))
    page = module.build_report(output / 'metrics/manifest.json', dataset_dir=dataset, skillset_dir=skillset)
    assert page.is_file()
    report = json.loads((page.parent / 'report.json').read_text())
    assert len(report['models']) == 1 and report['models'][0]['display_name'] == 'LIBERO 표준 FSQ'
    assert report['models'][0]['skills'] == 4
    for code in report['models'][0]['codes']:
        for variant in [code, code['continuous_selection']]:
            for clip in variant['representatives']:
                assert (page.parent / clip['href'].split('#')[0]).is_file()
    stamp = page.stat().st_mtime_ns
    assert module.build_report(output / 'metrics/manifest.json', dataset_dir=dataset, skillset_dir=skillset) == page
    assert page.stat().st_mtime_ns == stamp  # Identical replay/source uses the sealed cache.
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    reporter = RUN.module(shared / 'report.py', 'test_libero_motion_link_report')
    manifest = json.loads((output / 'metrics/manifest.json').read_text())
    payload = reporter.report_payload(manifest)
    payload['motion_analysis'] = 'analysis/index.html'
    html = reporter.write_html_report(output, payload).read_text()
    assert 'EEF / continuous FSQ motion atlas' in html and 'analysis/index.html' in html


def test_libero_main_source_uses_archived_intervals(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    shared = Path(__file__).resolve().parents[2] / 'skillVLA/libero/configs/train_skills/FSQ/eval/src'
    module = RUN.module(shared / 'motion_analysis.py', 'test_libero_sealed_intervals')
    data = tmp_path / 'data'; data.mkdir()
    states, actions = np.arange(48).reshape(6, 8), np.arange(42).reshape(6, 7)
    pq.write_table(pa.table(dict(episode_index=[4] * 6, frame_index=list(range(6)),
        **{'observation.state': states.tolist(), 'action': actions.tolist()})), data / 'source.parquet')
    # Preserve the archived boundary at frame 2, without consulting a rebuilt skillset.
    arrays = dict(tokens=np.array([0, 1]), episode_id=np.array([4, 4]), task_id=np.array([2, 2]),
        skill_index=np.array([0, 1]), frame_start=np.array([0, 2]), frame_end=np.array([2, 6]), length=np.array([2, 4]))
    _, recovered_states, recovered_actions, metadata = module.sealed_dataset_source(tmp_path, arrays)
    assert np.array_equal(recovered_states[1], states[2:6])
    assert np.array_equal(recovered_actions[0], actions[:2])
    assert metadata[1]['length'] == 4
    arrays['frame_end'][1] = 7
    with pytest.raises(ValueError, match='Invalid sealed skill interval'):
        module.sealed_dataset_source(tmp_path, arrays)
