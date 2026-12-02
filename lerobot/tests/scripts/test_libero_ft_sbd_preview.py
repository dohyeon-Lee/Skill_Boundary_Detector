"""Guard episode identity and saved-boundary selection in the FT comparison."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PATH = Path(__file__).resolve().parents[2] / 'skillVLA/libero/configs/train_skillVLA/FT/src/visualize_sbd.py'
spec = importlib.util.spec_from_file_location('libero_ft_sbd_preview', PATH)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


def metadata(dataset, ids, info):
    directory = dataset / 'meta/episodes'
    directory.mkdir(parents=True)
    pd.DataFrame({'episode_index': ids, 'length': [100] * len(ids)}).to_parquet(directory / 'file.parquet')
    (dataset / 'meta/info.json').write_text(json.dumps(info))


def test_subset_comparison_uses_original_recording_not_local_id(tmp_path):
    full, subset = tmp_path / 'full', tmp_path / 'subset'
    metadata(full, [0, 1, 12, 27], {})
    metadata(subset, [0, 1], {'source_dataset': 'full', 'source_episode_indices': [12, 27]})
    assert preview.original_episode_ids(subset) == {0: ('full', 12), 1: ('full', 27)}
    # Same local ID zero refers to different recordings in these two datasets.
    assert preview.original_episode_ids(full)[0] != preview.original_episode_ids(subset)[0]


def test_subset_mapping_rejects_ambiguous_origins(tmp_path):
    metadata(tmp_path, [0, 1], {'source_dataset': 'parent', 'source_episode_indices': [7, 7]})
    with pytest.raises(ValueError, match='Invalid source_episode_indices'):
        preview.original_episode_ids(tmp_path)


def test_preview_rejects_recut_boundaries_instead_of_displaying_them(tmp_path):
    curves = tmp_path / 'curves'
    curves.mkdir()
    np.savez(curves / 'ep0000007.npz', boundaries=[0, 40, 100], mean_val=.2)
    bounds = {key: np.array(value) for key, value in {
        'episode_id': [7, 7], 'task_id': [3, 3], 'skill_index': [1, 0],
        'frame_start': [40, 0], 'frame_end': [100, 40], 'tokens': [5, 8],
    }.items()}
    build = {'bounds': bounds, 'skillset': tmp_path, 'run': tmp_path,
             'source': 'source', 'metadata': pd.DataFrame({'length': [100]}, index=[7])}
    assert preview.saved_episode(build, 7)['skills'] == [(0, 40, 8), (40, 100, 5)]
    np.savez(curves / 'ep0000007.npz', boundaries=[0, 45, 100], mean_val=.2)
    with pytest.raises(ValueError, match='differ from FT labels'):
        preview.saved_episode(build, 7)


def test_preview_does_not_confuse_pt_reference_and_own_threshold_caches(tmp_path):
    source = tmp_path / 'full'
    contract = {'segmentation': {'mode': 'gaussian_x0hat', 'dataset_name': 'full',
                               'detector': {'boundary_threshold_mode': 'global_mean', 'initial_mask_frames': 0}}}
    for name, own in [('globalref', False), ('globalmean', True)]:
        directory = source / '_work' / name / 'skillset'
        directory.mkdir(parents=True)
        threshold = directory / 'global_boundary_threshold.json' if own else tmp_path / 'pt/global_boundary_threshold.json'
        manifest = {'mode': 'gaussian_x0hat', 'dataset_name': 'full',
                    'policy_path': '/outputs/DP/model/checkpoints/010000/pretrained_model',
                    'detector': {'boundary_threshold_mode': 'global_mean', 'global_threshold_path': str(threshold)}}
        (directory / 'skillset_manifest.json').write_text(json.dumps(manifest))
    reference, _ = preview.find_skillset(source / 'FSQ333_ft_grounded', contract)
    own, _ = preview.find_skillset(source / 'FSQ333_ft_own_grounded', contract)
    assert reference.parent.name == 'globalref'
    assert own.parent.name == 'globalmean'


@pytest.fixture
def preview_config(tmp_path, monkeypatch):
    config = {'project_root': str(tmp_path), 'dataset_root': 'data', 'outputs_root': 'outputs',
              'dataset': {'source': 'full', 'run': 'FSQ333_2000_ft_grounded',
                          'prepare_selected': True, 'pca_source': 'ft', 'mean_source': 'pt',
                          'episode_selection': 'per_task', 'n_episodes': 1, 'episode_ids': [[1], [0]]},
              'sbd_preview': {'builds': [{'label': 'old comparison', 'source': 'old',
                                         'run': 'FSQ333_2000_ft_grounded'}]}}
    path = tmp_path / 'common.yaml'
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(preview, '_merge_global', lambda *a: config)
    def build(root, data, label):
        assert data['source'] in {'full', 'chosen', 'old'}
        return {'run': root / data['source'] / data['run'], 'raw': root.parent / data['source'],
                'metadata': pd.DataFrame({'length': [100, 100, 100]}, index=[0, 1, 2]),
                'original': {ep: ('full', ep) for ep in range(3)}, 'label': label,
                'source': data['source'], 'fsq': ('fsq', '2000'), 'info': {'skill_fsq_levels': [3, 3, 3]},
                'bounds': {'episode_id': np.array([0, 1, 2]), 'task_id': np.array([0, 0, 1])},
                'skillset': tmp_path / 'curves'}
    monkeypatch.setattr(preview, 'load_build', build)
    monkeypatch.setattr(preview, 'saved_episode', lambda build, ep:
                        {'episode_id': ep, 'task_id': 0 if ep < 2 else 1, 'length': 100})
    return path, config


@pytest.mark.parametrize('pca,mean,tag', [
    ('ft', 'pt', 'FSQ333_2000_ft_grounded'),
    ('pt', 'pt', 'FSQ333_2000_ft_grounded_pcapt'),
    ('ft', 'ft', 'FSQ333_2000_ft_own_grounded'),
    ('pt', 'ft', 'FSQ333_2000_ft_own_grounded_pcapt')])
def test_default_previews_entire_source_and_current_choices_not_training_limit(
        preview_config, monkeypatch, pca, mean, tag):
    path, config = preview_config
    config['dataset'].update(pca_source=pca, mean_source=mean)
    path.write_text(yaml.safe_dump(config))
    proof = Path(config['project_root']) / 'data/skillvla/full' / tag / 'segmentation_contract.json'
    proof.parent.mkdir(parents=True)
    proof.touch()
    import train_skills_config
    def forbid_subset(*a):
        raise AssertionError('Source-wide preview must not materialize/require a selected FT subset')
    monkeypatch.setattr(train_skills_config, 'resolve_selected_ft_data', forbid_subset)
    plan, reference, builds, groups = preview.selection(path)
    assert plan['episodes'] == [0, 1, 2]
    assert len(groups) == 3 and len(builds) == 1
    assert reference['run'].name == tag
    assert plan['selection']['n_episodes'] == 'all'
    assert plan['selection']['episode_ids'] == []
    assert plan['scope'] == 'source'
    assert config['dataset']['n_episodes'] == 1  # Training config remains unchanged.


def test_target_uses_prepared_training_build_and_compare_list_is_explicit(preview_config, monkeypatch):
    path, config = preview_config
    proof = Path(config['project_root']) / 'data/skillvla/chosen' / config['dataset']['run'] / 'segmentation_contract.json'
    proof.parent.mkdir(parents=True)
    proof.touch()
    import train_skills_config
    from copy import deepcopy
    def selected(cfg):
        result = deepcopy(cfg)
        result['dataset'].update(source='chosen', prepare_selected=False, episode_ids=[])
        return result
    monkeypatch.setattr(train_skills_config, 'resolve_selected_ft_data', selected)
    monkeypatch.setattr(preview, 'resolve_training_episodes', lambda *a: [1, 2])
    plan, reference, builds, groups = preview.selection(path, selected_episodes=True)
    assert plan['scope'] == 'selected' and plan['episodes'] == [1, 2]
    assert reference['source'] == 'chosen' and len(builds) == 1
    _, _, builds, _ = preview.selection(path, selected_episodes=True, compare_builds=True)
    assert [b['source'] for b in builds] == ['old']


def test_report_identity_is_independent_of_workspace_root(preview_config, monkeypatch):
    _, config = preview_config
    data = config['dataset']
    first = preview.output_path(data).name
    monkeypatch.setattr(preview, 'FT_DIR', Path('/remote/project/FT'))
    assert preview.output_path(data).name == first
