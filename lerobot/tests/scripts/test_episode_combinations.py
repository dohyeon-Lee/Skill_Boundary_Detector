"""Combination IDs refer to deterministic source/task-local episode selections."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[2] / 'skillVLA/libero/configs/train_skillVLA/FT/src'
sys.path.insert(0, str(HERE))
import episode_combinations as C
import combination_preview as P


@pytest.fixture
def config(tmp_path):
    source = tmp_path / 'data/full/data/chunk-000'
    source.mkdir(parents=True)
    # Deliberately interleaved IDs. Positions are sorted within each task.
    pd.DataFrame({'episode_index': [8, 1, 6, 3, 9, 2],
                  'task_index': [1, 0, 0, 1, 0, 1]}).to_parquet(source / 'file.parquet')
    return {'project_root': str(tmp_path), 'dataset_root': 'data',
            'dataset': {'source': 'full', 'prepare_selected': True,
                        'combination_seed': 42, 'n_combinations': 5, 'combination_id': [],
                        'n_episodes': 1, 'episode_ids': []}}


def test_catalogue_is_unique_reproducible_and_stable_when_count_grows(config):
    cat = C.catalogue(config)
    assert cat == C.catalogue(config)
    assert len({tuple(r['source_episode_ids']) for r in cat['combinations']}) == 5
    for row in cat['combinations']:
        assert row['task_ids'] == [0, 1]
        assert row['source_episode_ids'] == [[1, 6, 9][row['episode_ids'][0][0]],
                                              [2, 3, 8][row['episode_ids'][1][0]]]
    config['dataset']['n_combinations'] = 8
    grown = C.catalogue(config)
    assert grown['combinations'][:5] == cat['combinations']
    assert grown['signature'] == cat['signature']
    config['dataset']['combination_seed'] = 7
    assert C.catalogue(config)['combinations'] != grown['combinations']


def test_first_combination_is_always_the_first_episode_of_every_task(config):
    for seed in (0, 7, 42):
        config['dataset']['combination_seed'] = seed
        cat = C.catalogue(config)
        first = cat['combinations'][0]
        assert first == {'combination_id': 1, 'is_baseline': True, 'task_ids': [0, 1],
                         'episode_ids': [[0], [0]], 'source_episode_ids': [1, 2]}
        assert all(row['episode_ids'] != first['episode_ids'] for row in cat['combinations'][1:])
        config['dataset']['combination_id'] = [1]
        assert C.resolve(config)['dataset']['episode_ids'] == [[0], [0]]
    config['dataset']['n_combinations'] = 1
    assert C.catalogue(config)['combinations'] == [first]


@pytest.mark.parametrize('field,value', [('combination_seed', -1), ('combination_seed', True),
                                       ('n_combinations', 0), ('n_combinations', 10)])
def test_invalid_catalogue_is_rejected(config, field, value):
    config['dataset'][field] = value
    with pytest.raises(ValueError):
        C.catalogue(config)


def test_training_combination_id_matches_preview_and_overrides_manual_ep_choices(config):
    cat = C.catalogue(config)
    config['dataset'].update(combination_id=[3], episode_ids=[[0], [0]], n_episodes=99)
    frozen = deepcopy(config)
    result = C.resolve(config)
    assert result['dataset']['episode_ids'] == cat['combinations'][2]['episode_ids']
    assert result['dataset']['n_episodes'] == 1
    assert result['dataset']['resolved_combination']['source_episode_ids'] == cat['combinations'][2]['source_episode_ids']
    assert result['dataset']['combination_id'] == []
    assert config == frozen
    assert C.resolve(result) == result  # Never reinterpret a prepared alias.


@pytest.mark.parametrize('ids', [[0], [6], [1, 2], True])
def test_invalid_combination_id_fails(config, ids):
    config['dataset']['combination_id'] = ids
    with pytest.raises(ValueError):
        C.resolve(config)


@pytest.mark.parametrize('fail_second', [False, True])
def test_batch_builds_sequentially_restores_gpu_and_never_submits_ft(tmp_path, monkeypatch, fail_second):
    children = [{'id': i, 'bundle': str(tmp_path / f'child{i}'), 'html': 'unused'} for i in [1, 2, 3]]
    spec = {'children': children, 'output': str(tmp_path / 'report')}
    P.selected.write_json(tmp_path / 'preparation.json', spec)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3')
    monkeypatch.setattr(P, 'ready', lambda *a: None)
    calls = []
    def build(bundle):
        assert P.os.environ['CUDA_VISIBLE_DEVICES'] == '3'
        calls.append(bundle.name)
        P.os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Single preview renders on CPU.
        if fail_second and len(calls) == 2:
            raise RuntimeError('build failed')
    monkeypatch.setattr(P.preview_build, 'run', build)
    monkeypatch.setattr(P, 'gallery', lambda *a: calls.append('gallery'))
    def no_ft(*a, **k):
        raise AssertionError('Combination preview must not submit FT')
    monkeypatch.setattr(P.parallel, 'submit', no_ft)
    if fail_second:
        with pytest.raises(RuntimeError):
            P.run(tmp_path)
        assert calls == ['child1', 'child2']
    else:
        assert P.run(tmp_path) == 0
        assert calls == ['child1', 'child2', 'child3', 'gallery']
    status = json.loads((tmp_path / 'preparation_status.json').read_text())
    assert status['completed'] == (1 if fail_second else 3)
    assert status['training_submitted'] is False


def test_gallery_has_horizontal_wheel_and_training_ids(config, tmp_path):
    cat = C.catalogue(config)
    children = []
    for row in cat['combinations']:
        cid = row['combination_id']
        folder = tmp_path / f'combination_{cid:03d}'
        folder.mkdir()
        (folder / 'index.html').write_text('<html><head></head><body><div class="grid"><div class="card"></div></div></body></html>')
        children.append({'id': cid, 'html': str(folder / 'index.html')})
    P.gallery({'output': str(tmp_path), 'catalogue': cat, 'children': children,
               'choices': {'pca_source': 'ft', 'mean_source': 'pt'}})
    page = (tmp_path / 'index.html').read_text()
    assert page.count('<iframe ') == 5
    assert '조합 1 · 기준 조합: 각 task의 첫 에피소드' in page
    assert 'combination_id: [3]' in page
    assert 'combination_003/horizontal.html' in page
    horizontal = (tmp_path / 'combination_003/horizontal.html').read_text()
    assert "addEventListener('wheel'" in horizontal
    assert 'overflow-x:auto' in horizontal
    assert json.dumps(cat['combinations'][2], ensure_ascii=False) in horizontal


def test_partial_build_cannot_be_reused_without_selected_build_proof(tmp_path, monkeypatch):
    build = tmp_path / 'build'
    build.mkdir()
    P.selected.write_json(tmp_path / 'preparation.json',
        {'build_run': str(build), 'identity': 'expected', 'preview_config': 'unused'})
    monkeypatch.setattr(P.preview, 'selection', lambda *a, **k: 'ready')
    child = {'id': 1, 'bundle': str(tmp_path)}
    assert P.ready(child) is None
    P.selected.write_json(build / 'selected_ft_build.json', {'identity': 'wrong'})
    with pytest.raises(ValueError, match='mismatched'):
        P.ready(child)
    P.selected.write_json(build / 'selected_ft_build.json', {'identity': 'expected'})
    assert P.ready(child) == 'ready'
