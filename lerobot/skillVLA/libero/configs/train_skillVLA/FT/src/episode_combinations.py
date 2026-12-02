"""Deterministic, source-specific one-episode-per-task combinations."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def catalogue(config):
    data = config['dataset']
    seed, count = data.get('combination_seed', 42), data.get('n_combinations', 5)
    if type(seed) is not int or seed < 0:
        raise ValueError('dataset.combination_seed must be a nonnegative integer')
    if type(count) is not int or count < 1:
        raise ValueError('dataset.n_combinations must be a positive integer')
    source = Path(config['project_root']) / config['dataset_root'] / data['source']
    files = sorted((source / 'data').rglob('*.parquet'))
    if not files:
        raise FileNotFoundError(f'Original episode/task data missing: {source}')
    pairs = pd.concat([pd.read_parquet(p, columns=['episode_index', 'task_index'])
                       for p in files], ignore_index=True).drop_duplicates()
    if pairs.empty or pairs.episode_index.duplicated().any():
        raise ValueError('Each nonempty source episode must belong to exactly one task')
    tasks = sorted(int(t) for t in pairs.task_index.unique())
    episodes = [sorted(int(ep) for ep in pairs[pairs.task_index == task].episode_index) for task in tasks]
    capacity = math.prod(map(len, episodes))
    if count > capacity:
        raise ValueError(f'Requested {count} unique combinations, but this source has only {capacity}')
    identity = {'schema': 2, 'first_combination': 'first_per_task',
                'source': data['source'], 'seed': seed,
                'task_ids': tasks, 'task_episode_ids': episodes}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    rng = np.random.Generator(np.random.PCG64(seed))
    baseline = tuple(0 for _ in tasks)
    rows = [{'combination_id': 1, 'is_baseline': True, 'task_ids': tasks,
             'episode_ids': [[0] for _ in tasks],
             'source_episode_ids': [eps[0] for eps in episodes]}]
    seen = {baseline}
    while len(rows) < count:
        positions = tuple(int(rng.integers(len(eps))) for eps in episodes)
        if positions in seen:
            continue
        seen.add(positions)
        rows.append({'combination_id': len(rows) + 1, 'is_baseline': False, 'task_ids': tasks,
                     'episode_ids': [[pos] for pos in positions],
                     'source_episode_ids': [eps[pos] for eps, pos in zip(episodes, positions, strict=True)]})
    return {**identity, 'signature': signature, 'count': count, 'combinations': rows}


def resolve(config):
    """A chosen combination overrides manual episode ordinals, retaining provenance."""
    data = config.get('dataset', {})
    chosen = data.get('combination_id', [])
    if chosen == []:
        return config
    if type(chosen) is int:
        chosen = [chosen]
    if not isinstance(chosen, list) or len(chosen) != 1 or type(chosen[0]) is not int or chosen[0] < 1:
        raise ValueError('dataset.combination_id must be [] or one 1-based ID, e.g. [3]')
    if not data.get('prepare_selected', False):
        raise ValueError('combination_id requires prepare_selected: true for combination-specific PCA/labels')
    cat = catalogue(config)
    if chosen[0] > cat['count']:
        raise ValueError(f"combination_id {chosen[0]} is outside 1..{cat['count']}")
    row = cat['combinations'][chosen[0] - 1]
    result = deepcopy(config)
    result['dataset'].update(episode_selection='per_task', n_episodes=1,
        episode_ids=row['episode_ids'], combination_id=[],
        resolved_combination={'id': row['combination_id'], 'seed': cat['seed'],
                              'signature': cat['signature'], 'source_episode_ids': row['source_episode_ids']})
    return result
