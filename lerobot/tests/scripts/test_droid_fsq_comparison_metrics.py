"""Motion cohesion must not reward code collapse or same-episode leakage."""
from pathlib import Path
import runpy

import numpy as np

M = runpy.run_path(str(Path(__file__).resolve().parents[2] /
    'skillVLA/droid/configs/train_skills/FSQ/eval/src/comparison_metrics.py'))


def test_mixed_radix_axes_and_partial_collapse():
    tokens = np.array([2, 5, 8, 11, 14, 17, 20, 23, 26] * 3)
    value = M['usage'](tokens, [3, 3, 3])
    assert value['used'] == 9 and np.isclose(value['effective'], 9)
    assert value['axes'][0]['counts'] == [0, 0, 27]
    assert value['axes'][1]['counts'] == [9, 9, 9]
    # FSQ dimension zero is the fastest-varying mixed-radix digit; 3332 supported.
    assert M['usage'](np.arange(54), [3, 3, 3, 2])['axes'][3]['counts'] == [27, 27]


def test_cross_episode_neighbors_chance_correction_and_label_invariance():
    x = np.array([[0.], [10.], [.01], [10.01], [.02], [10.02]])
    episodes = np.repeat(np.arange(3), 2)
    tokens = np.tile([0, 1], 3)
    graph = M['neighbor_graph'](x, episodes, k=1)
    assert all(np.all(episodes[nn] != episodes[q]) for q, nn in graph)
    clean, _, _ = M['cohesion'](x, tokens, episodes, graph, 2)
    assert clean['neighbor_agreement'] == 1 and clean['neighbor_chance'] == .5
    assert clean['adjusted_neighbor_agreement'] == 1
    permuted, _, _ = M['cohesion'](x, 1 - tokens, episodes, graph, 2)
    assert permuted == clean
    collapsed, _, _ = M['cohesion'](x, np.zeros(6, int), episodes, graph, 2)
    assert collapsed['neighbor_agreement'] == 1
    assert collapsed['adjusted_neighbor_agreement'] is None  # Undefined, never perfect.
    assert np.isclose(collapsed['variance_explained'], 0)
    assert M['neighbor_graph'](x, np.zeros(6, int)) == []


def test_representatives_cover_center_median_and_extremes_without_duplicates():
    distances = np.arange(21, dtype=float)
    ids = np.arange(len(distances))
    selected = M['representative_indices'](ids, distances ** 2, set(ids))
    by_group = {group: [i for i, g, _ in selected if g == group]
                for group in ('near', 'middle', 'far')}
    assert by_group == {'near': [0, 1, 2], 'middle': [10, 9, 11], 'far': [20, 19, 18]}
    assert len({i for i, _, _ in selected}) == 9
    assert selected[-3][2] == 1.
    # Gallery gaps do not change the median or distance ranks of all code members.
    available = {0, 1, 2, 8, 9, 11, 18, 19, 20}
    selected = M['representative_indices'](ids, distances ** 2, available)
    assert [i for i, g, _ in selected if g == 'middle'] == [9, 11, 8]
    for n in range(10):
        selected = M['representative_indices'](ids[:n], distances ** 2, set(ids[:n]))
        assert len(selected) == len({i for i, _, _ in selected}) == n
        assert all(0 <= rank <= 1 for _, _, rank in selected)
