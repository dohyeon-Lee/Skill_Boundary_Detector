import numpy as np
import pytest

from lerobot.policies.skillVLA.skill_occurrence_batch_sampler import (
    SkillOccurrenceBatchSampler,
)


class _FakeHFDataset:
    column_names = [
        "episode_index",
        "frame_index",
        "skill_index",
        "skill_de",
        "skill_sequence_len",
        "skill_initial_frame",
        "skill_length_sequence",
    ]

    def __init__(self) -> None:
        starts = np.asarray([[0, 3, -1]] * 6, dtype=np.int64)
        lengths = np.asarray([[3, 3, 0]] * 6, dtype=np.int64)
        self.values = {
            "episode_index": np.zeros(6, dtype=np.int64),
            "frame_index": np.arange(6, dtype=np.int64),
            "skill_index": np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64),
            "skill_de": np.asarray([2, 1, 0, 2, 1, 0], dtype=np.int64),
            "skill_sequence_len": np.full(6, 3, dtype=np.int64),
            "skill_initial_frame": starts,
            "skill_length_sequence": lengths,
        }

    def with_format(self, *args, **kwargs):
        del args, kwargs
        return self

    def __getitem__(self, index):
        assert isinstance(index, slice)
        return self.values


class _FakeDataset:
    def __init__(self) -> None:
        self.hf_dataset = _FakeHFDataset()
        self.jitter_directional_pmaxes = {
            "early_start": 0,
            "late_start": 0,
            "early_end": 0,
            "late_end": 0,
        }
        self.jitter_distribution = "half_normal"

    def __len__(self) -> int:
        return 6


def test_occurrence_sampler_emits_random_chunks_in_dense_groups() -> None:
    sampler = SkillOccurrenceBatchSampler(
        _FakeDataset(), batch_size=2, samples_per_skill=2, seed=7
    )

    batch = next(iter(sampler))

    assert len(batch) == 4
    assert [sample[-2] for sample in batch] == [0, 0, 1, 1]
    for sample in batch:
        frame_index, pair_id, fallback, selected_skill, offset, _, effective_de = sample
        assert 0 <= frame_index < 6
        assert pair_id == -1
        assert fallback is False
        assert selected_skill in {0, 1}
        assert offset == 0
        assert effective_de >= 0


def test_occurrence_sampler_with_one_sample_uses_jittered_transition() -> None:
    dataset = _FakeDataset()
    sampler = SkillOccurrenceBatchSampler(
        dataset, batch_size=2, samples_per_skill=1, seed=7
    )
    sampler._boundary_offset = lambda *args: 0

    batch = next(iter(sampler))

    assert len(batch) == 2
    assert sampler.num_occurrences == 2
    for sample in batch:
        frame_index, _, _, selected_skill, offset, _, effective_de = sample
        expected_start = 0 if selected_skill == 0 else 3
        assert frame_index == expected_start
        assert offset == 0
        assert effective_de == 2


def test_occurrence_sampler_shares_one_jittered_boundary_across_group() -> None:
    dataset = _FakeDataset()
    dataset.jitter_directional_pmaxes = {
        "early_start": 2,
        "late_start": 2,
        "early_end": 2,
        "late_end": 2,
    }
    sampler = SkillOccurrenceBatchSampler(
        dataset, batch_size=1, samples_per_skill=5, seed=19
    )

    group = sampler._sample_occurrence(1, 7, np.random.default_rng(11))

    assert len(group) == 5
    assert {sample[3] for sample in group} == {1}
    assert len({sample[4] for sample in group}) == 1
    assert {sample[5] for sample in group} == {7}
    # Every row has its own remaining length, but all rows must reconstruct
    # the same sampled early/late end boundary.
    virtual_ends = {sample[0] + sample[6] + 1 for sample in group}
    assert len(virtual_ends) == 1


def test_occurrence_sampler_carries_late_end_past_raw_skill_boundary() -> None:
    dataset = _FakeDataset()
    sampler = SkillOccurrenceBatchSampler(
        dataset, batch_size=1, samples_per_skill=5, seed=23
    )
    offsets = iter((-1, 2))
    sampler._boundary_offset = lambda *args: next(offsets)

    group = sampler._sample_occurrence(0, 0, np.random.default_rng(5))

    # The virtual occurrence is frames [0, 5), so frames 3/4 belong to raw
    # skill 1 but must still use selected skill 0 and the shared virtual end.
    assert {sample[0] for sample in group} == {0, 1, 2, 3, 4}
    assert {sample[3] for sample in group} == {0}
    assert {sample[4] for sample in group} == {-1}
    assert {sample[0] + sample[6] + 1 for sample in group} == {5}


def test_removed_frame_sweep_is_rejected() -> None:
    with pytest.raises(ValueError, match="removed"):
        SkillOccurrenceBatchSampler(_FakeDataset(), 2, 1, predictor_sampling_mode="mode2")


def test_predictor_samples_occurrences_not_every_frame() -> None:
    sampler = SkillOccurrenceBatchSampler(
        _FakeDataset(),
        batch_size=2,
        samples_per_skill=1,
        predictor_sampling_mode="mode1",
        predictor_boundary_fraction=1.0,
        predictor_boundary_window=100,
    )
    samples = [sample for batch in sampler for sample in batch]
    assert {sample[0] for sample in samples} == {0, 3}
    assert sampler.num_samples == 2
    assert all(len(sample) == 7 for sample in samples)


@pytest.mark.parametrize("distribution", ["uniform", "half_normal"])
def test_idle_mask_is_applied_after_start_jitter(distribution) -> None:
    dataset = _FakeDataset()
    dataset.jitter_distribution = distribution
    dataset.jitter_directional_pmaxes.update(early_start=2, late_start=2)
    sampler = SkillOccurrenceBatchSampler(dataset, 2, 1, seed=17)
    # Neither canonical boundary is eligible. Both occurrences still have
    # eligible jittered observations, including one crossing the raw boundary.
    sampler.set_observation_mask(np.asarray([False, True, False, False, True, False]))
    assert sampler.num_occurrences == 2
    for _ in range(20):
        batch = next(iter(sampler))
        assert len(batch) == 2
        assert {sample[3] for sample in batch} == {0, 1}
        for row, _, _, skill, offset, _, de in batch:
            assert row in {1, 4}
            assert row == (0 if skill == 0 else 3) + offset
            assert de >= 0
    # No labels, metadata or original trajectories are removed.
    assert len(dataset) == 6
    assert dataset.hf_dataset.values["skill_index"].tolist() == [0, 0, 0, 1, 1, 1]


def test_idle_mask_excludes_unreachable_occurrences_and_fails_if_empty() -> None:
    sampler = SkillOccurrenceBatchSampler(_FakeDataset(), 2, 1)
    sampler.set_observation_mask(np.asarray([False, False, False, True, False, False]))
    assert sampler.num_occurrences == 1
    assert next(iter(sampler)) == [(3, -1, False, 1, 0, 0, 2)]
    with pytest.raises(ValueError, match="No eligible Predictor observations"):
        sampler.set_observation_mask(np.zeros(6, dtype=bool))


def test_masked_jitter_retains_probability_law_including_episode_clipping() -> None:
    dataset = _FakeDataset()
    dataset.jitter_directional_pmaxes.update(early_start=2, late_start=2)
    dataset.jitter_distribution = "uniform"
    sampler = SkillOccurrenceBatchSampler(dataset, 2, 1)
    sampler.set_observation_mask(np.asarray([True, True, False, False, True, True]))
    offsets, weights = sampler._observation_start_options[0]
    # offset 0 has mass from both signs; negative offsets clamp to frame 0.
    assert dict(zip(offsets, weights, strict=True)) == pytest.approx({0: .4, -1: .2, -2: .2, 1: .2})


def test_masked_jitter_respects_gripper_constraints() -> None:
    dataset = _FakeDataset()
    dataset.jitter_directional_pmaxes.update(early_start=2, late_start=2)
    dataset.jitter_preserve_gripper = True
    dataset.jitter_offset_valid = lambda episode, skill, direction, p: p != 1
    sampler = SkillOccurrenceBatchSampler(dataset, 2, 1)
    sampler.set_observation_mask(np.ones(6, dtype=bool))
    for offsets, weights in sampler._observation_start_options:
        assert not ({-1, 1} & set(offsets))
        assert weights.sum() == pytest.approx(1)


def test_observation_mask_rejects_unsupported_group_and_invalid_mask() -> None:
    with pytest.raises(ValueError, match="Predictor"):
        SkillOccurrenceBatchSampler(_FakeDataset(), 2, 2).set_observation_mask(np.ones(6, dtype=bool))
    with pytest.raises(ValueError, match="boolean"):
        SkillOccurrenceBatchSampler(_FakeDataset(), 2, 1).set_observation_mask(np.ones(6))
