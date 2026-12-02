"""Occurrence-balanced batches for Stage-2 chunks or Predictor observations."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator

import numpy as np
from torch.utils.data import BatchSampler

from lerobot.policies.skillVLA.skill_jitter import percent_pmax, sample_p, sample_valid_p


log = logging.getLogger(__name__)

# ``SkillVLADataset.__getitem__`` interprets this seven-field index as
# (frame, pair_id, pair_fallback, selected_skill, start_offset, latent_group,
# effective_de). Keeping start and end perturbations separate is essential:
# one shared predictor-start observation must coexist with independently
# jittered samples near the occurrence's end.
OccurrenceSampleIndex = tuple[int, int, bool, int, int, int, int]


class SkillOccurrenceBatchSampler(BatchSampler):
    """Sample one or more frames from each selected skill occurrence.

    ``batch_size`` counts independent skill occurrences. Each occurrence
    receives one coherent boundary jitter. Both Predictor architectures use
    this same sampling contract; architecture mode never changes the sampler.
    The flat rows carry a local group id so the Stage-2 model can run the
    skill-start VLM and latent predictor once before broadcasting z back over
    the M chunks.
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        samples_per_skill: int,
        seed: int = 1000,
        predictor_sampling_mode: str = "mode1",
        predictor_boundary_fraction: float = 0.7,
        predictor_boundary_window: int = 10,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(
                f"Skill-occurrence batch_size must be positive, got {batch_size}."
            )
        if samples_per_skill < 1:
            raise ValueError(
                "SkillOccurrenceBatchSampler requires samples_per_skill >= 1, "
                f"got {samples_per_skill}."
            )
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.samples_per_skill = int(samples_per_skill)
        self.seed = int(seed)
        self.predictor_sampling_mode = str(predictor_sampling_mode)
        self.predictor_boundary_fraction = float(predictor_boundary_fraction)
        self.predictor_boundary_window = int(predictor_boundary_window)
        if self.predictor_sampling_mode != "mode1":
            raise ValueError("The old predictor_sampling_mode2 frame sweep was removed.")
        self.epoch = 0
        self._observation_start_options = None
        self._load_occurrences()
        if not self._occurrences:
            raise ValueError("The SkillVLA dataset contains no valid skill occurrences.")
        log.info(
            "Skill-occurrence sampler: occurrences=%d, occurrence_batch=%d, "
            "random_chunks_per_skill=%d, flattened_chunks=%d",
            len(self._occurrences), self.batch_size, self.samples_per_skill,
            self.batch_size * self.samples_per_skill,
        )

    @staticmethod
    def _flat(values, dtype) -> np.ndarray:
        return np.asarray(values, dtype=dtype).reshape(-1)

    @staticmethod
    def _matrix(values, dtype) -> np.ndarray:
        array = np.asarray(values, dtype=dtype)
        if array.ndim != 2:
            array = np.stack(
                [np.asarray(row, dtype=dtype).reshape(-1) for row in values]
            )
        return array

    def _load_occurrences(self) -> None:
        columns = [
            "episode_index",
            "frame_index",
            "skill_index",
            "skill_de",
            "skill_sequence_len",
            "skill_initial_frame",
            "skill_length_sequence",
        ]
        missing = [
            name for name in columns if name not in self.dataset.hf_dataset.column_names
        ]
        if missing:
            raise ValueError(
                f"Skill-occurrence sampling needs parquet columns {missing}."
            )
        metadata = self.dataset.hf_dataset.with_format(
            "numpy", columns=columns, output_all_columns=False
        )[:]
        episode = self._flat(metadata["episode_index"], np.int64)
        frame = self._flat(metadata["frame_index"], np.int64)
        self._frame_skill_index = self._flat(metadata["skill_index"], np.int64)
        self._frame_skill_de = self._flat(metadata["skill_de"], np.int64)
        sequence_len = self._flat(metadata["skill_sequence_len"], np.int64)
        starts = self._matrix(metadata["skill_initial_frame"], np.int64)
        lengths = self._matrix(metadata["skill_length_sequence"], np.int64)
        if not (
            len(episode)
            == len(frame)
            == len(self._frame_skill_index)
            == len(self._frame_skill_de)
            == len(sequence_len)
            == starts.shape[0]
            == lengths.shape[0]
            == len(self.dataset)
        ):
            raise ValueError("Skill-occurrence sampler metadata length mismatch.")

        self._frame_index: dict[tuple[int, int], int] = {}
        first_row: dict[int, int] = {}
        self._episode_length: dict[int, int] = {}
        # Build all episode lookup tables in one linear pass. The former
        # ``flatnonzero``/boolean-mask loop scanned every frame once per
        # episode (O(num_frames * num_episodes)), which took minutes on
        # LIBERO-90 before the first training batch was even constructed.
        for index, (ep_value, frame_value) in enumerate(
            zip(episode, frame, strict=True)
        ):
            ep = int(ep_value)
            fr = int(frame_value)
            self._frame_index[(ep, fr)] = index
            first_row.setdefault(ep, index)
            self._episode_length[ep] = max(
                self._episode_length.get(ep, 0), fr + 1
            )
        self._occurrences: list[tuple[int, int, int, int]] = []
        for ep, row in first_row.items():
            # skill_sequence_len includes EOS, hence N real skills = len - 1.
            for skill_index in range(max(int(sequence_len[row]) - 1, 0)):
                start = int(starts[row, skill_index])
                length = int(lengths[row, skill_index])
                if start >= 0 and length > 0:
                    self._occurrences.append(
                        (ep, skill_index, start, start + length)
                    )

    def _boundary_offset(
        self,
        rng: np.random.Generator,
        negative_limit: int,
        positive_limit: int,
        *,
        episode: int | None = None,
        skill_index: int | None = None,
        negative_direction: str = "early_start",
        positive_direction: str = "late_start",
    ) -> int:
        choices = []
        if negative_limit > 0:
            choices.append((-1, negative_limit))
        if positive_limit > 0:
            choices.append((1, positive_limit))
        if not choices:
            return 0
        sign, limit = choices[int(rng.integers(0, len(choices)))]
        direction = negative_direction if sign < 0 else positive_direction
        valid = None
        if getattr(self.dataset, "jitter_preserve_gripper", False):
            valid = lambda p: self.dataset.jitter_offset_valid(
                int(episode), int(skill_index), direction, p
            )
        return sign * sample_valid_p(
            limit, rng=rng, distribution=self.dataset.jitter_distribution, valid=valid
        )

    def set_observation_mask(self, mask) -> None:
        """Condition Predictor jitter on eligible final observation rows.

        Keep occurrence balancing and original skill labels/trajectories. A
        canonical boundary may be idle while a jittered boundary is eligible,
        so filtering the canonical start alone would be incorrect. Unsupported
        occurrences are excluded before iteration, never retried indefinitely.
        """
        if self.samples_per_skill != 1:
            raise ValueError(
                "Observation masking currently supports Predictor occurrence sampling only"
            )
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != (len(self.dataset),):
            raise ValueError("Observation mask must contain one boolean per dataset row")
        occurrences, options = [], []
        for occurrence in self._occurrences:
            episode, skill, start, end = occurrence
            limits = self.dataset.jitter_directional_pmaxes
            if getattr(self.dataset, "jitter_pmax_percent", 0.0) > 0:
                local = percent_pmax(end - start, self.dataset.jitter_pmax_percent)
                limits = {name: local for name in limits}
            directions = [
                (sign, direction, limits[direction])
                for sign, direction in ((-1, "early_start"), (1, "late_start"))
                if limits[direction] > 0
            ]
            weights = {}
            if not directions:
                weights[0] = 1.0
            for sign, direction, limit in directions:
                if self.dataset.jitter_distribution == "uniform":
                    probabilities = np.full(limit + 1, 1.0 / (limit + 1))
                else:
                    # Exact PMF of min(limit, round(abs(N(0, limit/2)))).
                    cdf = np.asarray([
                        math.erf((p + 0.5) / (limit / 2 * math.sqrt(2)))
                        for p in range(limit)
                    ])
                    probabilities = np.diff(np.r_[0.0, cdf, 1.0])
                if getattr(self.dataset, "jitter_preserve_gripper", False):
                    valid = np.asarray([
                        self.dataset.jitter_offset_valid(episode, skill, direction, p)
                        for p in range(limit + 1)
                    ], dtype=bool)
                    probabilities *= valid
                    accepted = float(probabilities.sum())
                    # Match sample_valid_p's 32 attempts followed by offset 0.
                    fallback = (1.0 - accepted) ** 32
                    if accepted > 0:
                        probabilities *= (1.0 - fallback) / accepted
                    probabilities[0] += fallback
                for magnitude, probability in enumerate(probabilities):
                    offset = sign * magnitude
                    weights[offset] = (
                        weights.get(offset, 0.0) + float(probability) / len(directions)
                    )
            offsets, probabilities = [], []
            for offset, probability in weights.items():
                frame = int(np.clip(start + offset, 0, self._episode_length[episode] - 1))
                row = self._frame_index.get((episode, frame))
                if row is not None and mask[row] and probability > 0:
                    offsets.append(offset)
                    probabilities.append(probability)
            if offsets:
                occurrences.append(occurrence)
                probabilities = np.asarray(probabilities, dtype=np.float64)
                options.append((
                    np.asarray(offsets, dtype=np.int64), probabilities / probabilities.sum()
                ))
        if not occurrences:
            raise ValueError(
                "No eligible Predictor observations remain inside the configured jitter windows"
            )
        self._occurrences = occurrences
        self._observation_start_options = options

    def _sample_occurrence(
        self,
        occurrence_id: int,
        group_id: int,
        rng: np.random.Generator,
    ) -> list[OccurrenceSampleIndex]:
        episode, skill_index, original_start, original_end = self._occurrences[
            occurrence_id
        ]
        limits = self.dataset.jitter_directional_pmaxes
        if getattr(self.dataset, "jitter_pmax_percent", 0.0) > 0.0:
            local = percent_pmax(
                original_end - original_start,
                self.dataset.jitter_pmax_percent,
            )
            limits = {name: local for name in limits}
        if self._observation_start_options is not None:
            offsets, probabilities = self._observation_start_options[occurrence_id]
            start_offset = int(rng.choice(offsets, p=probabilities))
            end_offset = self._boundary_offset(
                rng, limits["early_end"], limits["late_end"],
                episode=episode, skill_index=skill_index,
                negative_direction="early_end", positive_direction="late_end",
            )
        elif getattr(self.dataset, "jitter_preserve_gripper", False):
            start_offset = self._boundary_offset(
                rng, limits["early_start"], limits["late_start"],
                episode=episode, skill_index=skill_index,
            )
            end_offset = self._boundary_offset(
                rng, limits["early_end"], limits["late_end"],
                episode=episode, skill_index=skill_index,
                negative_direction="early_end", positive_direction="late_end",
            )
        else:
            # Retain the historical three-argument hook used by tests and
            # downstream samplers when gripper filtering is disabled.
            start_offset = self._boundary_offset(
                rng, limits["early_start"], limits["late_start"]
            )
            end_offset = self._boundary_offset(
                rng, limits["early_end"], limits["late_end"]
            )
        episode_length = self._episode_length[episode]
        virtual_start = int(np.clip(original_start + start_offset, 0, episode_length - 1))
        virtual_end = int(np.clip(original_end + end_offset, virtual_start + 1, episode_length))
        if self.samples_per_skill == 1:
            # Predictor-only auxiliary training consumes exactly the jittered
            # transition observation.  Its VLM inputs are queried from this
            # same frame below, so no unrelated in-skill frame is sampled.
            frames = np.asarray([virtual_start], dtype=np.int64)
        else:
            frames = rng.choice(
                np.arange(virtual_start, virtual_end, dtype=np.int64),
                size=self.samples_per_skill,
                replace=(virtual_end - virtual_start) < self.samples_per_skill,
            )
        result: list[OccurrenceSampleIndex] = []
        for frame in frames:
            key = (episode, int(frame))
            if key not in self._frame_index:
                raise RuntimeError(
                    "Skill occurrence references a frame missing from the selected "
                    f"dataset: episode={episode}, frame={int(frame)}."
                )
            result.append(
                (
                    self._frame_index[key],
                    -1,
                    False,
                    skill_index,
                    start_offset,
                    group_id,
                    virtual_end - 1 - int(frame),
                )
            )
        return result

    def __iter__(self) -> Iterator[list[OccurrenceSampleIndex]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order = rng.permutation(len(self._occurrences))
        for start in range(0, len(order), self.batch_size):
            selected = order[start : start + self.batch_size]
            batch: list[OccurrenceSampleIndex] = []
            for group_id, occurrence_id in enumerate(selected.tolist()):
                batch.extend(
                    self._sample_occurrence(occurrence_id, group_id, rng)
                )
            yield batch

    def __len__(self) -> int:
        return math.ceil(len(self._occurrences) / self.batch_size)

    @property
    def num_occurrences(self) -> int:
        return len(self._occurrences)

    @property
    def num_samples(self) -> int:
        return len(self._occurrences)
