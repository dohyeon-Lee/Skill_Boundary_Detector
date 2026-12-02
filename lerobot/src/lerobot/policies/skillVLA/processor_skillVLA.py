#!/usr/bin/env python

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.configs.skill_predictor_modes import PREDICTOR_START_XYZ
from lerobot.processor import (
    ProcessorStep,
    ProcessorStepRegistry,
    TokenizerProcessorStep,
)
from lerobot.types import EnvTransition, TransitionKey
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)


# Skill-policy keys carried in complementary_data (model + closed-loop select_action consume these):
#   skill_start_*  : the VLM's skill-START view + state + FSQ code (from SkillVLADataset; training)
#   skill_decoder_*: RAW current obs for the FSQ terminator at inference (copied pre-normalization)
SKILL_START_IMAGE = "skill_start_image"
SKILL_START_WRIST_IMAGE = "skill_start_wrist_image"
SKILL_START_STATE = "skill_start_state"
SKILL_START_PROPRIO = "skill_start_proprio"
SKILL_START_STATE_NORMALIZED = "skill_start_state_normalized"
SKILL_CODE = "skill_code"
SKILL_PROGRESS = "skill_progress"
SKILL_EFFECTIVE_DE = "skill_effective_de"
TERMINATOR_START_STATE = "terminator_start_state"
TERMINATOR_START_STATE_NORMALIZED = "terminator_start_state_normalized"
TERMINATOR_PREDICTOR_TASK = "terminator_predictor_task"
TERMINATOR_PREDICTOR_LANGUAGE_TOKENS = "terminator_predictor_language_tokens"
TERMINATOR_PREDICTOR_LANGUAGE_ATTENTION_MASK = (
    "terminator_predictor_language_attention_mask"
)
SKILL_FOCUS_UV = "skill_focus_uv"
SKILL_FOCUS_UV_PIXELS = "skill_focus_uv_pixels"
SKILL_FOCUS_VALID = "skill_focus_valid"
SKILL_FOCUS_CLIPPED = "skill_focus_clipped"
SAME_SKILL_PAIR_ID = "same_skill_pair_id"
SAME_SKILL_PAIR_FALLBACK = "same_skill_pair_fallback"

@dataclass
@ProcessorStepRegistry.register(name="skill_vla_preserve_raw_state_processor_step")
class SkillVLAPreserveRawStateProcessorStep(ProcessorStep):
    """Snapshot the RAW current obs (pre-normalization) for the FSQ terminator: raw state + raw
    3rd-person + wrist (DINO tokens if present, else RGB; the terminator auto-detects). Used at BOTH
    (a) closed-loop select_action, and (b) TRAINING — terminator co-training reads the raw current-frame
    state via skill_decoder_state (the FSQ normalizes it internally with its own min/max; feeding the
    quantile-normalized observation.state would double-normalize and desync train from eval). Runs
    before NormalizerProcessorStep so the snapshot is genuinely pre-normalization."""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        comp_data = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {})
        observation = transition.get(TransitionKey.OBSERVATION, {}) or {}

        def _copy(v):
            return v.clone() if isinstance(v, torch.Tensor) else deepcopy(v)

        # Raw state (full observation.state) — always overwrite so a stale baked column can't shadow it.
        state = observation.get(OBS_STATE)
        if state is not None:
            comp_data["skill_decoder_state"] = _copy(state)
        # Raw images: prefer precomputed DINO tokens (token-FSQ), else RGB (image-FSQ); 3rd + wrist.
        third = observation.get("observation.dino.image") or observation.get("observation.images.image")
        if third is not None:
            comp_data["skill_decoder_image"] = _copy(third)
        wrist = observation.get("observation.dino.wrist") or observation.get("observation.images.wrist_image")
        if wrist is not None:
            comp_data["skill_decoder_wrist"] = _copy(wrist)

        transition[TransitionKey.COMPLEMENTARY_DATA] = comp_data
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features

@dataclass
@ProcessorStepRegistry.register(name="skill_predictor_preserve_start_xyz_processor_step")
class SkillPredictorPreserveStartXYZProcessorStep(ProcessorStep):
    """Keep the measured start origin for targets/output reconstruction, not conditioning.

    Must run after episode grounding and before quantile normalization. Training
    uses the dataset's actual causal jittered start, runtime uses this boundary's state.
    """

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        comp = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {})
        state = comp.get(SKILL_START_STATE)
        if state is None:
            state = (transition.get(TransitionKey.OBSERVATION, {}) or {}).get(OBS_STATE)
        if state is None:
            raise ValueError("Relative Predictor XYZ needs the measured skill-start state outside the model.")
        comp[PREDICTOR_START_XYZ] = state[..., :3].clone() if isinstance(state, torch.Tensor) else np.array(state)[..., :3].copy()
        transition[TransitionKey.COMPLEMENTARY_DATA] = comp
        return transition

    def transform_features(self, features):
        return features


@dataclass
@ProcessorStepRegistry.register(name="skill_vla_prepare_state_tokenizer_processor_step")
class SkillVLAPrepareStateTokenizerProcessorStep(ProcessorStep):
    """PI05-style prompt (task text + discretized state) describing the VLM's SKILL-START obs.

    Training: discretize the raw ``skill_start_state`` (normalized here with observation.state's
    QUANTILES stats so it matches the normalizer). Inference: ``skill_start_state`` is absent, so
    discretize the current (already-normalized) observation.state — at a skill boundary the current
    frame *is* the skill start, and select_action snapshots these tokens for the rest of the skill.
    """

    max_state_dim: int = 32
    task_key: str = "task"
    include_state: bool = True
    change_language: str = ""
    state_q01: object = None  # observation.state q01/q99 (np arrays) for normalizing skill_start_state
    state_q99: object = None
    # The scale the INCOMING observation.state is already on, when it differs from the one this
    # predictor was trained with. A NewTask FT policy inherits its normalizer from the Stage-1
    # checkpoint while an externally trained predictor uses the new dataset's own quantiles, so
    # the inference branch below would otherwise hand the VLM a prompt on the wrong scale --
    # invisible in the xyz regression, ruinous for the discrete skill classification.
    incoming_q01: object = None
    incoming_q99: object = None

    def get_config(self) -> dict[str, Any]:
        # Persist q01/q99 (as lists) so a saved checkpoint is self-contained: on resume the step is
        # reconstructed WITH its quantiles instead of None (mirrors how the normalizer step persists
        # its stats). Without this the saved config is empty and resume crashes in _normalize_start_state.
        cfg: dict[str, Any] = {"max_state_dim": self.max_state_dim, "task_key": self.task_key}
        if not self.include_state:
            cfg["include_state"] = False
        if self.change_language:
            cfg["change_language"] = self.change_language
        for name, val in (
            ("state_q01", self.state_q01),
            ("state_q99", self.state_q99),
            ("incoming_q01", self.incoming_q01),
            ("incoming_q99", self.incoming_q99),
        ):
            if val is not None:
                cfg[name] = np.asarray(val, dtype=np.float32).reshape(-1).tolist()
        return cfg

    def _normalize_start_state(self, state_np: np.ndarray) -> np.ndarray:
        if self.state_q01 is None or self.state_q99 is None:
            raise ValueError(
                "skill_start_state needs observation.state q01/q99 stats to be discretized "
                "(QUANTILES). Pass dataset_stats with quantile stats to make_skill_vla_pre_post_processors."
            )
        q01 = np.asarray(self.state_q01, dtype=np.float32).reshape(-1)[: state_np.shape[-1]]
        q99 = np.asarray(self.state_q99, dtype=np.float32).reshape(-1)[: state_np.shape[-1]]
        denom = np.where((q99 - q01) == 0, 1.0, q99 - q01)
        return 2.0 * (state_np - q01) / denom - 1.0

    def _rescale_to_predictor(self, state_np: np.ndarray) -> np.ndarray:
        """Put an already-normalized state back on the scale this predictor was trained with.

        A no-op unless both scales are known and actually differ, so every run whose policy and
        predictor come from one dataset behaves exactly as before.
        """
        if self.incoming_q01 is None or self.incoming_q99 is None:
            return state_np
        if self.state_q01 is None or self.state_q99 is None:
            return state_np
        width = state_np.shape[-1]

        def bounds(low, high):
            low = np.asarray(low, dtype=np.float32).reshape(-1)[:width]
            high = np.asarray(high, dtype=np.float32).reshape(-1)[:width]
            return low, high

        incoming_low, incoming_high = bounds(self.incoming_q01, self.incoming_q99)
        target_low, target_high = bounds(self.state_q01, self.state_q99)
        if incoming_low.shape != target_low.shape or np.allclose(
            np.concatenate([incoming_low, incoming_high]),
            np.concatenate([target_low, target_high]),
        ):
            return state_np
        raw = (state_np + 1.0) * (incoming_high - incoming_low) / 2.0 + incoming_low
        denom = np.where((target_high - target_low) == 0, 1.0, target_high - target_low)
        return 2.0 * (raw - target_low) / denom - 1.0

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        comp = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {})

        start_state = comp.get(SKILL_START_PROPRIO, comp.get(SKILL_START_STATE))
        if not self.include_state:
            state_np = None
        elif start_state is not None:  # training: raw skill-start state → normalize to [-1, 1]
            sn = start_state.cpu().numpy() if isinstance(start_state, torch.Tensor) else np.asarray(start_state)
            state_np = self._normalize_start_state(sn)
        else:  # inference: current state, already normalized by the NormalizerProcessorStep
            state = transition.get(TransitionKey.OBSERVATION, {}).get(OBS_STATE)
            if state is None:
                raise ValueError("State is required for SkillVLA")
            state_np = state.cpu().numpy()
            state_np = self._rescale_to_predictor(state_np)
        if state_np is not None and state_np.ndim == 1:
            state_np = state_np[None, :]

        tasks = comp.get(self.task_key)
        if tasks is None:
            raise ValueError("No task found in complementary data")

        def prompts_for(states: np.ndarray, prompt_tasks=None) -> list[str]:
            discretized = None if not self.include_state else np.digitize(
                states, bins=np.linspace(-1, 1, 256 + 1)[:-1]
            ) - 1
            prompts = []
            for i, task in enumerate(tasks if prompt_tasks is None else prompt_tasks):
                cleaned_text = (self.change_language.strip() or task).strip().replace("_", " ").replace("\n", " ")
                if self.include_state:
                    state_str = " ".join(map(str, discretized[i]))
                    prompts.append(f"Task: {cleaned_text}, State: {state_str};\nAction: ")
                else:
                    prompts.append(f"Task: {cleaned_text};\nAction: ")
            return prompts

        full_prompts = prompts_for(state_np)
        terminator_start = comp.get(TERMINATOR_START_STATE)
        if terminator_start is not None:
            terminator_np = (
                terminator_start.cpu().numpy()
                if isinstance(terminator_start, torch.Tensor)
                else np.asarray(terminator_start)
            )
            terminator_np = self._normalize_start_state(terminator_np)
            if terminator_np.ndim == 1:
                terminator_np = terminator_np[None, :]
            comp[TERMINATOR_PREDICTOR_TASK] = prompts_for(terminator_np)

        from lerobot.policies.skillVLA.newterm_supervision import (
            POST_END_START_STATE, POST_END_PREDICTOR_START_IMAGE, POST_END_PREDICTOR_TASK,
        )
        if POST_END_PREDICTOR_START_IMAGE in comp:
            past = torch.as_tensor(comp[POST_END_START_STATE]).cpu().numpy()
            batch_size, slots, width = past.shape
            if batch_size != len(tasks):
                raise ValueError("Post-end Predictor state/task batches disagree.")
            past = self._normalize_start_state(past.reshape(-1, width))
            comp[POST_END_PREDICTOR_TASK] = prompts_for(
                past, [task for task in tasks for _ in range(slots)],
            )

        comp[self.task_key] = full_prompts
        transition[TransitionKey.COMPLEMENTARY_DATA] = comp
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@dataclass
@ProcessorStepRegistry.register(
    name="skill_vla_terminator_predictor_tokenizer_processor_step"
)
class SkillVLATerminatorPredictorTokenizerProcessorStep(TokenizerProcessorStep):
    """Tokenize the Terminator-only Predictor prompt without replacing Joint tokens."""

    task_key: str = TERMINATOR_PREDICTOR_TASK
    output_tokens_key: str = TERMINATOR_PREDICTOR_LANGUAGE_TOKENS
    output_mask_key: str = TERMINATOR_PREDICTOR_LANGUAGE_ATTENTION_MASK

    def get_config(self):
        return {**super().get_config(), "output_tokens_key": self.output_tokens_key,
                "output_mask_key": self.output_mask_key}

    def observation(self, observation):
        # Saved Joint processors also run at inference, where neither auxiliary
        # training-only prompt is present. Never replace/require the main prompt.
        if self.task_key not in (self.transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {}):
            return observation
        main_tokens = observation.get(OBS_LANGUAGE_TOKENS)
        main_mask = observation.get(OBS_LANGUAGE_ATTENTION_MASK)
        tokenized = super().observation(observation)
        alt_tokens = tokenized.pop(OBS_LANGUAGE_TOKENS)
        alt_mask = tokenized.pop(OBS_LANGUAGE_ATTENTION_MASK)
        if main_tokens is not None:
            tokenized[OBS_LANGUAGE_TOKENS] = main_tokens
        if main_mask is not None:
            tokenized[OBS_LANGUAGE_ATTENTION_MASK] = main_mask
        tokenized[self.output_tokens_key] = alt_tokens
        tokenized[self.output_mask_key] = alt_mask
        return tokenized
