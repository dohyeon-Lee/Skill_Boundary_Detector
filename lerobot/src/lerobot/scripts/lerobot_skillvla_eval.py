#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Evaluate a SkillVLA policy on an environment by running rollouts and computing metrics.

Usage examples:

You want to evaluate a model from the hub (eg: https://huggingface.co/lerobot/diffusion_pusht)
for 10 episodes.

```
lerobot-eval \
    --policy.path=lerobot/diffusion_pusht \
    --env.type=pusht \
    --eval.batch_size=10 \
    --eval.n_episodes=10 \
    --policy.use_amp=false \
    --policy.device=cuda
```

OR, you want to evaluate a model checkpoint from the LeRobot training script for 10 episodes.
```
lerobot-eval \
    --policy.path=outputs/train/diffusion_pusht/checkpoints/005000/pretrained_model \
    --env.type=pusht \
    --eval.batch_size=10 \
    --eval.n_episodes=10 \
    --policy.use_amp=false \
    --policy.device=cuda
```

```
PYTHONPATH=/data2/dohyeon/SBD/lerobot/src \
  /data2/dohyeon/SBD/.venv/bin/lerobot-eval \
  --policy.path=/data2/dohyeon/SBD/outputs/dp_libero90_yonsei_pretrain/checkpoints/060000/pretrained_model \
  --env.type=libero \
  --env.task=libero_90 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --policy.device=cuda \
  --env.task_ids="[0,1,2]" \
  --wandb_project=lerobot_libero \
  --rename_map='{"observation.images.image2": "observation.images.wrist_image"}'

```

```
PYTHONPATH=/scratch/mdorazi/Skill_Boundary_Detector/lerobot/src \
  /scratch/mdorazi/Skill_Boundary_Detector/.venv/bin/lerobot-eval \
  --policy.path=/scratch/mdorazi/Skill_Boundary_Detector/outputs/pi05_libero_spatial_object/checkpoints/013000/pretrained_model \
  --env.type=libero \
  --env.task=libero_object \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --policy.device=cuda \
  --env.task_ids="[0,1,2]" \
  --wandb_project=libero_pi05_SO \
  --rename_map='{"observation.images.image2": "observation.images.wrist_image"}'

```


Note that in both examples, the repo/folder should contain at least `config.json` and `model.safetensors` files.

You can learn about the CLI options for this script in the `EvalPipelineConfig` in lerobot/configs/eval.py
"""

import colorsys
import concurrent.futures as cf
import html
import json
import logging
import os
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from pathlib import Path
from pprint import pformat
from typing import Any, TypedDict

import einops
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from termcolor import colored
from torch import Tensor, nn
from tqdm import trange

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import (
    add_envs_task,
    check_env_attributes_and_types,
    close_envs,
    preprocess_observation,
)
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor import PolicyProcessorPipeline
from lerobot.types import PolicyAction
from lerobot.utils.constants import ACTION, DONE, OBS_STR, REWARD
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.io_utils import write_video
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import (
    init_logging,
    inside_slurm,
)


_EVAL_GAUGE_CACHE: dict[tuple[int, int, str, int, int, str], np.ndarray] = {}
_EVAL_GAUGE_CACHE_MAX_SIZE = 512

# A fixed permutation of 27 evenly spaced hues. This preserves one global,
# deterministic color per FSQ skill while keeping the IDs that commonly occur
# next to one another visually distinct.
_PRESENTATION_SKILL_HUE_PERMUTATION = (
    3,
    14,
    10,
    17,
    5,
    0,
    7,
    21,
    19,
    18,
    23,
    25,
    4,
    2,
    22,
    6,
    11,
    20,
    9,
    26,
    15,
    16,
    8,
    1,
    13,
    24,
    12,
)


def _presentation_skill_color(skill_id: int) -> tuple[int, int, int]:
    """Return the stable categorical tint used by presentation videos."""
    if skill_id < 0:
        return (96, 96, 96)
    hue_index = _PRESENTATION_SKILL_HUE_PERMUTATION[
        int(skill_id) % len(_PRESENTATION_SKILL_HUE_PERMUTATION)
    ]
    hue = hue_index / len(_PRESENTATION_SKILL_HUE_PERMUTATION)
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.62, 0.88)
    return tuple(round(channel * 255) for channel in (red, green, blue))


def _vector_successes(info: dict[str, Any], num_envs: int) -> np.ndarray:
    """Read per-environment success without requiring episode termination.

    Gymnasium exposes ordinary step info directly, whereas auto-reset metadata
    is nested under ``final_info``. Skill-aware evaluation disables
    terminate-on-success, so the direct signal is the primary source.
    """

    def _as_vector(value: Any) -> np.ndarray:
        array = np.asarray(value, dtype=bool).reshape(-1)
        if array.size == 1 and num_envs != 1:
            array = np.repeat(array, num_envs)
        if array.size != num_envs:
            raise RuntimeError(
                f"Expected {num_envs} success values, got shape {np.asarray(value).shape}."
            )
        return array

    if "is_success" in info:
        values = _as_vector(info["is_success"])
        mask = info.get("_is_success")
        return values if mask is None else values & _as_vector(mask)

    final_info = info.get("final_info")
    if isinstance(final_info, dict) and "is_success" in final_info:
        values = _as_vector(final_info["is_success"])
        mask = info.get("_final_info")
        return values if mask is None else values & _as_vector(mask)
    return np.zeros(num_envs, dtype=bool)


def _goal_predicate_snapshots(
    env: gym.vector.VectorEnv,
) -> list[dict[str, Any]]:
    """Read one diagnostic snapshot per sub-environment.

    Gymnasium's vector ``call`` works for both synchronous and asynchronous
    vector environments.  Keeping this behind an explicit eval option avoids
    adding simulator queries to ordinary evaluation.
    """
    snapshots = list(env.call("get_goal_predicate_diagnostics"))
    if len(snapshots) != env.num_envs:
        raise RuntimeError(
            "Goal-predicate diagnostics returned "
            f"{len(snapshots)} snapshots for {env.num_envs} environments."
        )
    return snapshots


def _longest_true_run(values: list[bool]) -> tuple[int, int | None]:
    longest = 0
    current = 0
    current_start = 0
    longest_start = None
    for index, value in enumerate(values):
        if value:
            if current == 0:
                current_start = index
            current += 1
            if current > longest:
                longest = current
                longest_start = current_start
        else:
            current = 0
    return longest, longest_start


def _single_object_manipulation(
    initial, steps, target_objects, concurrent_counts, target_count,
    *, stable_steps, lift_threshold_m,
):
    """Separate two-finger grasp-and-lift from a task's actual BDDL placement.

    A lift alone can be a push or collision. Require simultaneous fingerpad
    grasp AND >=3cm lift for five consecutive control steps. Unknown contact
    support is not counted as failure. Call once per object with that object's
    own goal predicates; the legacy single-object summary uses the same helper.
    """
    if len(target_objects) != 1 or not steps:
        return {"supported": False}
    name = target_objects[0]
    initial_position = initial.get("object_positions", {}).get(name)
    contacts = [snapshot.get("object_grasps", {}).get(name) for snapshot in steps]
    positions = [snapshot.get("object_positions", {}).get(name) for snapshot in steps]
    if initial_position is None or any(value is None for value in contacts + positions):
        return {"supported": False, "object": name, "reason": "missing_contact_or_position"}
    lifts = [float(position[2] - initial_position[2]) for position in positions]
    if not all(np.isfinite(value) for value in lifts):
        return {"supported": False, "object": name, "reason": "nonfinite_position"}
    held_lifted = [bool(contact) and lift >= lift_threshold_m for contact, lift in zip(contacts, lifts)]
    longest, _ = _longest_true_run(held_lifted)
    run, first_grasp_step = 0, None
    for index, value in enumerate(held_lifted):
        run = run + 1 if value else 0
        if run >= stable_steps:
            first_grasp_step = index  # Time when the stable grasp is confirmed.
            break
    placements = [target_count > 0 and count == target_count for count in concurrent_counts]
    return {
        "supported": True, "object": name,
        "grasp_definition": "both_fingerpads_and_lift_stable",
        "stable_steps": int(stable_steps), "lift_threshold_m": float(lift_threshold_m),
        "contact_ever": any(contacts),
        "lifted_ever": any(lift >= lift_threshold_m for lift in lifts),
        "grasp_success": longest >= stable_steps,
        "first_grasp_lift_step": first_grasp_step,
        "longest_grasp_lift_run": int(longest), "max_lift_m": max(lifts),
        # Use the actual BDDL predicate, NOT a distance proxy or a changed reward.
        # A five-step placement dwell is inappropriate when official success ends
        # the episode at the first satisfied predicate.
        "placement_ever": any(placements),
        "placement_final": bool(placements[-1]),
        "placement_after_grasp": bool(
            first_grasp_step is not None and any(placements[first_grasp_step:])
        ),
        "released_at_final_placement": bool(placements[-1] and not contacts[-1]),
    }


def _summarize_goal_predicate_episode(
    initial: dict[str, Any],
    steps: list[dict[str, Any]],
    *,
    runtime_trace: list[dict[str, Any]] | None = None,
    gt_trace: list[dict[str, Any]] | None = None,
    stable_steps: int = 5,
    lift_threshold_m: float = 0.03,
) -> dict[str, Any]:
    """Convert raw BDDL predicate snapshots into one episode summary.

    Predicates already true at reset are reported but excluded from the
    partial-success denominator.  This matters for tasks such as LIBERO-10
    task 8, whose stove is already on and whose meaningful remaining goals are
    the two moka-pot placements.
    """
    initial_predicates = {
        int(item["index"]): item for item in initial.get("predicates", [])
    }
    step_predicates = [
        {int(item["index"]): item for item in snapshot.get("predicates", [])}
        for snapshot in steps
    ]
    target_indices = [
        index
        for index, item in initial_predicates.items()
        if not bool(item.get("value", False))
    ]
    if not target_indices:
        target_indices = list(initial_predicates)

    predicate_summaries = []
    stable_onsets: list[tuple[int, int]] = []
    for index, initial_item in initial_predicates.items():
        values = [
            bool(items.get(index, {}).get("value", False))
            for items in step_predicates
        ]
        longest_run, longest_start = _longest_true_run(values)
        first_true = next((i for i, value in enumerate(values) if value), None)
        stable_onset = None
        run = 0
        for step_index, value in enumerate(values):
            run = run + 1 if value else 0
            if run >= stable_steps:
                stable_onset = step_index - stable_steps + 1
                break
        if stable_onset is not None and index in target_indices:
            stable_onsets.append((stable_onset, index))
        predicate_summaries.append(
            {
                "index": int(index),
                "label": str(initial_item.get("label", f"goal_{index}")),
                "name": str(initial_item.get("name", "unknown")),
                "arguments": list(initial_item.get("arguments", [])),
                "initial": bool(initial_item.get("value", False)),
                "ever": any(values),
                "final": bool(values[-1]) if values else bool(initial_item.get("value", False)),
                "first_true_step": first_true,
                "longest_true_run": int(longest_run),
                "stable": bool(longest_run >= stable_steps),
                "first_stable_step": stable_onset,
                "longest_run_start_step": longest_start,
            }
        )

    concurrent_counts = []
    for items in step_predicates:
        concurrent_counts.append(
            sum(bool(items.get(index, {}).get("value", False)) for index in target_indices)
        )
    target_count = len(target_indices)
    max_concurrent = max(concurrent_counts, default=0)
    all_concurrent_values = [count == target_count for count in concurrent_counts]
    all_concurrent_longest, _ = _longest_true_run(all_concurrent_values)

    initial_positions = {
        str(name): np.asarray(position, dtype=np.float64)
        for name, position in initial.get("object_positions", {}).items()
    }
    object_names = set(initial_positions)
    target_objects = []
    for item in predicate_summaries:
        if int(item["index"]) not in target_indices:
            continue
        for argument in item["arguments"]:
            if argument in object_names and argument not in target_objects:
                target_objects.append(argument)
    object_lifts = []
    for object_name in target_objects:
        initial_position = initial_positions[object_name]
        lifts = []
        for snapshot in steps:
            position = snapshot.get("object_positions", {}).get(object_name)
            lifts.append(
                float(np.asarray(position, dtype=np.float64)[2] - initial_position[2])
                if position is not None
                else float("nan")
            )
        first_lift = next(
            (
                index
                for index, value in enumerate(lifts)
                if np.isfinite(value) and value >= lift_threshold_m
            ),
            None,
        )
        finite_lifts = [value for value in lifts if np.isfinite(value)]
        object_lifts.append(
            {
                "object": object_name,
                "max_lift_m": max(finite_lifts, default=0.0),
                "first_lift_step": first_lift,
                "lifted": first_lift is not None,
            }
        )

    first_stable_goal_step = min(
        (step for step, _ in stable_onsets), default=None
    )
    first_stable_goal_index = next(
        (
            index
            for step, index in stable_onsets
            if step == first_stable_goal_step
        ),
        None,
    )
    first_goal_object = None
    if first_stable_goal_index is not None:
        first_goal = next(
            item
            for item in predicate_summaries
            if int(item["index"]) == first_stable_goal_index
        )
        first_goal_object = next(
            (argument for argument in first_goal["arguments"] if argument in target_objects),
            None,
        )
    second_object_lift = None
    if first_stable_goal_step is not None and len(target_objects) == 2:
        remaining = next(
            (name for name in target_objects if name != first_goal_object), None
        )
        if remaining is not None:
            lift_record = next(
                item for item in object_lifts if item["object"] == remaining
            )
            initial_position = initial_positions[remaining]
            first_lift_after_goal = None
            for step_index in range(first_stable_goal_step, len(steps)):
                position = steps[step_index].get("object_positions", {}).get(remaining)
                if position is None:
                    continue
                lift = float(np.asarray(position, dtype=np.float64)[2] - initial_position[2])
                if lift >= lift_threshold_m:
                    first_lift_after_goal = step_index
                    break
            second_object_lift = {
                "object": remaining,
                "lifted_after_first_stable_goal": first_lift_after_goal is not None,
                "first_lift_after_goal_step": first_lift_after_goal,
                "max_lift_m": lift_record["max_lift_m"],
            }

    runtime_transition_steps = sorted(
        {
            int(record["episode_timestep"])
            for record in (runtime_trace or [])
            if int(record.get("skill_index", 0)) > 0
            and record.get("episode_timestep") is not None
        }
    )
    gt_transition_steps = []
    elapsed = 0
    for item in (gt_trace or [])[:-1]:
        elapsed += max(1, int(item.get("length", 0) or 0))
        gt_transition_steps.append(elapsed)
    paired_transition_errors = [
        runtime - target
        for runtime, target in zip(
            runtime_transition_steps, gt_transition_steps, strict=False
        )
    ]
    nearest_goal_transition_error = None
    if first_stable_goal_step is not None and runtime_transition_steps:
        nearest = min(
            runtime_transition_steps,
            key=lambda value: abs(value - first_stable_goal_step),
        )
        nearest_goal_transition_error = nearest - first_stable_goal_step

    # For placement predicates the FIRST argument is the manipulated object;
    # a movable basket/plate in the second argument is not another grasp target.
    # Keep the older single-object and Task8 lift summaries unchanged.
    object_goal_indices: dict[str, list[int]] = defaultdict(list)
    for index in target_indices:
        item = initial_predicates[index]
        arguments = item.get("arguments", [])
        if (str(item.get("name", "")).lower() in {"in", "on"}
                and arguments and arguments[0] in initial_positions):
            object_goal_indices[str(arguments[0])].append(index)
    object_manipulations = {}
    for name, indices in object_goal_indices.items():
        object_counts = [
            sum(bool(items.get(index, {}).get("value", False)) for index in indices)
            for items in step_predicates
        ]
        object_manipulations[name] = {
            **_single_object_manipulation(
                initial, steps, [name], object_counts, len(indices),
                stable_steps=stable_steps, lift_threshold_m=lift_threshold_m,
            ),
            "goal_predicates": [str(initial_predicates[index]["label"]) for index in indices],
        }

    return {
        "supported": bool(initial_predicates),
        "stable_steps": int(stable_steps),
        "lift_threshold_m": float(lift_threshold_m),
        "target_predicate_count": int(target_count),
        "initially_satisfied_predicate_count": int(
            len(initial_predicates) - len(target_indices)
        ),
        "max_concurrent_target_predicates": int(max_concurrent),
        "max_partial_success_pct": (
            100.0 * max_concurrent / target_count if target_count else 0.0
        ),
        "any_target_ever": bool(max_concurrent > 0),
        "any_target_stable": any(
            item["stable"]
            for item in predicate_summaries
            if int(item["index"]) in target_indices
        ),
        "all_targets_simultaneous_ever": bool(max_concurrent == target_count and target_count > 0),
        "all_targets_simultaneous_stable": bool(
            all_concurrent_longest >= stable_steps and target_count > 0
        ),
        "first_stable_target_step": first_stable_goal_step,
        "predicates": predicate_summaries,
        "object_lifts": object_lifts,
        "single_object_manipulation": _single_object_manipulation(
            initial, steps, target_objects, concurrent_counts, target_count,
            stable_steps=stable_steps, lift_threshold_m=lift_threshold_m,
        ),
        "object_manipulations": object_manipulations,
        "second_object_lift": second_object_lift,
        "runtime_transition_steps": runtime_transition_steps,
        "gt_transition_steps": gt_transition_steps,
        "runtime_gt_transition_errors_steps": paired_transition_errors,
        "runtime_gt_transition_mae_steps": (
            float(np.mean(np.abs(paired_transition_errors)))
            if paired_transition_errors
            else None
        ),
        "nearest_transition_to_first_stable_target_error_steps": nearest_goal_transition_error,
    }


def _aggregate_manipulation(items: list[dict], *, n_total_episodes: int) -> dict:
    """Unknown grasp support is excluded, and an empty conditional is N/A."""
    supported = [item for item in items if item.get("supported")]
    if not supported:
        return {"supported": False, "n_episodes": 0,
                "n_total_episodes": n_total_episodes,
                "n_unsupported_episodes": n_total_episodes}
    grasped = [item for item in supported if item["grasp_success"]]
    return {
        "supported": True, "n_episodes": len(supported),
        "n_total_episodes": n_total_episodes,
        "n_unsupported_episodes": n_total_episodes - len(supported),
        "n_grasp_success": len(grasped),
        "grasp_definition": "both_fingerpads_and_lift_stable",
        "stable_steps": supported[0]["stable_steps"],
        "lift_threshold_m": supported[0]["lift_threshold_m"],
        **{
            field + "_pct": 100.0 * float(np.mean([bool(item[field]) for item in supported]))
            for field in ("contact_ever", "lifted_ever", "grasp_success", "placement_ever", "placement_final")
        },
        "placement_given_grasp_pct": (
            100.0 * float(np.mean([item["placement_after_grasp"] for item in grasped]))
            if grasped else None
        ),
    }


def _aggregate_goal_predicate_episodes(
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    supported = [episode for episode in episodes if episode.get("supported")]
    if not supported:
        return {"supported": False, "n_episodes": len(episodes)}

    def _rate(field: str) -> float:
        return 100.0 * float(np.mean([bool(episode.get(field, False)) for episode in supported]))

    predicate_values: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in supported:
        for predicate in episode.get("predicates", []):
            if predicate.get("initial"):
                continue
            predicate_values[str(predicate["label"])].append(predicate)
    predicate_rates = {
        label: {
            "ever_pct": 100.0 * float(np.mean([bool(item["ever"]) for item in values])),
            "stable_pct": 100.0 * float(np.mean([bool(item["stable"]) for item in values])),
            "final_pct": 100.0 * float(np.mean([bool(item["final"]) for item in values])),
        }
        for label, values in predicate_values.items()
    }
    second_lifts = [
        episode["second_object_lift"]
        for episode in supported
        if episode.get("second_object_lift") is not None
    ]
    transition_maes = [
        float(episode["runtime_gt_transition_mae_steps"])
        for episode in supported
        if episode.get("runtime_gt_transition_mae_steps") is not None
    ]
    target_transition_errors = [
        float(episode["nearest_transition_to_first_stable_target_error_steps"])
        for episode in supported
        if episode.get("nearest_transition_to_first_stable_target_error_steps") is not None
    ]
    manipulation_summary = _aggregate_manipulation(
        [episode.get("single_object_manipulation", {}) for episode in supported],
        n_total_episodes=len(supported),
    )
    object_names = sorted({
        name for episode in supported for name in episode.get("object_manipulations", {})
    })
    object_manipulations = {
        name: _aggregate_manipulation(
            [episode.get("object_manipulations", {}).get(name, {}) for episode in supported],
            n_total_episodes=len(supported),
        )
        for name in object_names
    }
    multi_supported = [
        episode for episode in supported
        if len(object_names) > 1 and all(
            episode.get("object_manipulations", {}).get(name, {}).get("supported")
            for name in object_names
        )
    ]
    all_grasped = [
        episode for episode in multi_supported
        if all(episode["object_manipulations"][name]["grasp_success"] for name in object_names)
    ]
    # Official success is attached to episode summaries by eval_policy before
    # aggregation. Do not replace a missing official signal by a predicate proxy.
    known_success = [episode for episode in all_grasped if isinstance(episode.get("success"), bool)]
    multi_object_summary = {
        "supported": bool(multi_supported), "objects": object_names,
        "n_episodes": len(multi_supported), "n_total_episodes": len(supported),
        "n_unsupported_episodes": len(supported) - len(multi_supported),
        "n_all_grasp_success": len(all_grasped),
        "all_objects_grasp_success_pct": (
            100.0 * len(all_grasped) / len(multi_supported) if multi_supported else None
        ),
        "n_task_outcomes_given_all_grasps": len(known_success),
        "n_task_success_and_all_grasps": sum(episode["success"] for episode in known_success),
        "task_success_given_all_grasps_pct": (
            100.0 * float(np.mean([episode["success"] for episode in known_success]))
            if known_success else None
        ),
    }
    return {
        "supported": True,
        "n_episodes": len(supported),
        "mean_max_partial_success_pct": float(
            np.mean([episode["max_partial_success_pct"] for episode in supported])
        ),
        "any_target_ever_pct": _rate("any_target_ever"),
        "any_target_stable_pct": _rate("any_target_stable"),
        "all_targets_simultaneous_ever_pct": _rate(
            "all_targets_simultaneous_ever"
        ),
        "all_targets_simultaneous_stable_pct": _rate(
            "all_targets_simultaneous_stable"
        ),
        "second_object_lift_after_first_target_pct": (
            100.0
            * float(
                np.mean(
                    [
                        bool(item["lifted_after_first_stable_goal"])
                        for item in second_lifts
                    ]
                )
            )
            if second_lifts
            else None
        ),
        "runtime_gt_transition_mae_steps": (
            float(np.mean(transition_maes)) if transition_maes else None
        ),
        "first_target_nearest_transition_bias_mean_steps": (
            float(np.mean(target_transition_errors))
            if target_transition_errors
            else None
        ),
        "first_target_nearest_transition_mae_steps": (
            float(np.mean(np.abs(target_transition_errors)))
            if target_transition_errors
            else None
        ),
        "predicate_rates": predicate_rates,
        "single_object_manipulation": manipulation_summary,
        "object_manipulations": object_manipulations,
        "multi_object_manipulation": multi_object_summary,
    }


def _policy_bool_vector(policy: nn.Module, method_name: str, num_envs: int) -> np.ndarray:
    method = getattr(policy, method_name, None)
    if not callable(method):
        return np.zeros(num_envs, dtype=bool)
    values = np.asarray(method(), dtype=bool).reshape(-1)
    if values.size != num_envs:
        raise RuntimeError(
            f"{method_name} returned {values.size} values for {num_envs} environments."
        )
    return values


def _policy_completion_vector(
    policy: nn.Module,
    num_envs: int,
    success_seen: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve learned skill completion without pre-empting task success.

    A final skill boundary says that the current skill is complete; it does not
    necessarily mean that LIBERO has exposed its task-success signal yet.  A
    skill-aware wrapper may therefore request that rollout continue on the
    final skill until success is observed, or until its own bounded failure
    timeout is reached.
    """
    policy_done = _policy_bool_vector(policy, "get_episode_done", num_envs)
    skill_end_fired = _policy_bool_vector(
        policy, "get_skill_end_fired", num_envs
    )
    policy_done |= success_seen & skill_end_fired
    if bool(getattr(policy, "wait_for_success_after_final_skill", False)):
        failure_timeout = _policy_bool_vector(
            policy, "get_final_skill_failure_timeout", num_envs
        )
        policy_done &= success_seen | failure_timeout
    return policy_done, skill_end_fired


def rollout(
    env: gym.vector.VectorEnv,
    policy: PreTrainedPolicy,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    env_postprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    seeds: list[int] | None = None,
    return_observations: bool = False,
    render_callback: Callable[[gym.vector.VectorEnv], None] | None = None,
    collect_goal_predicate_diagnostics: bool = False,
) -> dict:
    """Run a batched policy rollout once through a batch of environments.

    Note that all environments in the batch are run until the last environment is done. This means some
    data will probably need to be discarded (for environments that aren't the first one to be done).

    The return dictionary contains:
        (optional) "observation": A dictionary of (batch, sequence + 1, *) tensors mapped to observation
            keys. NOTE that this has an extra sequence element relative to the other keys in the
            dictionary. This is because an extra observation is included for after the environment is
            terminated or truncated.
        "action": A (batch, sequence, action_dim) tensor of actions applied based on the observations (not
            including the last observations).
        "reward": A (batch, sequence) tensor of rewards received for applying the actions.
        "success": A (batch, sequence) tensor of success conditions (the only time this can be True is upon
            environment termination/truncation).
        "done": A (batch, sequence) tensor of **cumulative** done conditions. For any given batch element,
            the first True is followed by True's all the way till the end. This can be used for masking
            extraneous elements from the sequences above.

    Args:
        env: The batch of environments.
        policy: The policy. Must be a PyTorch nn module.
        seeds: The environments are seeded once at the start of the rollout. If provided, this argument
            specifies the seeds for each of the environments.
        return_observations: Whether to include all observations in the returned rollout data. Observations
            are returned optionally because they typically take more memory to cache. Defaults to False.
        render_callback: Optional rendering callback to be used after the environments are reset, and after
            every step.
    Returns:
        The dictionary described above.
    """
    assert isinstance(policy, nn.Module), "Policy must be a PyTorch nn module."

    # Reset the policy and environments.
    policy.reset()
    observation, info = env.reset(seed=seeds)
    goal_diagnostic_initial = None
    goal_diagnostic_steps: list[list[dict[str, Any]]] = []
    if collect_goal_predicate_diagnostics:
        try:
            goal_diagnostic_initial = _goal_predicate_snapshots(env)
        except Exception as error:  # noqa: BLE001 - diagnostics must never break eval
            logging.warning("Goal-predicate diagnostics disabled for this rollout: %s", error)
            collect_goal_predicate_diagnostics = False
    if render_callback is not None:
        render_callback(env)

    all_observations = []
    all_actions = []
    all_rewards = []
    all_successes = []
    all_dones = []

    step = 0
    # Keep track of which environments are done.
    done = np.array([False] * env.num_envs)
    success_seen = np.zeros(env.num_envs, dtype=bool)
    motion_records = []
    motion_anchors = {}
    capture_motion = bool(getattr(policy, "capture_motion_plans", False))
    capture_gripper = bool(getattr(policy, "gripper_signal_enabled", False))
    gripper_chunks = []
    if capture_gripper:
        # A diagnostic copy must never advance state in the execution processors.
        gripper_postprocessor = deepcopy(postprocessor)
        gripper_env_postprocessor = deepcopy(env_postprocessor)
    if capture_motion:
        from lerobot.utils.motion_plan_visualization import decode_motion_plan

        # Never change processor state used to produce the executed actions.
        motion_postprocessor = deepcopy(postprocessor)
        motion_env_postprocessor = deepcopy(env_postprocessor)
    max_steps = env.call("_max_episode_steps")[0]
    progbar = trange(
        max_steps,
        desc=f"Running rollout with at most {max_steps} steps",
        disable=inside_slurm(),  # we dont want progress bar when we use slurm, since it clutters the logs
        leave=False,
    )
    check_env_attributes_and_types(env)
    while not np.all(done) and step < max_steps:
        # Numpy array to tensor and changing dictionary keys to LeRobot policy format.
        observation = preprocess_observation(observation)
        if return_observations:
            all_observations.append(deepcopy(observation))

        # Infer "task" from attributes of environments.
        # TODO: works with SyncVectorEnv but not AsyncVectorEnv
        observation = add_envs_task(env, observation)

        # Apply environment-specific preprocessing (e.g., LiberoProcessorStep for LIBERO)
        observation = env_preprocessor(observation)

        observation = preprocessor(observation)
        task0_intervention = getattr(policy, "task0_intervention", None)
        if task0_intervention is not None:
            # Never swallow failures like optional diagnostics: these privileged
            # observations determine the requested intervention itself.
            task0_intervention.observe(list(env.call("get_task0_intervention_context")), step)
        with torch.inference_mode():
            action = policy.select_action(observation)
            if capture_motion:
                plan = policy.pop_motion_plan()
                if plan is not None:
                    contexts = env.call("get_motion_plan_context")
                    motion_records.extend(decode_motion_plan(
                        plan, contexts, motion_postprocessor, motion_env_postprocessor,
                        anchors=motion_anchors,
                    ))
        action = postprocessor(action)

        # A skill-aware wrapper can finish a known final skill independently
        # of environment success. For open-ended predictor rollouts, the first
        # learned skill boundary observed after task success closes the episode.
        policy_done, skill_end_fired = _policy_completion_vector(
            policy, env.num_envs, success_seen
        )
        if np.any(policy_done):
            done |= policy_done
            if all_dones:
                all_dones[-1] = torch.from_numpy(done.copy())
            # The current observation was produced by the previous action and
            # has already been rendered. Do not execute another action once all
            # batch elements have reached their learned final boundary.
            if np.all(done) and all_actions:
                break

        action_transition = {ACTION: action}
        action_transition = env_postprocessor(action_transition)
        action = action_transition[ACTION]
        if capture_gripper:
            pop_chunks = getattr(policy, "pop_gripper_action_chunks", None)
            for predicted in pop_chunks() if callable(pop_chunks) else []:
                chunk = predicted["actions"]
                batch_size, horizon, dimensions = chunk.shape
                converted = gripper_postprocessor(chunk.reshape(-1, dimensions))
                converted = gripper_env_postprocessor({ACTION: converted})[ACTION]
                gripper_chunks.append({
                    "start_step": predicted["start_step"],
                    "actions": converted.reshape(batch_size, horizon, dimensions).detach().cpu().numpy(),
                })
        record_executed_action = getattr(policy, "record_executed_action", None)
        if record_executed_action is not None:
            record_executed_action(action)

        # Convert to CPU / numpy.
        action_numpy: np.ndarray = action.to("cpu").numpy()
        assert action_numpy.ndim == 2, "Action dimensions should be (batch, action_dim)"

        # Apply the next action.
        observation, reward, terminated, truncated, info = env.step(action_numpy)
        if collect_goal_predicate_diagnostics:
            try:
                goal_diagnostic_steps.append(_goal_predicate_snapshots(env))
            except Exception as error:  # noqa: BLE001 - preserve the ordinary eval path
                logging.warning("Goal-predicate diagnostics stopped mid-rollout: %s", error)
                collect_goal_predicate_diagnostics = False
                goal_diagnostic_initial = None
                goal_diagnostic_steps = []
        if render_callback is not None:
            render_callback(env)

        # Success is a latched metric, not necessarily an episode stop. This is
        # what lets a terminator inspect the post-success observation window.
        success_seen |= _vector_successes(info, env.num_envs)

        # Keep track of which environments are done so far.
        # Mark the episode as done if we reach the maximum step limit.
        # This ensures that the rollout always terminates cleanly at `max_steps`,
        # and allows logging/saving (e.g., videos) to be triggered consistently.
        done = terminated | truncated | done
        if step + 1 == max_steps:
            done = np.ones_like(done, dtype=bool)

        all_actions.append(torch.from_numpy(action_numpy))
        all_rewards.append(torch.from_numpy(reward))
        all_dones.append(torch.from_numpy(done))
        all_successes.append(torch.from_numpy(success_seen.copy()))

        step += 1
        running_success_rate = (
            einops.reduce(torch.stack(all_successes, dim=1), "b n -> b", "any").numpy().mean()
        )
        progbar.set_postfix({"running_success_rate": f"{running_success_rate.item() * 100:.1f}%"})
        progbar.update()

    # Track the final observation.
    if return_observations:
        observation = preprocess_observation(observation)
        all_observations.append(deepcopy(observation))

    # Stack the sequence along the first dimension so that we have (batch, sequence, *) tensors.
    ret = {
        ACTION: torch.stack(all_actions, dim=1),
        "reward": torch.stack(all_rewards, dim=1),
        "success": torch.stack(all_successes, dim=1),
        "done": torch.stack(all_dones, dim=1),
    }
    if return_observations:
        stacked_observations = {}
        for key in all_observations[0]:
            stacked_observations[key] = torch.stack([obs[key] for obs in all_observations], dim=1)
        ret[OBS_STR] = stacked_observations
    if goal_diagnostic_initial is not None:
        ret["goal_predicate_diagnostics"] = {
            "initial": goal_diagnostic_initial,
            "steps": goal_diagnostic_steps,
        }
    if capture_motion:
        ret["motion_plan_records"] = motion_records
    if capture_gripper:
        ret["gripper_action_chunks"] = gripper_chunks

    if hasattr(policy, "use_original_modules"):
        policy.use_original_modules()

    return ret


def _skill_fsq_levels(policy: PreTrainedPolicy) -> list[int]:
    config = getattr(getattr(policy, "model", None), "config", getattr(policy, "config", None))
    levels = getattr(config, "skill_fsq_levels", None)
    if levels is None:
        raise ValueError(f"Policy config {type(config).__name__} has no skill_fsq_levels.")
    if isinstance(levels, str):
        cleaned = levels.replace("[", " ").replace("]", " ").replace(",", " ")
        levels = [int(v) for v in cleaned.split()]
    return [int(v) for v in levels]


def _token_to_fsq_coord(token: int, levels: list[int]) -> list[int]:
    token = int(max(0, token))
    coords = []
    base = 1
    for level in levels:
        coords.append((token // base) % int(level))
        base *= int(level)
    return coords


def _save_frame_png(frame: np.ndarray, path: Path, size: int = 144) -> str:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(frame, dtype=np.uint8)[..., :3]
    Image.fromarray(arr).resize((size, size), Image.BILINEAR).save(path)
    return path.name


def _plot_skill_progress(path: Path, end_probs: list[dict], *, end_threshold: float = 0.5) -> str:
    """Per-skill FSQ terminator curve: predicted progress (0→1) + end probability over
    the skill's steps. (Replaces the old 7-dim action graph — the decoder action is no
    longer used directly by skillVLA.)"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(end_probs or [], key=lambda r: int(r.get("skill_step", 0)))
    prog_steps = [int(r["skill_step"]) for r in items if r.get("progress") is not None]
    progress = [float(r["progress"]) for r in items if r.get("progress") is not None]
    end_steps = [int(r["skill_step"]) for r in items]
    end_p = [float(r.get("prob", 0.0)) for r in items]

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    if prog_steps:
        ax.plot(prog_steps, progress, color="#1f77b4", linewidth=1.6, marker="o", markersize=2.5, label="progress")
    if end_steps:
        ax.plot(end_steps, end_p, color="#d62728", linewidth=1.3, linestyle="--", label="end prob")
    ax.axhline(float(end_threshold), color="#888888", linewidth=0.8, linestyle=":", label=f"end thr {end_threshold:g}")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("skill step", fontsize=8)
    ax.set_ylabel("FSQ terminator", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=7)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path.name


def _plot_skill_timeline_comparison(
    path: Path,
    gt_timeline: list[dict],
    actual_skills: list[dict],
) -> str | None:
    """Wide horizontal Gantt comparing GT skill-transition timing (top row) against the runtime
    FSQ-terminator timing (bottom row). Both follow the same ordered skill codes, so each segment
    is colored by its FSQ token and faint guide lines mark the GT transition boundaries — the
    terminator firing early/late shows as its colored bands shifting left/right of those lines.

    gt_timeline: [{"token", "length"}, ...] (GT demo frame count per skill).
    actual_skills: episode "skills" payload [{"token", "start_t", "end_t"}, ...] (env steps).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if not gt_timeline and not actual_skills:
        return None

    def tok_color(tok: int):
        return cm.tab20((int(tok) % 20) / 20.0)

    # GT segments laid out cumulatively from t=0.
    gt_segs, t0 = [], 0
    for s in gt_timeline:
        length = max(int(s.get("length", 0) or 0), 0)
        gt_segs.append((t0, length, int(s.get("token", -1))))
        t0 += length
    gt_total = t0

    # Actual (terminator) segments from recorded start/end timesteps.
    act_segs = []
    for s in actual_skills:
        st, en = int(s.get("start_t", 0)), int(s.get("end_t", 0))
        act_segs.append((st, max(en - st, 0), int(s.get("token", -1))))
    act_total = max((st + length for st, length, _ in act_segs), default=0)

    xmax = max(gt_total, act_total, 1)
    fig, ax = plt.subplots(figsize=(13, 1.9))
    rows = [("GT (demo)", gt_segs, 1.1), ("Terminator", act_segs, 0.1)]
    for _label, segs, y in rows:
        for st, length, tok in segs:
            if length <= 0:
                continue
            ax.add_patch(Rectangle((st, y), length, 0.7, facecolor=tok_color(tok),
                                   edgecolor="white", linewidth=1.0))
            if length >= xmax * 0.03:
                ax.text(st + length / 2, y + 0.35, f"#{tok}", ha="center", va="center",
                        fontsize=7, color="#17202a")

    # Faint guide lines at GT transition boundaries (span both rows for visual comparison).
    for boundary, *_ in gt_segs[1:]:
        ax.axvline(boundary, color="#888888", linewidth=0.7, linestyle="--", alpha=0.55)
    if gt_total:
        ax.axvline(gt_total, color="#888888", linewidth=0.7, linestyle="--", alpha=0.55)

    ax.set_xlim(0, xmax * 1.01)
    ax.set_ylim(-0.05, 2.0)
    ax.set_yticks([0.45, 1.45])
    ax.set_yticklabels(["terminator", "GT (demo)"], fontsize=9)
    ax.set_xlabel("timestep", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title("skill transition timing — GT vs terminator (dashed = GT boundaries)", fontsize=9)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path.name


def _load_raw_dataset_meta(dataset_dir: Path):
    import pandas as pd

    files = sorted((dataset_dir / "meta" / "episodes").rglob("file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode parquet files under {dataset_dir / 'meta' / 'episodes'}")
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def _skill_banner_color(skill_id: int) -> tuple[int, int, int]:
    """Return a deterministic, eval-global color for a skill ID."""
    if skill_id < 0:
        return (80, 80, 80)
    # Golden-ratio hue spacing keeps nearby integer IDs visually distinct while
    # making the mapping independent of task, episode, model, and Python's hash seed.
    hue = (int(skill_id) * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.68, 0.78)
    return tuple(round(channel * 255) for channel in (red, green, blue))


def _skill_ids_from_trace(
    trace: list[dict],
    *,
    batch_index: int,
    n_video_frames: int,
    video_frame_stride: int,
) -> list[int] | None:
    """Sample the active skill trace at the timesteps represented by saved video frames."""
    records = sorted(
        (
            record
            for record in trace
            if int(record.get("batch_index", 0)) == int(batch_index)
        ),
        key=lambda record: int(record.get("episode_timestep", 0)),
    )
    if not records:
        return None

    result: list[int] = []
    record_index = 0
    stride = max(1, int(video_frame_stride))
    for frame_index in range(int(n_video_frames)):
        episode_timestep = frame_index * stride
        while (
            record_index + 1 < len(records)
            and int(records[record_index + 1].get("episode_timestep", 0))
            <= episode_timestep
        ):
            record_index += 1
        result.append(int(records[record_index].get("codebook_token", -1)))
    return result


def _skill_video_segments_from_trace(
    trace: list[dict],
    *,
    batch_index: int,
    n_video_frames: int,
    video_frame_stride: int,
) -> list[tuple[int, int, int, int]]:
    """Return visible skill occurrences as ``(index, token, start, stop)``.

    ``start`` and ``stop`` index saved video frames, with ``stop`` exclusive.
    Occurrences are keyed by their trace record rather than just their token,
    so consecutive occurrences of the same codebook token remain separate.
    Skills shorter than the configured frame stride may have no rendered frame
    and therefore cannot produce a clip.
    """
    records = sorted(
        (
            record
            for record in trace
            if int(record.get("batch_index", 0)) == int(batch_index)
        ),
        key=lambda record: int(record.get("episode_timestep", 0)),
    )
    if not records or int(n_video_frames) <= 0:
        return []

    active_records: list[int] = []
    record_index = 0
    stride = max(1, int(video_frame_stride))
    for frame_index in range(int(n_video_frames)):
        episode_timestep = frame_index * stride
        while (
            record_index + 1 < len(records)
            and int(records[record_index + 1].get("episode_timestep", 0))
            <= episode_timestep
        ):
            record_index += 1
        active_records.append(record_index)

    segments: list[tuple[int, int, int, int]] = []
    start_frame = 0
    for stop_frame in range(1, len(active_records) + 1):
        if (
            stop_frame < len(active_records)
            and active_records[stop_frame] == active_records[start_frame]
        ):
            continue
        record = records[active_records[start_frame]]
        segments.append(
            (
                int(record.get("skill_index", active_records[start_frame])),
                int(record.get("codebook_token", -1)),
                start_frame,
                stop_frame,
            )
        )
        start_frame = stop_frame
    return segments


def _write_skill_video_clips(
    clips: list[tuple[str, np.ndarray]], video_fps: int
) -> None:
    """Encode one episode's skill clips sequentially in a background worker."""
    for path, frames in clips:
        write_video(path, frames, video_fps)


def _latent_values_from_trace(
    trace: list[dict],
    *,
    field: str,
    batch_index: int,
    n_video_frames: int,
    video_frame_stride: int,
) -> list[list[float]] | None:
    """Sample the most recent 2-D latent at every rendered video frame.

    New traces store one point per planned action chunk.  Older traces only
    have a top-level value per skill, which remains supported as a fallback.
    """
    records = sorted(
        (
            record
            for record in trace
            if int(record.get("batch_index", 0)) == int(batch_index)
        ),
        key=lambda record: int(record.get("episode_timestep", 0)),
    )
    samples: list[tuple[int, list[float]]] = []
    for record in records:
        skill_start = int(record.get("episode_timestep", 0))
        points = record.get("latent_points", [])
        point_samples = []
        if isinstance(points, list):
            for point in points:
                if not isinstance(point, dict) or field not in point:
                    continue
                point_samples.append(
                    (
                        int(point.get("episode_timestep", skill_start)),
                        point[field],
                    )
                )
        if point_samples:
            samples.extend(point_samples)
        elif field in record:
            samples.append((skill_start, record[field]))

    if not samples:
        return None

    samples.sort(key=lambda item: item[0])
    result: list[list[float]] = []
    sample_index = -1
    stride = max(1, int(video_frame_stride))
    missing = [float("nan"), float("nan")]
    for frame_index in range(int(n_video_frames)):
        episode_timestep = frame_index * stride
        while (
            sample_index + 1 < len(samples)
            and samples[sample_index + 1][0] <= episode_timestep
        ):
            sample_index += 1
        raw = missing if sample_index < 0 else samples[sample_index][1]
        values = np.asarray(raw if raw is not None else missing, dtype=np.float32).reshape(-1)
        result.append(
            values[:2].tolist() if values.size >= 2 else list(missing)
        )
    return result


def _progress_values_from_trace(
    trace: list[dict],
    *,
    batch_index: int,
    n_video_frames: int,
    video_frame_stride: int,
) -> list[float] | None:
    """Sample terminator progress at the timesteps represented by saved video frames."""
    samples: list[tuple[int, float]] = []
    for record in trace:
        if int(record.get("batch_index", 0)) != int(batch_index):
            continue
        skill_start = int(record.get("episode_timestep", 0))
        # Reset at the actual skill transition. A same-timestep terminator
        # reading for the new skill, when present, overrides this reset.
        samples.append((skill_start, 0.0))
        for point in record.get("end_probs", []):
            # New traces record the exact global timestep. The fallback keeps
            # older trace producers usable when progress is rendered elsewhere.
            episode_timestep = int(
                point.get(
                    "episode_timestep",
                    skill_start + int(point.get("skill_step", 0)),
                )
            )
            samples.append((episode_timestep, float(point.get("progress", float("nan")))))
    if not samples:
        return None

    samples.sort(key=lambda item: item[0])
    result: list[float] = []
    sample_index = 0
    stride = max(1, int(video_frame_stride))
    for frame_index in range(int(n_video_frames)):
        episode_timestep = frame_index * stride
        while (
            sample_index + 1 < len(samples)
            and samples[sample_index + 1][0] <= episode_timestep
        ):
            sample_index += 1
        result.append(samples[sample_index][1])
    return result


def _termination_values_from_trace(
    trace: list[dict],
    *,
    batch_index: int,
    n_video_frames: int,
    video_frame_stride: int,
    end_threshold: float,
) -> list[float] | None:
    """Sample termination probability, latched after threshold until the next skill."""
    samples: list[tuple[int, float]] = []
    threshold = float(end_threshold)
    for record in trace:
        if int(record.get("batch_index", 0)) != int(batch_index):
            continue
        skill_start = int(record.get("episode_timestep", 0))
        samples.append((skill_start, 0.0))
        latched_value: float | None = None
        for point in record.get("end_probs", []):
            episode_timestep = int(
                point.get(
                    "episode_timestep",
                    skill_start + int(point.get("skill_step", 0)),
                )
            )
            probability = float(point.get("prob", float("nan")))
            if latched_value is None and np.isfinite(probability) and probability >= threshold:
                latched_value = probability
            samples.append(
                (
                    episode_timestep,
                    latched_value if latched_value is not None else probability,
                )
            )
    if not samples:
        return None

    samples.sort(key=lambda item: item[0])
    result: list[float] = []
    sample_index = 0
    stride = max(1, int(video_frame_stride))
    for frame_index in range(int(n_video_frames)):
        episode_timestep = frame_index * stride
        while (
            sample_index + 1 < len(samples)
            and samples[sample_index + 1][0] <= episode_timestep
        ):
            sample_index += 1
        result.append(samples[sample_index][1])
    return result


def _draw_goal_marker(image, pixel, *, color: tuple[int, int, int], marker: str = "cross") -> None:
    """Draw the goal marker if the overlay module is importable; never raise into rendering."""
    try:
        from goal_overlay import draw_goal  # noqa: PLC0415 - eval src dir joins sys.path at runtime
    except ImportError:
        return
    draw_goal(image, pixel, color=color, marker=marker)


def _video_goal_values(policy, *, batch_index, n_video_frames, video_frame_stride):
    """Actual Expert XYZ and input UV, sampled on the video's frame timeline."""
    try:
        from goal_overlay import values_from_trace  # noqa: PLC0415

        trace = policy.get_skill_trace() or []
        config = getattr(policy, "config", None)
        predicts_xyz = (
            getattr(config, "uses_start_predicted_expert_xyz", False)
            or getattr(config, "uses_predicted_expert_xyz", False)
        ) and getattr(policy, "expert_xyz_source", "predicted") != "gt"
        kwargs = dict(batch_index=batch_index, n_video_frames=n_video_frames,
                      video_frame_stride=video_frame_stride)
        return (
            values_from_trace(trace, "expert_end_xyz_m", 3,
                              fallback=None if predicts_xyz else "end_pose", **kwargs),
            values_from_trace(trace, "focus_uv", 2, **kwargs),
        )
    except Exception as error:  # noqa: BLE001
        logging.warning("Video goal values unavailable for episode %d: %s", batch_index, error)
        return None, None


def _fullskill_overlay_pixels(
    policy, env, *, batch_index: int, n_video_frames: int,
    video_frame_stride: int, height: int, width: int,
):
    """Project cached B-spline absolute XYZ into the rollout's fixed camera."""
    if not getattr(policy, "capture_fullskill_video", False):
        return None, None
    try:
        from goal_overlay import agent_view_transform, fullskill_from_trace, marks_in_agent_view  # noqa: PLC0415

        plans = fullskill_from_trace(
            policy.get_skill_trace() or [], batch_index=batch_index,
            n_video_frames=n_video_frames, video_frame_stride=video_frame_stride,
        )
        if plans[0] is None:
            return None, None
        transform = _environment_top_camera_transform(env, batch_index, height=height, width=width)
        # The trace already contains world XYZ, so no second grounding offset.
        return tuple(
            marks_in_agent_view(transform, plan.reshape(-1, 3), None, height=height, width=width)
            .pixels.reshape(*plan.shape[:-1], 2)
            for plan in plans
        )
    except Exception as error:  # noqa: BLE001
        logging.warning("Fullskill video overlay unavailable for episode %d: %s", batch_index, error)
        return None, None


def _environment_wrist_mirror_x(env, batch_index):
    sub_envs = getattr(env, "envs", ())
    if batch_index >= len(sub_envs):
        return True
    return getattr(sub_envs[batch_index].unwrapped, "wrist_camera_mirror_x", True)


def _environment_top_camera_transform(env, batch_index, *, height, width):
    base = env.envs[batch_index].unwrapped
    calibrated = getattr(base, "camera_transform", None)
    if callable(calibrated):
        return calibrated(height=height, width=width)
    from goal_overlay import agent_view_transform
    return agent_view_transform(base._env.env.sim, height=height, width=width)


def _bottleneck_overlay_pixels(
    policy, env, *, batch_index, n_video_frames, video_frame_stride, height, width,
):
    """Project world XYZ into each input camera; patch boxes use their own image orientation."""
    from goal_overlay import (
        agent_view_transform, bottleneck_from_trace, marks_in_agent_view, marks_in_wrist_view,
    )

    getter = getattr(policy, "get_skill_trace", None)
    overlays = bottleneck_from_trace(
        (getter() or []) if callable(getter) else [], batch_index=batch_index,
        n_video_frames=n_video_frames, video_frame_stride=video_frame_stride,
    )
    for values in overlays.values():
        if "xyz_world" in values:
            try:
                transform = _environment_top_camera_transform(env, batch_index, height=height, width=width)
                values["xyz_pixels"] = marks_in_agent_view(
                    transform, values["xyz_world"], None, height=height, width=width,
                ).pixels
            except Exception as error:  # Video-only failure must not lose rollout metrics.
                logging.warning("Bottleneck XYZ video projection unavailable: %s", error)
            try:
                poses = policy.get_eef_pose_log()
                steps = values["input_timestep"]
                valid = np.isfinite(steps) & (steps >= 0) & (steps < len(poses))
                pixels = np.full((n_video_frames, 2), np.nan)
                if valid.any():
                    goals = values["xyz_world"][valid].copy()
                    # RAW_STATE is episode-grounded before normalization; match that frame.
                    origin = policy.get_grounding_offset()
                    if origin is not None:
                        goals -= np.asarray(origin).reshape(-1, 3)[batch_index]
                    pixels[valid] = marks_in_wrist_view(
                        poses[steps[valid].astype(int), batch_index], goals,
                        height=height, width=width,
                        mirror_x=_environment_wrist_mirror_x(env, batch_index),
                    ).pixels
                values["wrist_xyz_pixels"] = pixels
            except Exception as error:
                logging.warning("Bottleneck wrist XYZ video projection unavailable: %s", error)
        if "top_patch_box_uv" in values:
            values["patch_pixels"] = ((values["top_patch_box_uv"] + 1) / 2
                                      * np.array([width - 1, height - 1] * 2))
        if "wrist_patch_box_uv" in values:
            values["wrist_patch_pixels"] = ((values["wrist_patch_box_uv"] + 1) / 2
                                            * np.array([width - 1, height - 1] * 2))
    return overlays


def _goal_overlay_pixels(
    policy,
    env,
    *,
    batch_index: int,
    n_video_frames: int,
    video_frame_stride: int,
    height: int,
    width: int,
):
    """Where the conditioned skill-end goal sits in each rendered frame: (agent view, wrist).

    A missed goal and an unknown goal look identical in a rollout video; drawing the goal the
    policy was actually given tells them apart. Returns (None, None) whenever anything needed is
    missing or unusable -- a debugging overlay must never cost an evaluation run.
    """
    try:
        from goal_overlay import (  # noqa: PLC0415 - the eval src dir is only on sys.path at runtime
            agent_view_transform,
            marks_in_agent_view,
            marks_in_wrist_view,
        )

        goals, _ = _video_goal_values(
            policy, batch_index=batch_index, n_video_frames=n_video_frames,
            video_frame_stride=video_frame_stride,
        )
        if goals is None:
            return None, None
        stride = max(1, int(video_frame_stride))

    except Exception as error:  # noqa: BLE001 - never let an overlay break an evaluation
        logging.warning("Goal overlay unavailable for episode %d: %s", batch_index, error)
        return None, None

    # Each camera degrades on its own: a missing simulation handle must not cost the wrist
    # overlay, which is the one that needs no camera lookup at all.
    wrist = None
    try:
        poses = policy.get_eef_pose_log()
        if poses.ndim == 3 and poses.shape[0] and batch_index < poses.shape[1]:
            steps = np.minimum(np.arange(len(goals)) * stride, poses.shape[0] - 1)
            wrist = marks_in_wrist_view(
                poses[steps, batch_index], goals, height=height, width=width,
                mirror_x=_environment_wrist_mirror_x(env, batch_index)
            ).pixels
    except Exception as error:  # noqa: BLE001
        logging.warning("Wrist goal overlay unavailable for episode %d: %s", batch_index, error)

    agent = None
    try:
        grounding = policy.get_grounding_offset()
        if grounding is not None and np.asarray(grounding).ndim > 1:
            grounding = np.asarray(grounding)[batch_index]
        agent = marks_in_agent_view(
            _environment_top_camera_transform(env, batch_index, height=height, width=width),
            goals,
            grounding,
            height=height,
            width=width,
        ).pixels
    except Exception as error:  # noqa: BLE001
        logging.warning("Agent-view goal overlay unavailable for episode %d: %s", batch_index, error)

    return agent, wrist


def _make_presentation_eval_video(
    frames: np.ndarray,
    task_description: str | None,
    skill_ids: list[int] | np.ndarray,
    *,
    output_size: int = 768,
    tint_alpha: float = 0.20,
) -> np.ndarray:
    """Build a clean rollout-only companion clip for talks and demos.

    Unlike :func:`_annotate_eval_video`, this operates directly on simulator
    frames. It therefore contains no outcome bar, camera badge, goal marker,
    VSA panel, terminator gauge, or latent plot. The only overlays are a stable
    skill-specific full-frame tint, the centered skill ID, and the language
    instruction at the bottom.
    """
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    values = np.asarray(frames)
    if values.ndim != 4 or values.shape[-1] < 3:
        raise ValueError(f"frames must have shape (T, H, W, 3), got {values.shape}.")
    normalized_skill_ids = np.asarray(skill_ids, dtype=np.int64).reshape(-1)
    if len(normalized_skill_ids) != len(values):
        raise ValueError(
            "skill_ids must contain exactly one ID per video frame: "
            f"got {len(normalized_skill_ids)} IDs for {len(values)} frames."
        )
    output_size = int(output_size)
    if output_size <= 0:
        raise ValueError("output_size must be positive.")
    tint_alpha = float(tint_alpha)
    if not 0.0 <= tint_alpha <= 1.0:
        raise ValueError("tint_alpha must be in [0, 1].")

    def _font(size: int):
        try:
            return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
        except Exception:  # noqa: BLE001
            return ImageFont.load_default()

    prompt = str(task_description or "").strip()
    prompt_h = max(54, round(output_size * 0.075)) if prompt else 0
    prompt_banner = None
    if prompt:
        prompt_banner = Image.new("RGB", (output_size, prompt_h), (20, 20, 20))
        prompt_draw = ImageDraw.Draw(prompt_banner)
        prompt_font = _font(max(16, round(prompt_h * 0.37)))
        prompt_box = prompt_draw.textbbox((0, 0), prompt, font=prompt_font)
        while (
            prompt_box[2] - prompt_box[0] > output_size - 24
            and getattr(prompt_font, "size", 0) > 12
        ):
            prompt_font = _font(prompt_font.size - 1)
            prompt_box = prompt_draw.textbbox((0, 0), prompt, font=prompt_font)
        prompt_w = prompt_box[2] - prompt_box[0]
        prompt_text_h = prompt_box[3] - prompt_box[1]
        prompt_draw.text(
            (
                (output_size - prompt_w) / 2,
                (prompt_h - prompt_text_h) / 2 - prompt_box[1],
            ),
            prompt,
            fill=(240, 240, 240),
            font=prompt_font,
        )

    skill_font = _font(max(36, round(output_size * 0.068)))
    rendered_frames = []
    for frame, skill_id in zip(values, normalized_skill_ids, strict=True):
        image = Image.fromarray(frame[..., :3].astype(np.uint8, copy=False)).resize(
            (output_size, output_size), Image.Resampling.BICUBIC
        )
        tint = Image.new("RGB", image.size, _presentation_skill_color(int(skill_id)))
        image = Image.blend(image, tint, tint_alpha)
        canvas = Image.new(
            "RGB", (output_size, output_size + prompt_h), (20, 20, 20)
        )
        canvas.paste(image, (0, 0))
        draw = ImageDraw.Draw(canvas)
        label = f"Skill {int(skill_id)}" if int(skill_id) >= 0 else "Skill unknown"
        label_box = draw.textbbox(
            (0, 0), label, font=skill_font, stroke_width=2
        )
        label_w = label_box[2] - label_box[0]
        label_h = label_box[3] - label_box[1]
        draw.text(
            (
                (output_size - label_w) / 2,
                (output_size - label_h) / 2 - label_box[1],
            ),
            label,
            fill=(255, 255, 255),
            font=skill_font,
            stroke_width=3,
            stroke_fill=(10, 10, 10),
        )
        if prompt_banner is not None:
            canvas.paste(prompt_banner, (0, output_size))
        rendered_frames.append(np.asarray(canvas, dtype=np.uint8))
    return np.stack(rendered_frames)


def _annotate_eval_video(
    frames: np.ndarray,
    success: bool,
    task_description: str | None,
    skill_ids: list[int] | np.ndarray | None = None,
    progress_values: list[float] | np.ndarray | None = None,
    progress_threshold: float | None = None,
    termination_values: list[float] | np.ndarray | None = None,
    end_threshold: float | None = None,
    predicted_latents: list[list[float]] | np.ndarray | None = None,
    oracle_latents: list[list[float]] | np.ndarray | None = None,
    baseline_latents: list[list[float]] | np.ndarray | None = None,
    vsa_top_frames: np.ndarray | None = None,
    vsa_wrist_frames: np.ndarray | None = None,
    *,
    rollout_label: str = "ROLLOUT",
    top_label: str = "VSA TOP INPUT",
    wrist_label: str = "VSA WRIST INPUT",
    rollout_goal_pixels: np.ndarray | None = None,
    top_goal_pixels: np.ndarray | None = None,
    wrist_goal_pixels: np.ndarray | None = None,
    goal_color: tuple[int, int, int] = (255, 64, 64),
    expert_xyz_values: np.ndarray | None = None,
    input_uv_values: np.ndarray | None = None,
    expert_xyz_label: str = "Pred XYZ",
    input_uv_label: str = "Input UV",
    top_uv_enabled: bool = True,
    fullskill_start_pixels: np.ndarray | None = None,
    fullskill_replan_pixels: np.ndarray | None = None,
    fullskill_gripper_open_fraction: np.ndarray | None = None,
    fullskill_gripper_calibrated: bool = False,
    fullskill_gripper_action: bool = False,
    bottleneck_overlays: dict | None = None,
) -> np.ndarray:
    """Eval-video annotation with outcome/skill bars and terminator gauges.

    The camera-panel labels default to the SkillVLA wording; other policies (pi05) pass their own.

    Progress is rendered only when the caller supplies ``progress_values``;
    termination-only models leave it as ``None``. Skill colors are stable
    across the evaluation, and each gauge marks its configured threshold.
    frames (t, H, W, 3) uint8 → taller frames."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    t, h, w = frames.shape[:3]

    def _font(size: int):
        try:
            return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
        except Exception:  # noqa: BLE001  (bitmap fallback — size is then fixed/small)
            return ImageFont.load_default()

    def _normalize_gauge_values(values, name: str):
        if values is None:
            return None
        normalized = np.asarray(values, dtype=np.float32).reshape(-1)
        if len(normalized) != t:
            raise ValueError(
                f"{name} must contain exactly one value per video frame: "
                f"got {len(normalized)} values for {t} frames."
            )
        return normalized

    normalized_termination = _normalize_gauge_values(
        termination_values, "termination_values"
    )
    normalized_progress = _normalize_gauge_values(
        progress_values, "progress_values"
    )

    def _normalize_latent_values(values, name: str):
        if values is None:
            return None
        normalized = np.asarray(values, dtype=np.float32)
        if normalized.size != t * 2:
            raise ValueError(
                f"{name} must have shape ({t}, 2), got {normalized.shape}."
            )
        normalized = normalized.reshape(t, 2)
        return normalized if np.isfinite(normalized).any() else None

    normalized_predicted_latents = _normalize_latent_values(
        predicted_latents, "predicted_latents"
    )
    normalized_oracle_latents = _normalize_latent_values(
        oracle_latents, "oracle_latents"
    )
    normalized_baseline_latents = _normalize_latent_values(
        baseline_latents, "baseline_latents"
    )
    uv_pixels = None
    if input_uv_values is not None:
        from goal_overlay import marks_from_uv  # noqa: PLC0415

        uv_pixels = marks_from_uv(input_uv_values, height=h, width=w)
    uv_color = (0, 220, 255)

    def _camera_panel(
        values: np.ndarray, *, label: str, goal_pixels: np.ndarray | None = None,
        input_uv_pixels: np.ndarray | None = None, show_values: bool = False,
        show_fullskill: bool = False, prediction_view: str = "top",
    ) -> np.ndarray:
        values = np.asarray(values)
        if values.ndim != 4 or values.shape[0] != t or values.shape[-1] < 3:
            raise ValueError(
                f"{label} frames must have shape ({t}, H, W, 3), got "
                f"{values.shape}."
            )
        values = values[..., :3].astype(frames.dtype, copy=False)
        if values.shape[1:3] != (h, w):
            values = np.stack(
                [
                    np.asarray(
                        Image.fromarray(frame).resize((w, h), Image.BILINEAR),
                        dtype=frames.dtype,
                    )
                    for frame in values
                ]
            )
        label_font = _font(max(9, int(h * 0.05)))
        rendered = values.copy()
        for index, frame in enumerate(rendered):
            image = Image.fromarray(frame)
            if show_fullskill and fullskill_start_pixels is not None:
                from goal_overlay import draw_fullskill  # noqa: PLC0415

                draw_fullskill(
                    image, fullskill_start_pixels[index],
                    None if fullskill_replan_pixels is None else fullskill_replan_pixels[index],
                    gripper_open_fraction=(None if fullskill_gripper_open_fraction is None
                                           else fullskill_gripper_open_fraction[index]),
                )
            panel_draw = ImageDraw.Draw(image)
            text_width = panel_draw.textlength(label, font=label_font)
            label_h = max(18, int(h * 0.09))
            panel_draw.rectangle(
                (0, 0, min(w, int(text_width) + 12), label_h),
                fill=(18, 20, 24),
            )
            panel_draw.text((6, 3), label, fill=(245, 245, 245), font=label_font)
            if goal_pixels is not None and index < len(goal_pixels):
                _draw_goal_marker(image, goal_pixels[index], color=goal_color)
            if input_uv_pixels is not None and index < len(input_uv_pixels):
                _draw_goal_marker(image, input_uv_pixels[index], color=uv_color, marker="circle")
            y = label_h + 2
            if input_uv_pixels is not None:
                panel_draw.text((5, y), input_uv_label, fill=uv_color,
                                font=label_font, stroke_width=1, stroke_fill=(0, 0, 0))
                y += max(12, int(h * 0.06))
            if show_values:
                for name, coordinates, color in (
                    (expert_xyz_label, expert_xyz_values, goal_color),
                ):
                    if bottleneck_overlays:
                        continue  # Do not conflate conditioned XYZ with auxiliary predictions.
                    if coordinates is None or index >= len(coordinates) or not np.isfinite(coordinates[index]).all():
                        continue
                    value = ", ".join(f"{v:+.3f}" for v in coordinates[index])
                    text = f"{name}: {value}" + (" m" if coordinates is expert_xyz_values else "")
                    panel_draw.text((5, y), text, fill=color, font=label_font,
                                    stroke_width=1, stroke_fill=(0, 0, 0))
                    y += max(12, int(h * 0.06))
                for tower, values in (bottleneck_overlays or {}).items():
                    color = (255, 100, 70) if tower == "upper" else (180, 120, 255)
                    pixels = values.get("wrist_xyz_pixels" if prediction_view == "wrist" else "xyz_pixels")
                    if pixels is not None:
                        _draw_goal_marker(image, pixels[index], color=color)
                    boxes = values.get("wrist_patch_pixels" if prediction_view == "wrist" else "patch_pixels")
                    if boxes is not None and np.isfinite(boxes[index]).all():
                        panel_draw.rectangle(tuple(boxes[index]), outline=color, width=max(2, w // 160))
                    name = tower.capitalize() if len(bottleneck_overlays) > 1 else "Bottleneck"
                    components = []
                    if pixels is not None and np.isfinite(pixels[index]).all():
                        components.append("Pred XYZ +")
                    if boxes is not None and np.isfinite(boxes[index]).all():
                        components.append("Pred UV patch")
                    if not components:
                        continue
                    panel_draw.text((5, y), f"{name}: {' / '.join(components)}", fill=color,
                                    font=label_font, stroke_width=1, stroke_fill=(0, 0, 0))
                    y += max(12, int(h * 0.06))
            if show_fullskill and fullskill_start_pixels is not None:
                legend = (((("Latest plan: GT open-width" if fullskill_gripper_calibrated else "Latest plan: wider fingers"), (45, 125, 255)),
                           (("Latest plan: GT grasp-width" if fullskill_gripper_calibrated else "Latest plan: narrower fingers"), (245, 65, 65)))
                          if fullskill_gripper_open_fraction is not None else
                          (("Latest plan: gripper unavailable", (160, 170, 185)),))
                if fullskill_gripper_action and fullskill_gripper_open_fraction is not None:
                    legend = (("Latest plan: open command", (45, 125, 255)),
                              ("Latest plan: close command", (245, 65, 65)))
                for name, color in legend:
                    panel_draw.text((5, y), name, fill=color, font=label_font,
                                    stroke_width=1, stroke_fill=(0, 0, 0))
                    y += max(12, int(h * 0.06))
            rendered[index] = np.asarray(image, dtype=frames.dtype)
        return rendered

    camera_panels = []
    if (
        vsa_top_frames is not None
        or vsa_wrist_frames is not None
        or rollout_goal_pixels is not None
        or input_uv_values is not None
        or expert_xyz_values is not None
        or fullskill_start_pixels is not None
        or bottleneck_overlays
    ):
        camera_panels.append(
            _camera_panel(frames, label=rollout_label,
                          goal_pixels=rollout_goal_pixels if vsa_top_frames is None and not bottleneck_overlays else None,
                          input_uv_pixels=uv_pixels if top_uv_enabled else None,
                          show_fullskill=True)
        )
    else:
        camera_panels.append(frames)
    if vsa_top_frames is not None:
        camera_panels.append(
            _camera_panel(
                vsa_top_frames, label=top_label,
                goal_pixels=None if bottleneck_overlays or not top_uv_enabled else top_goal_pixels,
                show_values=top_uv_enabled,
            )
        )
    if vsa_wrist_frames is not None:
        camera_panels.append(
            _camera_panel(
                vsa_wrist_frames, label=wrist_label,
                goal_pixels=None if bottleneck_overlays else wrist_goal_pixels,
                show_values=True, prediction_view="wrist",
            )
        )
    camera_frames = (
        np.concatenate(camera_panels, axis=2)
        if len(camera_panels) > 1
        else camera_panels[0]
    )

    gauge_specs = []
    if normalized_termination is not None:
        gauge_specs.append(
            (
                "TERM",
                normalized_termination,
                end_threshold,
                (155, 89, 182),
                (231, 76, 60),
            )
        )
    if normalized_progress is not None:
        gauge_specs.append(
            (
                "PROG",
                normalized_progress,
                progress_threshold,
                (52, 152, 219),
                (46, 204, 113),
            )
        )

    # Right-side dynamic gauges. Cache by rounded percentage so repeated values
    # and subsequent videos do not redraw identical PIL panels.
    gauge_w = max(48, w // 6) if gauge_specs else 0
    canvas_w = camera_frames.shape[2] + gauge_w * len(gauge_specs)

    def _gauge_frames(title, values, raw_threshold, below_color, above_color):
        gauge_font = _font(max(9, int(gauge_w * 0.18)))
        track_x0 = max(8, int(gauge_w * 0.31))
        track_x1 = min(gauge_w - 8, int(gauge_w * 0.69))
        track_top = max(24, h // 9)
        track_bottom = h - max(22, h // 10)
        track_height = max(1, track_bottom - track_top)
        threshold = (
            float(np.clip(raw_threshold, 0.0, 1.0))
            if raw_threshold is not None
            else None
        )
        threshold_key = -1 if threshold is None else round(threshold * 10_000)
        panel_cache: dict[int, np.ndarray] = {}
        percentages = []
        for value in values:
            percentage = (
                -1
                if not np.isfinite(value)
                else int(round(float(np.clip(value, 0.0, 1.0)) * 100))
            )
            percentages.append(percentage)
            if percentage in panel_cache:
                continue
            cache_key = (
                gauge_w,
                h,
                title,
                threshold_key,
                percentage,
                frames.dtype.str,
            )
            cached_panel = _EVAL_GAUGE_CACHE.get(cache_key)
            if cached_panel is not None:
                panel_cache[percentage] = cached_panel
                continue
            panel = Image.new("RGB", (gauge_w, h), (22, 24, 28))
            panel_draw = ImageDraw.Draw(panel)
            panel_draw.text(
                ((gauge_w - panel_draw.textlength(title, font=gauge_font)) / 2, 4),
                title,
                fill=(235, 235, 235),
                font=gauge_font,
            )
            if percentage >= 0:
                if percentage > 0:
                    fill_bottom = track_bottom - 2
                    fill_top = min(
                        fill_bottom,
                        track_bottom
                        - max(2, round(track_height * percentage / 100)),
                    )
                    fill_color = (
                        above_color
                        if threshold is not None and percentage / 100 >= threshold
                        else below_color
                    )
                    panel_draw.rectangle(
                        (track_x0 + 2, fill_top, track_x1 - 2, fill_bottom),
                        fill=fill_color,
                    )
                value_label = f"{percentage}%"
            else:
                value_label = "N/A"
            panel_draw.rectangle(
                (track_x0, track_top, track_x1, track_bottom),
                outline=(210, 210, 210),
                width=2,
            )
            if threshold is not None:
                threshold_y = track_bottom - round(track_height * threshold)
                panel_draw.line(
                    (track_x0 - 4, threshold_y, track_x1 + 4, threshold_y),
                    fill=(255, 196, 48),
                    width=3,
                )
            panel_draw.text(
                (
                    (gauge_w - panel_draw.textlength(value_label, font=gauge_font)) / 2,
                    h - max(18, h // 12),
                ),
                value_label,
                fill=(245, 245, 245),
                font=gauge_font,
            )
            rendered_panel = np.asarray(panel, dtype=frames.dtype)
            if len(_EVAL_GAUGE_CACHE) >= _EVAL_GAUGE_CACHE_MAX_SIZE:
                oldest_key = next(iter(_EVAL_GAUGE_CACHE))
                _EVAL_GAUGE_CACHE.pop(oldest_key)
            _EVAL_GAUGE_CACHE[cache_key] = rendered_panel
            panel_cache[percentage] = rendered_panel
        return np.stack([panel_cache[percentage] for percentage in percentages])

    gauge_frame_sets = [
        _gauge_frames(title, values, threshold, below_color, above_color)
        for title, values, threshold, below_color, above_color in gauge_specs
    ]
    visual_frames = (
        np.concatenate([camera_frames, *gauge_frame_sets], axis=2)
        if gauge_frame_sets
        else camera_frames
    )

    # top outcome bar
    top_h = max(18, h // 10)
    top = Image.new("RGB", (canvas_w, top_h), (34, 139, 34) if success else (178, 34, 34))
    draw = ImageDraw.Draw(top)
    label = "SUCCESS" if success else "FAIL"
    font = _font(max(10, int(top_h * 0.62)))
    draw.text(((canvas_w - draw.textlength(label, font=font)) / 2, top_h * 0.14), label,
              fill=(255, 255, 255), font=font)
    parts = [
        np.broadcast_to(
            np.asarray(top, dtype=frames.dtype), (t, top_h, canvas_w, 3)
        ),
        visual_frames,
    ]

    # Prepare the language bar now, but append it after the skill bar so the
    # bottom layout is always: current skill ID, then task instruction.
    language_banner = None
    if task_description:
        fs = max(10, int(h * 0.055))
        pfont = _font(fs)
        lines, cur = [], ""
        for word in str(task_description).split():
            trial = f"{cur} {word}".strip()
            if draw.textlength(trial, font=pfont) <= canvas_w - 8:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        line_h = fs + 4
        bot_h = 6 + line_h * len(lines)
        bot = Image.new("RGB", (canvas_w, bot_h), (20, 20, 20))
        bdraw = ImageDraw.Draw(bot)
        for i, ln in enumerate(lines):
            bdraw.text(((canvas_w - bdraw.textlength(ln, font=pfont)) / 2, 3 + i * line_h), ln,
                       fill=(240, 240, 240), font=pfont)
        language_banner = np.broadcast_to(
            np.asarray(bot, dtype=frames.dtype), (t, bot_h, canvas_w, 3)
        )

    # Dynamic current-skill bar. Render each unique ID only once, then reuse it
    # for all corresponding frames so this adds no per-frame PIL drawing work.
    if skill_ids is not None:
        normalized_skill_ids = np.asarray(skill_ids, dtype=np.int64).reshape(-1)
        if len(normalized_skill_ids) != t:
            raise ValueError(
                "skill_ids must contain exactly one ID per video frame: "
                f"got {len(normalized_skill_ids)} IDs for {t} frames."
            )
        skill_h = max(18, h // 12)
        skill_font = _font(max(10, int(skill_h * 0.58)))
        banner_cache: dict[int, np.ndarray] = {}
        for skill_id in np.unique(normalized_skill_ids):
            skill_id = int(skill_id)
            background = _skill_banner_color(skill_id)
            banner = Image.new("RGB", (canvas_w, skill_h), background)
            banner_draw = ImageDraw.Draw(banner)
            label = f"CURRENT SKILL ID: {skill_id}" if skill_id >= 0 else "CURRENT SKILL ID: UNKNOWN"
            luminance = 0.2126 * background[0] + 0.7152 * background[1] + 0.0722 * background[2]
            foreground = (15, 15, 15) if luminance >= 145 else (255, 255, 255)
            banner_draw.text(
                ((canvas_w - banner_draw.textlength(label, font=skill_font)) / 2, skill_h * 0.14),
                label,
                fill=foreground,
                font=skill_font,
            )
            banner_cache[skill_id] = np.asarray(banner, dtype=frames.dtype)
        parts.append(np.stack([banner_cache[int(skill_id)] for skill_id in normalized_skill_ids]))

    if (
        normalized_predicted_latents is not None
        or normalized_oracle_latents is not None
        or normalized_baseline_latents is not None
    ):
        latent_h = max(72, h // 3)
        latent_font = _font(max(9, int(latent_h * 0.14)))
        small_font = _font(max(8, int(latent_h * 0.12)))
        square_size = max(42, latent_h - 28)
        square_x0 = 10
        square_y0 = (latent_h - square_size) // 2
        square_x1 = square_x0 + square_size
        square_y1 = square_y0 + square_size
        predicted_color = (52, 152, 219)
        oracle_color = (255, 159, 67)
        panel_cache: dict[tuple, np.ndarray] = {}

        def _latent_key(values):
            if values is None or not np.isfinite(values).all():
                return None
            return tuple(round(float(value), 4) for value in values)

        def _point(values):
            clipped = np.clip(np.asarray(values, dtype=np.float32), -1.0, 1.0)
            x = square_x0 + round((float(clipped[0]) + 1.0) * square_size / 2.0)
            y = square_y1 - round((float(clipped[1]) + 1.0) * square_size / 2.0)
            return x, y

        panels = []
        for frame_index in range(t):
            predicted = (
                None
                if normalized_predicted_latents is None
                else normalized_predicted_latents[frame_index]
            )
            oracle = (
                None
                if normalized_oracle_latents is None
                else normalized_oracle_latents[frame_index]
            )
            baseline = (
                None
                if normalized_baseline_latents is None
                else normalized_baseline_latents[frame_index]
            )
            key = (
                _latent_key(predicted),
                _latent_key(oracle),
                _latent_key(baseline),
                canvas_w,
                latent_h,
            )
            if key not in panel_cache:
                panel = Image.new("RGB", (canvas_w, latent_h), (22, 24, 28))
                panel_draw = ImageDraw.Draw(panel)
                panel_draw.rectangle(
                    (square_x0, square_y0, square_x1, square_y1),
                    fill=(31, 35, 42),
                    outline=(210, 214, 220),
                    width=2,
                )
                center_x = (square_x0 + square_x1) // 2
                center_y = (square_y0 + square_y1) // 2
                panel_draw.line(
                    (center_x, square_y0, center_x, square_y1),
                    fill=(92, 98, 108),
                    width=1,
                )
                panel_draw.line(
                    (square_x0, center_y, square_x1, center_y),
                    fill=(92, 98, 108),
                    width=1,
                )
                text_x = square_x1 + 12
                panel_draw.text(
                    (text_x, 5),
                    "MODE LATENT  z in [-1, 1]^2",
                    fill=(235, 235, 235),
                    font=latent_font,
                )
                line_y = max(23, latent_h // 3)
                if oracle is not None and np.isfinite(oracle).all():
                    oracle_x, oracle_y = _point(oracle)
                    oracle_radius = max(6, square_size // 10)
                    panel_draw.ellipse(
                        (
                            oracle_x - oracle_radius,
                            oracle_y - oracle_radius,
                            oracle_x + oracle_radius,
                            oracle_y + oracle_radius,
                        ),
                        fill=oracle_color,
                        outline=(255, 235, 210),
                        width=2,
                    )
                    panel_draw.text(
                        (text_x, line_y),
                        f"ORACLE (GT action): ({oracle[0]:+.2f}, {oracle[1]:+.2f})",
                        fill=oracle_color,
                        font=small_font,
                    )
                    line_y += max(18, latent_h // 4)
                if predicted is not None and np.isfinite(predicted).all():
                    predicted_x, predicted_y = _point(predicted)
                    predicted_radius = max(4, square_size // 14)
                    panel_draw.ellipse(
                        (
                            predicted_x - predicted_radius,
                            predicted_y - predicted_radius,
                            predicted_x + predicted_radius,
                            predicted_y + predicted_radius,
                        ),
                        fill=predicted_color,
                        outline=(220, 242, 255),
                        width=2,
                    )
                    panel_draw.text(
                        (text_x, line_y),
                        f"PRED: ({predicted[0]:+.2f}, {predicted[1]:+.2f})",
                        fill=predicted_color,
                        font=small_font,
                    )
                elif baseline is not None and np.isfinite(baseline).all():
                    baseline_x, baseline_y = _point(baseline)
                    baseline_radius = max(4, square_size // 14)
                    panel_draw.ellipse(
                        (
                            baseline_x - baseline_radius,
                            baseline_y - baseline_radius,
                            baseline_x + baseline_radius,
                            baseline_y + baseline_radius,
                        ),
                        fill=predicted_color,
                        outline=(220, 242, 255),
                        width=2,
                    )
                    panel_draw.text(
                        (text_x, line_y),
                        f"RANDOM BASE: ({baseline[0]:+.2f}, {baseline[1]:+.2f})",
                        fill=predicted_color,
                        font=small_font,
                    )
                panel_cache[key] = np.asarray(panel, dtype=frames.dtype)
            panels.append(panel_cache[key])
        parts.append(np.stack(panels))
    if language_banner is not None:
        parts.append(language_banner)
    return np.concatenate(parts, axis=1)


def _raw_video_path(dataset_dir: Path, episodes_meta, episode_id: int, image_key: str) -> Path:
    row = episodes_meta[episodes_meta["episode_index"] == int(episode_id)].iloc[0]
    chunk_idx = int(row[f"videos/{image_key}/chunk_index"])
    file_idx = int(row[f"videos/{image_key}/file_index"])
    return dataset_dir / "videos" / image_key / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4"


def _read_video_frame(path: Path, frame_index: int) -> np.ndarray:
    try:
        import imageio.v2 as imageio

        reader = imageio.get_reader(str(path))
        try:
            return np.asarray(reader.get_data(max(0, int(frame_index))))[..., :3].astype(np.uint8)
        finally:
            reader.close()
    except Exception:
        from torchvision.io import read_video

        frames, _, _ = read_video(str(path), output_format="THWC", pts_unit="sec")
        if frames.numel() == 0:
            raise ValueError(f"No frames decoded from {path}")
        idx = max(0, min(int(frame_index), int(frames.shape[0]) - 1))
        return frames[idx].numpy().astype(np.uint8)[..., :3]


def _libero_task_descriptions(suite_name: str) -> dict[int, str]:
    try:
        from libero.libero import benchmark

        suite = benchmark.get_benchmark_dict()[suite_name]()
        return {int(i): str(task.language) for i, task in enumerate(suite.tasks)}
    except Exception as exc:
        logging.warning("Could not load LIBERO task descriptions for %s: %s", suite_name, exc)
        return {}


def _save_training_skill_examples(
    *,
    tokens: set[int],
    assets_dir: Path,
    skill_latents_path: str | None,
    raw_dataset_dir: str | None,
    image_key: str | None,
    n_samples: int,
    image_size: int = 112,
) -> dict[int, list[dict[str, str]]]:
    if n_samples <= 0 or not tokens or not skill_latents_path or not raw_dataset_dir or not image_key:
        return {}
    latents_path = Path(skill_latents_path)
    dataset_dir = Path(raw_dataset_dir)
    if not latents_path.exists() or not dataset_dir.exists():
        logging.warning(
            "Skipping FSQ training examples: missing skill_latents_path=%s or raw_dataset_dir=%s",
            latents_path,
            dataset_dir,
        )
        return {}

    data = np.load(str(latents_path), mmap_mode="r")
    required = {"tokens", "episode_id", "frame_start", "frame_end"}
    if not required.issubset(set(data.files)):
        logging.warning("Skipping FSQ examples because %s does not contain %s", latents_path, sorted(required))
        return {}

    meta = _load_raw_dataset_meta(dataset_dir)
    token_arr = np.asarray(data["tokens"])
    rng = np.random.default_rng(0)  # reproducible RANDOM sampling of examples per token
    out: dict[int, list[dict[str, str]]] = {}
    for token in sorted(tokens):
        matches = np.flatnonzero(token_arr == int(token))
        k = max(0, int(n_samples))
        if k and len(matches) > k:
            rows = np.sort(rng.choice(matches, size=k, replace=False))  # random subset, shown in order
        else:
            rows = matches[:k]
        examples = []
        for local_i, row in enumerate(rows):
            episode_id = int(np.asarray(data["episode_id"])[row])
            frame_start = int(np.asarray(data["frame_start"])[row])
            frame_end = max(frame_start, int(np.asarray(data["frame_end"])[row]) - 1)
            try:
                video = _raw_video_path(dataset_dir, meta, episode_id, image_key)
                start_img = _read_video_frame(video, frame_start)
                end_img = _read_video_frame(video, frame_end)
            except Exception as exc:
                logging.warning("Could not load FSQ example token=%s row=%s: %s", token, row, exc)
                continue
            start_name = _save_frame_png(start_img, assets_dir / f"token{token:04d}_ex{local_i:02d}_start.png", image_size)
            end_name = _save_frame_png(end_img, assets_dir / f"token{token:04d}_ex{local_i:02d}_end.png", image_size)
            examples.append(
                {
                    "start": start_name,
                    "end": end_name,
                    "episode_id": episode_id,
                    "frame_start": frame_start,
                    "frame_end": frame_end,
                }
            )
        out[int(token)] = examples
    return out


def _index_success_badge(valid_pcts: list) -> str:
    if not valid_pcts:
        return ""
    overall = sum(valid_pcts) / len(valid_pcts)
    n_ok = sum(1 for p in valid_pcts if p >= 50)
    pct_str = f"{overall:.0f}%"
    color = "#22c55e" if overall >= 50 else "#ef4444"
    return f'<div class="badge" style="background:{color}">{pct_str} Success Rate &nbsp;({n_ok} / {len(valid_pcts)} tasks)</div>'

def _index_card_badge(pc_success) -> str:
    if pc_success is None or (isinstance(pc_success, float) and pc_success != pc_success):
        return ""
    if pc_success >= 50:
        return '<span class="success">Success</span>'
    return '<span class="success" style="background:#fee2e2;color:#991b1b;">Fail</span>'

def _write_index_html(
    *,
    output_dir: Path,
    per_task_infos: list[dict],
    task_descriptions: dict[int, str],
    job_name: str = "",
) -> str:
    """Generate output_dir/index.html — matches the reference template, adds language prompt."""
    output_dir = Path(output_dir)
    sorted_tasks = sorted(per_task_infos, key=lambda x: (x.get("task_group", ""), x.get("task_id", 0)))

    def _task_pc(metrics: dict):
        pc = metrics.get("pc_success")
        if pc is None:
            s = metrics.get("successes", [])
            pc = sum(1 for x in s if x) / len(s) * 100 if s else None
        return float(pc) if pc is not None and not (isinstance(pc, float) and pc != pc) else None

    valid_pcts = [p for t in sorted_tasks if (p := _task_pc(t.get("metrics", {}))) is not None]
    badge_html = _index_success_badge(valid_pcts)

    suite_name = "LIBERO-90"
    if sorted_tasks:
        tg = str(sorted_tasks[0].get("task_group", ""))
        if tg:
            suite_name = tg.upper().replace("_", "-")

    cards_html = ""
    for task_info in sorted_tasks:
        task_id = int(task_info.get("task_id", 0))
        metrics = task_info.get("metrics", {})
        desc = task_descriptions.get(task_id, "")
        desc_esc = html.escape(desc)
        card_badge = _index_card_badge(_task_pc(metrics))

        video_tag = ""
        for vp in metrics.get("video_paths", [])[:1]:
            vp = Path(vp)
            try:
                rel = vp.relative_to(output_dir)
            except ValueError:
                rel = vp
            video_tag = f'<video controls playsinline preload="metadata" src="{rel}"></video>'

        skill_href = ""
        for hp in metrics.get("skill_html_paths", [])[:1]:
            hp = Path(hp)
            try:
                rel_h = hp.relative_to(output_dir)
            except ValueError:
                rel_h = hp
            skill_href = str(rel_h)

        prompt_html = f'<div class="card-prompt">{desc_esc}</div>' if desc_esc else ""
        footer_html = f'<div class="card-footer"><a href="{skill_href}">View Skill Trace</a></div>' if skill_href else ""

        cards_html += f"""    <div class="card">
      <div class="card-header">
        <span class="card-title">Task {task_id:02d}</span>
        {card_badge}
      </div>
      {video_tag}
      {prompt_html}
      {footer_html}
    </div>
"""

    index_path = output_dir / "index.html"
    index_path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SkillVLA FSQ Eval — {suite_name}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f0f2f5; color: #1a1d23; }}
    header {{ background: #1a1d23; color: #fff; padding: 24px 32px; }}
    header h1 {{ font-size: 20px; font-weight: 700; letter-spacing: -0.3px; }}
    header p {{ margin-top: 6px; font-size: 13px; color: #9aa3b0; font-family: monospace; word-break: break-all; }}
    .badge {{ display: inline-block; margin-top: 14px; color: #fff; font-size: 15px; font-weight: 700; padding: 5px 14px; border-radius: 20px; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 28px 20px; }}
    h2 {{ font-size: 16px; font-weight: 600; color: #4b5563; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }}
    .card {{ background: #fff; border: 1px solid #dde2ea; border-radius: 12px; overflow: hidden; }}
    .card-header {{ padding: 12px 16px; border-bottom: 1px solid #eef0f4; display: flex; justify-content: space-between; align-items: center; }}
    .card-title {{ font-weight: 700; font-size: 14px; }}
    .success {{ background: #dcfce7; color: #15803d; font-size: 12px; font-weight: 600; padding: 3px 9px; border-radius: 12px; }}
    video {{ width: 100%; display: block; background: #000; }}
    .card-prompt {{ padding: 10px 16px; font-size: 12px; color: #4b5563; line-height: 1.45; border-top: 1px solid #eef0f4; min-height: 52px; }}
    .card-footer {{ padding: 10px 16px; }}
    .card-footer a {{ display: block; text-align: center; background: #3b82f6; color: #fff; text-decoration: none; font-size: 13px; font-weight: 600; padding: 8px; border-radius: 8px; }}
    .card-footer a:hover {{ background: #2563eb; }}
    @media (max-width: 480px) {{ .grid {{ grid-template-columns: 1fr; }} header {{ padding: 18px 16px; }} }}
  </style>
</head>
<body>
<header>
  <h1>SkillVLA FSQ Eval — {suite_name}</h1>
  <p>{html.escape(job_name)}</p>
  {badge_html}
</header>
<main>
  <h2>Tasks</h2>
  <div class="grid">
{cards_html}  </div>
</main>
</body>
</html>
""",
        encoding="utf-8",
    )
    return str(index_path)


def _write_task_skill_html(
    *,
    task_group: str,
    task_id: int,
    task_description: str | None,
    records: list[dict],
    policy: PreTrainedPolicy,
    output_dir: Path,
    train_samples: int,
    skill_latents_path: str | None,
    raw_dataset_dir: str | None,
    image_key: str | None,
) -> str | None:
    if not records:
        return None

    from lerobot.utils.gripper_signal import GRIPPER_PLAYER_SCRIPT, gripper_player_html

    task_dir = output_dir / f"{task_group}_task{task_id:02d}"
    assets_dir = task_dir / "assets"
    task_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    levels = _skill_fsq_levels(policy)
    num_tokens = int(np.prod(levels))
    used_tokens: set[int] = set()
    episode_payloads = []

    for episode_record in records:
        episode_idx = int(episode_record.get("episode_index", 0))
        frames = np.asarray(episode_record.get("frames", []), dtype=np.uint8)
        trace = episode_record.get("trace", [])
        gt_trace = episode_record.get("gt_trace", [])  # [{token, length}] GT demo timing (oracle eval)
        skill_payloads = []
        for skill in trace:
            token = int(skill.get("codebook_token", -1))
            if token < 0 or token >= num_tokens:
                continue
            used_tokens.add(token)
            skill_idx = int(skill.get("skill_index", len(skill_payloads)))
            start_t = max(0, int(skill.get("episode_timestep", 0)))
            length = max(
                int(skill.get("length", 0) or 0),
                len(skill.get("expert_actions", [])),
                len(skill.get("decoder_actions", [])),
                1,
            )
            end_t = max(start_t, start_t + length)
            if len(frames) > 0:
                start_frame = frames[min(start_t, len(frames) - 1)]
                end_frame = frames[min(end_t, len(frames) - 1)]
            else:
                start_frame = np.zeros((144, 144, 3), dtype=np.uint8)
                end_frame = start_frame
            stem = f"ep{episode_idx:03d}_skill{skill_idx:03d}_token{token:04d}"
            start_name = _save_frame_png(start_frame, assets_dir / f"{stem}_start.png")
            end_name = _save_frame_png(end_frame, assets_dir / f"{stem}_end.png")
            graph_name = _plot_skill_progress(
                assets_dir / f"{stem}_progress.png",
                skill.get("end_probs", []),
                end_threshold=float(getattr(policy.config, "skill_end_threshold",
                                            getattr(policy.config, "skill_decoder_end_threshold", 0.5))),
            )
            skill_payloads.append(
                {
                    "skill_index": skill_idx,
                    "token": token,
                    "coord": _token_to_fsq_coord(token, levels),
                    "start": start_name,
                    "end": end_name,
                    "graph": graph_name,
                    "start_t": start_t,
                    "end_t": end_t,
                    "skill_length": length,
                    "source": str(skill.get("skill_source", "pred")),
                    "patch_flags_start": skill.get("patch_flags_start"),  # [is_red, is_green] per patch at skill start
                    "patch_flags_end": skill.get("patch_flags_end"),    # [is_red, is_green] per patch at skill end
                }
            )
        # GT-vs-terminator skill-transition timing comparison (oracle eval only; gt_trace present).
        timeline_graph = None
        if gt_trace:
            timeline_graph = _plot_skill_timeline_comparison(
                assets_dir / f"ep{episode_idx:03d}_timeline.png", gt_trace, skill_payloads
            )
        episode_payloads.append(
            {
                "episode_index": episode_idx,
                # Keep missing outcomes distinct from failures for older callers.
                "success": (
                    None
                    if episode_record.get("success") is None
                    else bool(episode_record["success"])
                ),
                "skills": skill_payloads,
                "gripper_signal": episode_record.get("gripper_signal"),
                "gripper_player": (
                    gripper_player_html(os.path.relpath(episode_record["video_path"], task_dir))
                    if episode_record.get("video_path") and episode_record.get("gripper_signal")
                    else None
                ),
                "timeline_graph": timeline_graph,
                "motion_plan_gallery": (
                    os.path.relpath(episode_record["motion_plan_gallery"], task_dir)
                    if episode_record.get("motion_plan_gallery") else None
                ),
                "motion_plan_title": ("Bspline proprio plan vs action chunk" if episode_record.get("motion_plan_kind") == "bspline"
                                      else "Full skill vs action chunk" if episode_record.get("motion_plan_kind") == "canonical"
                                      else "Independent 4H vs action chunk" if episode_record.get("motion_plan_kind") == "independent_window"
                                      else "4H vs action chunk"),
            }
        )

    examples_by_token = _save_training_skill_examples(
        tokens=used_tokens,
        assets_dir=assets_dir,
        skill_latents_path=skill_latents_path,
        raw_dataset_dir=raw_dataset_dir,
        image_key=image_key,
        n_samples=train_samples,
    )

    payload = {
        "task_group": task_group,
        "task_id": int(task_id),
        "task_description": task_description or "",
        "levels": levels,
        "chunk_size": int(getattr(policy.config, "chunk_size", 0)),
        "episodes": episode_payloads,
        "examples": examples_by_token,
    }
    data_json = json.dumps(payload)
    html_path = task_dir / "skill_trace.html"
    task_description_html = html.escape(task_description or "unknown")
    html_path.write_text(
        f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>SkillVLA FSQ Trace task {task_id}</title>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; background: #f5f6f8; color: #17202a; }}
    header {{ padding: 14px 18px; background: #ffffff; border-bottom: 1px solid #d8dee8; }}
    h1 {{ font-size: 18px; margin: 0; }}
    .prompt {{ margin-top: 8px; font-size: 14px; color: #344054; max-width: 1200px; line-height: 1.4; }}
    .prompt b {{ color: #17202a; }}
    .episode {{ margin: 16px; padding: 14px; background: white; border: 1px solid #d8dee8; border-radius: 8px; }}
    .episode-title {{ font-weight: 700; margin-bottom: 10px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .episode-result {{ font-size: 12px; padding: 4px 10px; border-radius: 999px; }}
    .result-success {{ background: #dcfce7; color: #166534; }}
    .result-failure {{ background: #fee2e2; color: #991b1b; }}
    .result-unknown {{ background: #e5e7eb; color: #4b5563; }}
    .episode-success {{ border-left: 5px solid #16a34a; }}
    .episode-failure {{ border-left: 5px solid #dc2626; }}
    .timeline {{ width: 100%; display: block; margin: 2px 0 14px; border: 1px solid #d8dee8; border-radius: 6px; }}
    .row {{ display: grid; grid-template-columns: 600px 1fr; gap: 16px; align-items: start; }}
    .cube-wrap {{ position: sticky; top: 12px; border: 1px solid #cfd7e5; border-radius: 8px; padding: 10px; background: #fbfcff; }}
    svg {{ width: 100%; height: 540px; display: block; }}
    .skill-card--short {{ background: #f0f2f5; border-color: #c8cdd6; opacity: 0.6; }}
    .skills {{ overflow-x: auto; display: flex; gap: 18px; padding-bottom: 10px; }}
    .skill-card {{ flex: 0 0 330px; border: 1px solid #ccd5e3; border-radius: 8px; padding: 8px; cursor: pointer; background: #ffffff; }}
    .skill-card.active {{ border-color: #d62728; box-shadow: 0 0 0 2px rgba(214,39,40,0.18); }}
    .skill-title {{ font-weight: 700; font-size: 13px; margin-bottom: 7px; }}
    .pair {{ display: flex; gap: 8px; }}
    .pair img {{ width: 144px; height: 144px; object-fit: cover; border: 1px solid #ccd5e3; }}
    .graph {{ margin-top: 8px; width: 100%; border: 1px solid #ccd5e3; }}
    .examples {{ margin-top: 14px; padding: 12px; background: #eef1f5; border: 1px solid #ccd5e3; border-radius: 8px; min-height: 138px; }}
    .examples h3 {{ margin: 0 0 10px; font-size: 14px; }}
    .example-strip {{ display: flex; gap: 18px; overflow-x: auto; }}
    .example {{ display: flex; gap: 6px; align-items: start; }}
    .example img {{ width: 112px; height: 112px; object-fit: cover; border: 1px solid #b8c2d1; }}
    .muted {{ color: #687386; font-size: 12px; }}
    .patch-grid-wrap {{ margin-top: 8px; }}
    .patch-grid-label {{ font-size: 11px; color: #687386; margin-bottom: 4px; }}
    .patch-grid {{ display: inline-grid; gap: 1px; border: 1px solid #ccd5e3; }}
    .patch-grid .p {{ width: 16px; height: 16px; }}
  </style>
</head>
<body>
<header>
  <h1>SkillVLA FSQ Trace: {html.escape(task_group)} / task {int(task_id)}</h1>
  <div class="prompt"><b>Language prompt:</b> {task_description_html}</div>
</header>
<div id="app"></div>
<script>
const DATA = {data_json};
const ASSET = "assets/";

function coordToToken(coord, levels) {{
  let token = 0, base = 1;
  for (let i = 0; i < coord.length; i++) {{ token += coord[i] * base; base *= levels[i]; }}
  return token;
}}

function project(c, levels) {{
  const lx=Math.max(1,levels[0]-1), ly=Math.max(1,levels[1]-1);
  const lz=levels.length>2 ? Math.max(1,levels[2]-1) : 1;
  const xn=(c[0]/lx-0.5)*2, yn=(c[1]/ly-0.5)*2;
  const zn=levels.length>2 ? (c[2]/lz-0.5)*2 : 0;
  const yaw=-0.63, pitch=0.46;
  const cyaw=Math.cos(yaw), syaw=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const xr=cyaw*xn-syaw*yn, yr=syaw*xn+cyaw*yn;
  const scale=140;
  return [300+xr*scale, 275+yr*scale*sp-zn*scale*cp, yr*cp+zn*sp];
}}

function renderCube(svg, selectedToken) {{
  const levels = DATA.levels;
  const maxToken = levels.reduce((a,b)=>a*b, 1);
  svg.innerHTML = "";
  const NS = "http://www.w3.org/2000/svg";
  const make = (name, attrs) => {{
    const el = document.createElementNS(NS, name);
    Object.entries(attrs).forEach(([k,v]) => el.setAttribute(k, v));
    svg.appendChild(el);
    return el;
  }};
  // inner grid lines
  for (let t = 0; t < maxToken; t++) {{
    const c = []; let base = 1;
    for (const L of levels) {{ c.push(Math.floor(t / base) % L); base *= L; }}
    for (let d = 0; d < Math.min(3, levels.length); d++) {{
      const n = c.slice(); n[d] += 1;
      if (n[d] < levels[d]) {{
        const [x1,y1] = project(c, levels), [x2,y2] = project(n, levels);
        make("line", {{x1, y1, x2, y2, stroke: "rgba(100,100,100,0.5)", "stroke-width": 1.5}});
      }}
    }}
  }}
  // outer box edges
  const BL = levels.map(l => l-1);
  const corners = [0,1,2,3,4,5,6,7].map(b => [BL[0]*(b&1), BL[1]*((b>>1)&1), (BL[2]||0)*((b>>2)&1)]);
  [[0,1],[0,2],[0,4],[1,3],[1,5],[2,3],[2,6],[3,7],[4,5],[4,6],[5,7],[6,7]].forEach(([a,b]) => {{
    const [x1,y1] = project(corners[a], levels), [x2,y2] = project(corners[b], levels);
    make("line", {{x1, y1, x2, y2, stroke: "rgba(50,50,50,0.75)", "stroke-width": 2.2}});
  }});
  // depth-sorted circles
  const pts = [];
  for (let t = 0; t < maxToken; t++) {{
    const c = []; let base = 1;
    for (const L of levels) {{ c.push(Math.floor(t / base) % L); base *= L; }}
    const p = project(c, levels);
    const used = DATA.episodes.some(ep => ep.skills.some(s => s.token === t));
    pts.push({{t, p, used}});
  }}
  pts.sort((a,b) => a.p[2] - b.p[2]);
  pts.forEach(({{t, p, used}}) => {{
    make("circle", {{
      cx: p[0], cy: p[1], r: t === selectedToken ? 9 : (used ? 5.5 : 3.8),
      fill: t === selectedToken ? "#d62728" : (used ? "#2f6f9f" : "#d7dde8"),
      stroke: t === selectedToken ? "#8b0000" : "#26384d",
      "stroke-width": t === selectedToken ? 2.0 : 0.9,
      "data-token": t
    }}).addEventListener("click", () => selectToken(t));
  }});
}}

function buildPatchGrid(flags, cols) {{
  return flags.map(([r, g]) => {{
    let color;
    if (r >= 0.5 && g >= 0.5) color = "#2196f3";
    else if (r >= 0.5)         color = "#e53935";
    else if (g >= 0.5)         color = "#43a047";
    else                       color = "#f0f2f5";
    return `<div class="p" style="background:${{color}}"></div>`;
  }}).join("");
}}

function renderPatchGrids(flagsStart, flagsEnd) {{
  if (!flagsStart && !flagsEnd) return "";
  const flags = flagsStart || flagsEnd;
  const cols = Math.round(Math.sqrt(flags.length));
  let html = `<div class="patch-grid-wrap"><div class="patch-grid-label">flag predictor patches (red=is_red · green=is_green · blue=both)</div><div style="display:flex;gap:8px;align-items:flex-start">`;
  if (flagsStart) html += `<div><div class="muted" style="margin-bottom:2px">start</div><div class="patch-grid" style="grid-template-columns:repeat(${{cols}},16px)">${{buildPatchGrid(flagsStart,cols)}}</div></div>`;
  if (flagsEnd)   html += `<div><div class="muted" style="margin-bottom:2px">end</div><div class="patch-grid" style="grid-template-columns:repeat(${{cols}},16px)">${{buildPatchGrid(flagsEnd,cols)}}</div></div>`;
  html += `</div></div>`;
  return html;
}}

function renderExamples(root, token) {{
  const examples = DATA.examples[String(token)] || DATA.examples[token] || [];
  root.innerHTML = `<h3>FSQ training samples for token #${{token}}</h3>`;
  if (!examples.length) {{
    root.innerHTML += `<div class="muted">No saved training examples for this token.</div>`;
    return;
  }}
  const strip = document.createElement("div");
  strip.className = "example-strip";
  for (const ex of examples) {{
    const box = document.createElement("div");
    box.className = "example";
    box.innerHTML = `<div><img src="${{ASSET + ex.start}}"><div class="muted">ep${{ex.episode_id}} f${{ex.frame_start}}</div></div>` +
                    `<div><img src="${{ASSET + ex.end}}"><div class="muted">f${{ex.frame_end}}</div></div>`;
    strip.appendChild(box);
  }}
  root.appendChild(strip);
}}

function selectToken(token) {{
  document.querySelectorAll(".skill-card").forEach(el => el.classList.toggle("active", Number(el.dataset.token) === token));
  document.querySelectorAll(".cube").forEach(svg => renderCube(svg, token));
  document.querySelectorAll(".examples").forEach(root => renderExamples(root, token));
}}

{GRIPPER_PLAYER_SCRIPT}
const app = document.getElementById("app");
for (const ep of DATA.episodes) {{
  const section = document.createElement("section");
  const outcome = ep.success === true ? "success" : (ep.success === false ? "failure" : "unknown");
  const outcomeLabel = {{success: "SUCCESS", failure: "FAILURE", unknown: "UNKNOWN"}}[outcome];
  section.className = `episode episode-${{outcome}}`;
  section.innerHTML = `<div class="episode-title"><span>Episode ${{ep.episode_index}}</span>` +
    `<span class="episode-result result-${{outcome}}" title="Full-task evaluation result; not an individual skill's termination">${{outcomeLabel}}</span></div>`;
  if (ep.motion_plan_gallery) {{
    section.innerHTML += `<p><a href="${{ep.motion_plan_gallery}}" target="_blank">${{ep.motion_plan_title}} — motion-plan images</a></p>`;
  }}
  if (ep.timeline_graph) {{
    section.innerHTML += `<img class="timeline" src="${{ASSET + ep.timeline_graph}}">`;
  }}
  if (ep.gripper_player) {{
    section.insertAdjacentHTML("beforeend", ep.gripper_player);
    attachGripperSignal(section.querySelector('.gripper-signal-player'), ep.gripper_signal);
  }}
  const row = document.createElement("div");
  row.className = "row";
  const cubeWrap = document.createElement("div");
  cubeWrap.className = "cube-wrap";
  cubeWrap.innerHTML = `<svg class="cube" viewBox="0 0 600 540"></svg>`;
  const skills = document.createElement("div");
  skills.className = "skills";
  for (const s of ep.skills) {{
    const card = document.createElement("div");
    card.className = "skill-card" + (DATA.chunk_size > 0 && s.skill_length < DATA.chunk_size ? " skill-card--short" : "");
    card.dataset.token = s.token;
    card.innerHTML = `<div class="skill-title">skill ${{s.skill_index + 1}} | token #${{s.token}} | [${{s.coord.join(", ")}}]</div>` +
      `<div class="muted">${{s.source}} · t=${{s.start_t}}→${{s.end_t}}</div>` +
      `<div class="pair"><img src="${{ASSET + s.start}}"><img src="${{ASSET + s.end}}"></div>` +
      renderPatchGrids(s.patch_flags_start, s.patch_flags_end) +
      `<img class="graph" src="${{ASSET + s.graph}}">`;
    if (ep.motion_plan_gallery) {{
      card.innerHTML += `<p><a href="${{ep.motion_plan_gallery}}#skill-${{s.skill_index}}" target="_blank">View this skill's ${{ep.motion_plan_title}} images</a></p>`;
    }}
    card.addEventListener("click", () => selectToken(s.token));
    skills.appendChild(card);
  }}
  row.appendChild(cubeWrap);
  row.appendChild(skills);
  const examples = document.createElement("div");
  examples.className = "examples";
  section.appendChild(row);
  section.appendChild(examples);
  app.appendChild(section);
  renderCube(cubeWrap.querySelector("svg"), ep.skills[0]?.token ?? -1);
}}
selectToken(DATA.episodes[0]?.skills[0]?.token ?? 0);
</script>
</body>
</html>
""",
        encoding="utf-8",
    )
    return str(html_path)


def _reset_paired_policy_rng(enabled: bool, episode_seed: int | None) -> int | None:
    """Reset process RNGs for one paired rollout batch and return the applied seed."""
    if not enabled:
        return None
    if episode_seed is None:
        raise ValueError("paired_policy_rng requires start_seed.")
    seed = int(episode_seed)
    set_seed(seed)
    return seed


def eval_policy(
    env: gym.vector.VectorEnv,
    policy: PreTrainedPolicy,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    env_postprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    n_episodes: int,
    max_episodes_rendered: int = 0,
    video_frame_stride: int = 1,
    video_fps: int | None = None,
    skill_videos: bool = False,
    presentation_videos: bool = False,
    raw_videos: bool = False,
    record_skill_transitions: bool = False,
    presentation_video_size: int = 768,
    presentation_tint_alpha: float = 0.20,
    videos_dir: Path | None = None,
    return_episode_data: bool = False,
    start_seed: int | None = None,
    paired_policy_rng: bool = False,
    forced_skill_token_sequences: list[list[int]] | None = None,
    reference_skill_token_sequences: list[list[int]] | None = None,
    collect_skill_html: bool = False,
    task_description: str | None = None,
    collect_goal_predicate_diagnostics: bool = False,
) -> dict:
    """
    Args:
        env: The batch of environments.
        policy: The policy.
        n_episodes: The number of episodes to evaluate.
        task_description: The task's language prompt — rendered into a bottom bar of every episode
            video (the top bar is colored green/red by that episode's success). Stage1 policies that
            expose a skill trace also get a second, dynamically colored bottom bar for the active skill.
        max_episodes_rendered: Maximum number of episodes to render into videos.
        skill_videos: Also save clean, presentation-style per-skill rollout clips
            under ``skill_videos/eval_episode_N/``. This does not change the ordinary video.
        presentation_videos: Also save a rollout-only presentation clip beside
            each ordinary episode video, under ``presentation/``.
        raw_videos: Also save unannotated native-size simulator frames at native
            FPS under ``raw/``, respecting max_episodes_rendered.
        record_skill_transitions: Save exact executed skill intervals and frame/time
            mappings for every episode under ``episode_metadata/``.
        videos_dir: Where to save rendered videos.
        return_episode_data: Whether to return episode data for online training. Incorporates the data into
            the "episodes" key of the returned dictionary.
        start_seed: The first seed to use for the first individual rollout. For all subsequent rollouts the
            seed is incremented by 1. If not provided, the environments are not manually seeded.
        paired_policy_rng: Reset Python/NumPy/Torch RNGs from the current episode seed before every
            rollout batch. This pairs stochastic policy sampling across models evaluated on the same
            episodes. Use sequential task evaluation because these RNGs are process-global.
    Returns:
        Dictionary with metrics and data regarding the rollouts.
    """
    if (max_episodes_rendered > 0 or record_skill_transitions) and not videos_dir:
        raise ValueError("Video/transition recording requires videos_dir.")

    # Opt-in recording policy. Capture all candidates before selecting failures;
    # inference, episode seeds, and success-rate aggregation are unchanged.
    failure_first_video_limit = os.environ.get("SBD_EVAL_FAILURE_FIRST_VIDEO_LIMIT")
    if failure_first_video_limit is not None and max_episodes_rendered > 0:
        failure_first_video_limit = int(failure_first_video_limit)
        if failure_first_video_limit < 0:
            raise ValueError("Failure-first video limit must be nonnegative")
        max_episodes_rendered = n_episodes
    else:
        failure_first_video_limit = None

    if not isinstance(policy, PreTrainedPolicy):
        exc = ValueError(
            f"Policy of type 'PreTrainedPolicy' is expected, but type '{type(policy)}' was provided."
        )
        try:
            from peft import PeftModel

            if not isinstance(policy, PeftModel):
                raise exc
        except ImportError:
            raise exc from None

    start = time.time()
    policy.eval()

    # Determine how many batched rollouts we need to get n_episodes. Note that if n_episodes is not evenly
    # divisible by env.num_envs we end up discarding some data in the last batch.
    n_batches = n_episodes // env.num_envs + int((n_episodes % env.num_envs) != 0)

    # Keep track of some metrics.
    sum_rewards = []
    max_rewards = []
    all_successes = []
    all_seeds = []
    skill_plot_paths = []
    skill_timeline_paths = []
    skill_token_records: list[dict] = []
    skill_html_records: list[dict] = []
    motion_plan_paths: list[str] = []
    predictor_diagnostics: list[dict] = []
    goal_predicate_episodes: list[dict] = []
    task0_intervention_episodes: list[dict] = []
    skill_video_paths: list[str] = []
    raw_video_paths: list[str] = []
    episode_metadata_paths: list[str] = []
    threads = []  # for video saving threads
    n_episodes_rendered = 0  # for saving the correct number of videos
    render_frame_index = 0
    video_frame_stride = max(1, int(video_frame_stride))

    # Callback for visualization.
    def render_frame(env: gym.vector.VectorEnv):
        # noqa: B023
        nonlocal render_frame_index
        all_frames = None
        if collect_skill_html or (raw_videos and n_episodes_rendered < max_episodes_rendered):
            if isinstance(env, gym.vector.SyncVectorEnv):
                all_frames = np.stack([sub_env.render() for sub_env in env.envs])
            elif isinstance(env, gym.vector.AsyncVectorEnv):
                all_frames = np.stack(env.call("render"))
            if collect_skill_html:
                ep_html_frames.append(all_frames)  # noqa: B023
            if raw_videos and n_episodes_rendered < max_episodes_rendered:
                ep_raw_frames.append(all_frames)  # noqa: B023

        if n_episodes_rendered >= max_episodes_rendered:
            render_frame_index += 1
            return
        if render_frame_index % video_frame_stride != 0:
            render_frame_index += 1
            return
        n_to_render_now = min(max_episodes_rendered - n_episodes_rendered, env.num_envs)
        if all_frames is not None:
            ep_frames.append(all_frames[:n_to_render_now])  # noqa: B023
        elif isinstance(env, gym.vector.SyncVectorEnv):
            ep_frames.append(np.stack([env.envs[i].render() for i in range(n_to_render_now)]))  # noqa: B023
        elif isinstance(env, gym.vector.AsyncVectorEnv):
            # Here we must render all frames and discard any we don't need.
            ep_frames.append(np.stack(env.call("render")[:n_to_render_now]))
        render_frame_index += 1

    if max_episodes_rendered > 0:
        video_paths: list[str] = []

    if return_episode_data:
        episode_data: dict | None = None

    # we dont want progress bar when we use slurm, since it clutters the logs
    progbar = trange(n_batches, desc="Stepping through eval batches", disable=inside_slurm())
    for batch_ix in progbar:
        # Cache frames for rendering videos. Each item will be (b, h, w, c), and the list indexes the rollout
        # step.
        if max_episodes_rendered > 0:
            ep_frames: list[np.ndarray] = []
        if collect_skill_html:
            ep_html_frames: list[np.ndarray] = []
        ep_raw_frames: list[np.ndarray] = []
        render_frame_index = 0

        capture_vsa_top = n_episodes_rendered < max_episodes_rendered
        set_capture_vsa_top = getattr(policy, "set_capture_vsa_top_inputs", None)
        if callable(set_capture_vsa_top):
            set_capture_vsa_top(capture_vsa_top)
        set_capture_fullskill = getattr(policy, "set_capture_fullskill_video", None)
        if callable(set_capture_fullskill):
            set_capture_fullskill(
                bool(getattr(policy, "fullskill_overlay", False)) and capture_vsa_top,
                max_batch_episodes=max(0, min(
                    max_episodes_rendered - n_episodes_rendered, env.num_envs,
                )),
            )

        if start_seed is None:
            seeds = None
        else:
            seeds = range(
                start_seed + (batch_ix * env.num_envs), start_seed + ((batch_ix + 1) * env.num_envs)
            )
        # Re-seed immediately before policy-side work. Corresponding models now
        # receive the same flow-noise / sampled-latent RNG stream for this
        # rollout batch, independently of previous episode lengths.
        _reset_paired_policy_rng(
            paired_policy_rng,
            None if seeds is None else int(seeds.start),
        )
        if forced_skill_token_sequences is not None:
            start = batch_ix * env.num_envs
            end = start + env.num_envs
            set_forced = getattr(policy, "set_forced_skill_token_sequences", None)
            if set_forced is None:
                raise ValueError("Policy does not support forced skill token sequences.")
            set_forced(forced_skill_token_sequences[start:end])
        if reference_skill_token_sequences is not None:
            start = batch_ix * env.num_envs
            end = start + env.num_envs
            set_reference = getattr(policy, "set_reference_skill_token_sequences", None)
            if set_reference is None:
                raise ValueError("Policy does not support reference skill token sequences.")
            set_reference(reference_skill_token_sequences[start:end])
        rollout_data = rollout(
            env=env,
            policy=policy,
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            seeds=list(seeds) if seeds else None,
            return_observations=return_episode_data,
            render_callback=render_frame if (max_episodes_rendered > 0 or collect_skill_html) else None,
            collect_goal_predicate_diagnostics=collect_goal_predicate_diagnostics,
        )
        get_predictor_diagnostics = getattr(
            policy, "get_predictor_diagnostics", None
        )
        batch_predictor_diagnostics = (
            get_predictor_diagnostics() or []
            if callable(get_predictor_diagnostics)
            else []
        )
        vsa_top_input_frames = None
        vsa_wrist_input_frames = None
        get_vsa_top_inputs = getattr(policy, "get_vsa_top_input_frames", None)
        if capture_vsa_top and callable(get_vsa_top_inputs):
            vsa_top_input_frames = get_vsa_top_inputs()
        get_vsa_wrist_inputs = getattr(
            policy, "get_vsa_wrist_input_frames", None
        )
        if capture_vsa_top and callable(get_vsa_wrist_inputs):
            vsa_wrist_input_frames = get_vsa_wrist_inputs()
        trace = []
        gt_timeline: dict[int, list[dict]] = {}
        progress_threshold = None
        end_threshold = None
        if (
            max_episodes_rendered > 0
            or collect_skill_html
            or collect_goal_predicate_diagnostics
            or record_skill_transitions
        ):
            get_skill_trace = getattr(policy, "get_skill_trace", None)
            if callable(get_skill_trace):
                trace = get_skill_trace() or []
            get_gt_timeline = getattr(policy, "get_gt_timeline", None)
            if callable(get_gt_timeline):
                gt_timeline = get_gt_timeline() or {}
            get_progress_threshold = getattr(policy, "get_progress_threshold", None)
            if callable(get_progress_threshold):
                configured_progress_threshold = get_progress_threshold()
                if configured_progress_threshold is not None:
                    progress_threshold = float(configured_progress_threshold)
            get_end_threshold = getattr(policy, "get_end_threshold", None)
            if callable(get_end_threshold):
                end_threshold = float(get_end_threshold())

        # Figure out where in each rollout sequence the first done condition was encountered (results after
        # this won't be included).
        n_steps = rollout_data["done"].shape[1]
        # Note: this relies on a property of argmax: that it returns the first occurrence as a tiebreaker.
        done_indices = torch.argmax(rollout_data["done"].to(int), dim=1)
        gripper_signals = {}
        if getattr(policy, "gripper_signal_enabled", False):
            from lerobot.utils.gripper_signal import gripper_signal

            sim_fps = float(env.unwrapped.metadata["render_fps"])
            encoded_fps = float(video_fps or max(1, int(sim_fps) // video_frame_stride))
            for local_i, done_index in enumerate(done_indices.flatten().tolist()):
                gripper_signals[local_i] = gripper_signal(
                    rollout_data[ACTION][local_i, :int(done_index) + 1].cpu().numpy(),
                    sim_fps=sim_fps, video_fps=encoded_fps, frame_stride=video_frame_stride,
                    chunks=[
                        {"start_step": chunk["start_step"],
                         "values": chunk["actions"][local_i, :, 6].tolist()}
                        for chunk in rollout_data.get("gripper_action_chunks", [])
                        if chunk["start_step"] <= int(done_index)
                    ],
                )
        # Make a mask with shape (batch, n_steps) to mask out rollout data after the first done
        # (batch-element-wise). Note the `done_indices + 1` to make sure to keep the data from the done step.
        mask = (torch.arange(n_steps) <= einops.repeat(done_indices + 1, "b -> b s", s=n_steps)).int()
        # Extend metrics.
        batch_sum_rewards = einops.reduce((rollout_data["reward"] * mask), "b n -> b", "sum")
        sum_rewards.extend(batch_sum_rewards.tolist())
        batch_max_rewards = einops.reduce((rollout_data["reward"] * mask), "b n -> b", "max")
        max_rewards.extend(batch_max_rewards.tolist())
        batch_successes = einops.reduce((rollout_data["success"] * mask), "b n -> b", "any")
        all_successes.extend(batch_successes.tolist())
        from lerobot.utils.eval_progress import record_task
        record_task(videos_dir, all_successes[:n_episodes], n_episodes)
        task0_intervention = getattr(policy, "task0_intervention", None)
        if task0_intervention is not None:
            task0_intervention_episodes.append({**task0_intervention.report(),
                                               "episode_index": batch_ix,
                                               "success": bool(batch_successes[0]),
                                               "episode_steps": int(done_indices[0]) + 1})
        batch_goal_diagnostics = rollout_data.get("goal_predicate_diagnostics")
        if isinstance(batch_goal_diagnostics, dict):
            initial_snapshots = batch_goal_diagnostics.get("initial", [])
            step_snapshots = batch_goal_diagnostics.get("steps", [])
            for local_index, done_index in enumerate(
                done_indices.flatten().tolist()
            ):
                episode_index = batch_ix * env.num_envs + local_index
                if episode_index >= n_episodes or local_index >= len(initial_snapshots):
                    continue
                local_steps = [
                    snapshots[local_index]
                    for snapshots in step_snapshots[: int(done_index) + 1]
                    if local_index < len(snapshots)
                ]
                summary = _summarize_goal_predicate_episode(
                    initial_snapshots[local_index],
                    local_steps,
                    runtime_trace=[
                        record
                        for record in trace
                        if int(record.get("batch_index", 0)) == local_index
                    ],
                    gt_trace=gt_timeline.get(local_index, []),
                )
                summary.update(
                    {
                        "episode_ix": int(episode_index),
                        "seed": (
                            None
                            if seeds is None
                            else int(seeds[local_index])
                        ),
                        "success": bool(batch_successes[local_index]),
                    }
                )
                goal_predicate_episodes.append(summary)
        if seeds:
            all_seeds.extend(seeds)
        else:
            all_seeds.append(None)
        for diagnostic in batch_predictor_diagnostics:
            local_index = int(diagnostic.get("batch_index", 0))
            episode_index = batch_ix * env.num_envs + local_index
            if episode_index >= n_episodes:
                continue
            saved = dict(diagnostic)
            saved["episode_ix"] = episode_index
            saved["seed"] = (
                None if seeds is None else int(seeds[local_index])
            )
            saved["success"] = bool(batch_successes[local_index])
            predictor_diagnostics.append(saved)

        # Preserve native render frames before any overlays/resizing are applied.
        # Every episode gets timing metadata, even when video.max_per_task limits capture.
        if raw_videos or record_skill_transitions or gripper_signals:
            from lerobot.utils.eval_edit_metadata import episode_edit_metadata, write_simulator_video

            sim_fps = float(env.unwrapped.metadata["render_fps"])
            encoded_fps = float(video_fps or max(1, int(sim_fps) // video_frame_stride))
            for local_i, done_index in enumerate(done_indices.flatten().tolist()):
                episode_index = batch_ix * env.num_envs + local_i
                if episode_index >= n_episodes:
                    continue
                episode_steps = int(done_index) + 1
                raw_video = None
                if raw_videos and episode_index < max_episodes_rendered:
                    raw_frames = np.stack([frame[local_i] for frame in ep_raw_frames[:episode_steps]])
                    if len(raw_frames) != episode_steps:
                        raise RuntimeError("Incomplete native simulator recording")
                    raw_path = videos_dir / "raw" / f"eval_episode_{episode_index}.mp4"
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary_video = raw_path.with_name(f".{raw_path.stem}.tmp.mp4")
                    try:
                        write_simulator_video(str(temporary_video), raw_frames, sim_fps)
                        temporary_video.replace(raw_path)
                    finally:
                        temporary_video.unlink(missing_ok=True)
                    raw_video_paths.append(str(raw_path))
                    raw_video = {"path": f"raw/{raw_path.name}", "fps": sim_fps,
                                 "frame_stride": 1, "frame_count": len(raw_frames),
                                 "width": int(raw_frames.shape[2]), "height": int(raw_frames.shape[1]),
                                 "overlays": False}
                    del raw_frames
                if record_skill_transitions or gripper_signals:
                    metadata = episode_edit_metadata(
                        trace, batch_index=local_i, episode_index=episode_index,
                        episode_steps=episode_steps, sim_fps=sim_fps,
                        success=bool(batch_successes[local_i]),
                        seed=None if seeds is None else int(seeds[local_i]),
                        task_description=task_description,
                        video_frame_stride=video_frame_stride, video_fps=encoded_fps,
                        raw_video=raw_video,
                        annotated_video=(f"eval_episode_{episode_index}.mp4"
                                         if episode_index < max_episodes_rendered else None),
                    )
                    if local_i in gripper_signals:
                        metadata["gripper_signal"] = gripper_signals[local_i]
                    metadata_path = videos_dir / "episode_metadata" / f"eval_episode_{episode_index}.json"
                    metadata_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary_metadata = metadata_path.with_suffix(".tmp")
                    temporary_metadata.write_text(json.dumps(metadata, indent=2))
                    temporary_metadata.replace(metadata_path)
                    episode_metadata_paths.append(str(metadata_path))

        # FIXME: episode_data is either None or it doesn't exist
        if return_episode_data:
            this_episode_data = _compile_episode_data(
                rollout_data,
                done_indices,
                start_episode_index=batch_ix * env.num_envs,
                start_data_index=(0 if episode_data is None else (episode_data["index"][-1].item() + 1)),
                fps=env.unwrapped.metadata["render_fps"],
            )
            if episode_data is None:
                episode_data = this_episode_data
            else:
                # Some sanity checks to make sure we are correctly compiling the data.
                assert episode_data["episode_index"][-1] + 1 == this_episode_data["episode_index"][0]
                assert episode_data["index"][-1] + 1 == this_episode_data["index"][0]
                # Concatenate the episode data.
                episode_data = {k: torch.cat([episode_data[k], this_episode_data[k]]) for k in episode_data}

        # Maybe render video for visualization.
        if max_episodes_rendered > 0 and len(ep_frames) > 0:
            batch_stacked_frames = np.stack(ep_frames, axis=1)  # (b, t, *)
            episode_results = zip(
                batch_stacked_frames,
                done_indices.flatten().tolist(),
                batch_successes.flatten().tolist(),
                strict=False,
            )
            for local_i, (stacked_frames, done_index, ep_success) in enumerate(episode_results):
                if n_episodes_rendered >= max_episodes_rendered:
                    break

                videos_dir.mkdir(parents=True, exist_ok=True)
                video_path = videos_dir / f"eval_episode_{n_episodes_rendered}.mp4"
                video_paths.append(str(video_path))
                episode_frames = stacked_frames[
                    : done_index // video_frame_stride + 1
                ]  # exclude auto-reset frame
                skill_ids = _skill_ids_from_trace(
                    trace,
                    batch_index=local_i,
                    n_video_frames=len(episode_frames),
                    video_frame_stride=video_frame_stride,
                )
                progress_values = (
                    _progress_values_from_trace(
                        trace,
                        batch_index=local_i,
                        n_video_frames=len(episode_frames),
                        video_frame_stride=video_frame_stride,
                    )
                    if progress_threshold is not None
                    else None
                )
                termination_values = (
                    _termination_values_from_trace(
                        trace,
                        batch_index=local_i,
                        n_video_frames=len(episode_frames),
                        video_frame_stride=video_frame_stride,
                        end_threshold=end_threshold,
                    )
                    if end_threshold is not None
                    else None
                )
                predicted_latents = _latent_values_from_trace(
                    trace,
                    field="predicted_latent",
                    batch_index=local_i,
                    n_video_frames=len(episode_frames),
                    video_frame_stride=video_frame_stride,
                )
                oracle_latents = _latent_values_from_trace(
                    trace,
                    field="oracle_latent",
                    batch_index=local_i,
                    n_video_frames=len(episode_frames),
                    video_frame_stride=video_frame_stride,
                )
                baseline_latents = _latent_values_from_trace(
                    trace,
                    field="baseline_latent",
                    batch_index=local_i,
                    n_video_frames=len(episode_frames),
                    video_frame_stride=video_frame_stride,
                )
                vsa_top_frames = None
                vsa_wrist_frames = None
                if (
                    vsa_top_input_frames is not None
                    and local_i < vsa_top_input_frames.shape[0]
                ):
                    step_indices = np.arange(len(episode_frames)) * video_frame_stride
                    step_indices = np.minimum(
                        step_indices,
                        max(0, vsa_top_input_frames.shape[1] - 1),
                    )
                    vsa_top_frames = vsa_top_input_frames[local_i, step_indices]
                if (
                    vsa_wrist_input_frames is not None
                    and local_i < vsa_wrist_input_frames.shape[0]
                ):
                    step_indices = np.arange(len(episode_frames)) * video_frame_stride
                    step_indices = np.minimum(
                        step_indices,
                        max(0, vsa_wrist_input_frames.shape[1] - 1),
                    )
                    vsa_wrist_frames = vsa_wrist_input_frames[
                        local_i, step_indices
                    ]
                rollout_goal_pixels, wrist_goal_pixels = _goal_overlay_pixels(
                    policy,
                    env,
                    batch_index=local_i,
                    n_video_frames=len(episode_frames),
                    video_frame_stride=video_frame_stride,
                    height=int(episode_frames.shape[1]),
                    width=int(episode_frames.shape[2]),
                )
                uses_vsa_top_view = getattr(policy, "uses_vsa_top_view", None)
                top_goal_pixels = (
                    rollout_goal_pixels
                    if not callable(uses_vsa_top_view) or uses_vsa_top_view()
                    else None
                )
                expert_xyz_values, input_uv_values = _video_goal_values(
                    policy, batch_index=local_i, n_video_frames=len(episode_frames),
                    video_frame_stride=video_frame_stride,
                )
                xyz_source = getattr(policy, "expert_xyz_source", "native")
                fullskill_start_pixels, fullskill_replan_pixels = _fullskill_overlay_pixels(
                    policy, env, batch_index=local_i, n_video_frames=len(episode_frames),
                    video_frame_stride=video_frame_stride,
                    height=int(episode_frames.shape[1]), width=int(episode_frames.shape[2]),
                )
                fullskill_gripper_open_fraction = None
                if fullskill_start_pixels is not None:
                    from goal_overlay import fullskill_gripper_from_trace

                    fullskill_gripper_open_fraction = fullskill_gripper_from_trace(
                        trace, batch_index=local_i, n_video_frames=len(episode_frames),
                        video_frame_stride=video_frame_stride,
                        gripper_reference=getattr(policy, "fullskill_gripper_reference", None),
                    )
                expert_xyz_label = (
                    "Pred XYZ" if xyz_source == "predicted" or getattr(
                        policy.config, "uses_predicted_expert_xyz", False
                    ) else "GT XYZ" if xyz_source == "gt" else "Goal XYZ"
                )
                bottleneck_overlays = _bottleneck_overlay_pixels(
                    policy, env, batch_index=local_i, n_video_frames=len(episode_frames),
                    video_frame_stride=video_frame_stride,
                    height=int(episode_frames.shape[1]), width=int(episode_frames.shape[2]),
                )
                clip = _annotate_eval_video(
                    episode_frames,
                    bool(ep_success),
                    task_description,
                    skill_ids,
                    progress_values,
                    progress_threshold,
                    termination_values,
                    end_threshold,
                    predicted_latents,
                    oracle_latents,
                    baseline_latents,
                    vsa_top_frames=vsa_top_frames,
                    vsa_wrist_frames=vsa_wrist_frames,
                    rollout_goal_pixels=rollout_goal_pixels,
                    top_goal_pixels=top_goal_pixels,
                    wrist_goal_pixels=wrist_goal_pixels,
                    expert_xyz_values=expert_xyz_values,
                    input_uv_values=input_uv_values,
                    expert_xyz_label=expert_xyz_label,
                    top_uv_enabled=not callable(uses_vsa_top_view) or uses_vsa_top_view(),
                    top_label=("TOP REFERENCE (before center crop)" if getattr(policy.config, "vsa_top_crop_enabled", False) else "VSA TOP INPUT"),
                    input_uv_label=("UV (original frame)" if getattr(policy.config, "vsa_top_crop_enabled", False) else "Input UV"),
                    fullskill_start_pixels=fullskill_start_pixels,
                    fullskill_replan_pixels=fullskill_replan_pixels,
                    fullskill_gripper_open_fraction=fullskill_gripper_open_fraction,
                    fullskill_gripper_calibrated=getattr(policy, "fullskill_gripper_reference", None) is not None,
                    fullskill_gripper_action=bool(getattr(policy.config, "bspline_gripper_action", False)),
                    bottleneck_overlays=bottleneck_overlays,
                )
                thread = threading.Thread(
                    target=write_video,
                    args=(
                        str(video_path),
                        clip,
                        int(video_fps or max(1, env.unwrapped.metadata["render_fps"] // video_frame_stride)),
                    ),
                )
                thread.start()
                threads.append(thread)
                presentation_clip = None
                if (skill_videos or presentation_videos) and skill_ids is not None:
                    # Render directly from raw simulator frames so these clips
                    # contain no goal marker, outcome/terminator bars, VSA
                    # panels, camera badge, or latent diagnostics.
                    presentation_clip = _make_presentation_eval_video(
                        episode_frames,
                        task_description,
                        skill_ids,
                        output_size=presentation_video_size,
                        tint_alpha=presentation_tint_alpha,
                    )
                if skill_videos:
                    skill_segments = _skill_video_segments_from_trace(
                        trace,
                        batch_index=local_i,
                        n_video_frames=len(episode_frames),
                        video_frame_stride=video_frame_stride,
                    )
                    if presentation_clip is None or not skill_segments:
                        logging.warning(
                            "Skipping per-skill clips for %s: policy exposed no visible skill trace.",
                            video_path,
                        )
                    else:
                        skill_video_dir = videos_dir / "skill_videos" / video_path.stem
                        skill_video_dir.mkdir(parents=True, exist_ok=True)
                        episode_skill_clips: list[tuple[str, np.ndarray]] = []
                        for occurrence, (skill_index, token, start_frame, stop_frame) in enumerate(
                            skill_segments
                        ):
                            skill_video_path = skill_video_dir / (
                                f"occurrence_{occurrence:02d}_skill_{skill_index:02d}"
                                f"_token_{token:02d}.mp4"
                            )
                            skill_video_paths.append(str(skill_video_path))
                            episode_skill_clips.append(
                                (
                                    str(skill_video_path),
                                    presentation_clip[start_frame:stop_frame],
                                )
                            )
                        skill_video_thread = threading.Thread(
                            target=_write_skill_video_clips,
                            args=(
                                episode_skill_clips,
                                int(
                                    video_fps
                                    or max(
                                        1,
                                        env.unwrapped.metadata["render_fps"]
                                        // video_frame_stride,
                                    )
                                ),
                            ),
                        )
                        skill_video_thread.start()
                        threads.append(skill_video_thread)
                if presentation_videos:
                    if presentation_clip is None:
                        logging.warning(
                            "Skipping presentation video %s: policy exposed no skill trace.",
                            video_path,
                        )
                    else:
                        presentation_dir = videos_dir / "presentation"
                        presentation_dir.mkdir(parents=True, exist_ok=True)
                        presentation_path = presentation_dir / video_path.name
                        presentation_thread = threading.Thread(
                            target=write_video,
                            args=(
                                str(presentation_path),
                                presentation_clip,
                                int(
                                    video_fps
                                    or max(
                                        1,
                                        env.unwrapped.metadata["render_fps"]
                                        // video_frame_stride,
                                    )
                                ),
                            ),
                        )
                        presentation_thread.start()
                        threads.append(presentation_thread)
                n_episodes_rendered += 1

        if collect_skill_html and len(ep_html_frames) > 0:
            batch_html_frames = np.stack(ep_html_frames, axis=1)  # (b, t, h, w, c)
            by_batch: dict[int, list[dict]] = defaultdict(list)
            for record in trace:
                by_batch[int(record.get("batch_index", 0))].append(record)
            for local_i, done_index in enumerate(done_indices.flatten().tolist()):
                episode_index = batch_ix * env.num_envs + local_i
                if episode_index >= n_episodes or local_i >= batch_html_frames.shape[0]:
                    continue
                max_frame = min(int(done_index) + 1, batch_html_frames.shape[1])
                skill_html_records.append(
                    {
                        "episode_index": episode_index,
                        # Match the official episode SR aggregation, including a
                        # success reached before the final recorded frame.
                        "success": bool(batch_successes[local_i]),
                        "frames": batch_html_frames[local_i, :max_frame].copy(),
                        "trace": by_batch.get(local_i, []),
                        "gt_trace": gt_timeline.get(local_i, []),
                        "gripper_signal": gripper_signals.get(local_i),
                        "video_path": (
                            str(videos_dir / f"eval_episode_{episode_index}.mp4")
                            if episode_index < max_episodes_rendered else None
                        ),
                    }
                )

        if getattr(policy, "capture_motion_plans", False):
            from lerobot.utils.motion_plan_visualization import write_motion_plan_gallery

            if videos_dir is None:
                raise ValueError("Motion-plan images require a videos_dir output path.")
            for local_i, done_index in enumerate(done_indices.flatten().tolist()):
                episode_index = batch_ix * env.num_envs + local_i
                if episode_index >= n_episodes:
                    continue
                records = [record for record in rollout_data.get("motion_plan_records", [])
                           if record["batch_index"] == local_i and record["episode_step"] <= done_index]
                if not records:
                    raise RuntimeError("Motion-plan capture enabled but no executed replan was recorded.")
                motion_plan_paths.append(write_motion_plan_gallery(
                    records, videos_dir / "motion_plans" / f"episode_{episode_index:03d}",
                    samples_per_skill=policy.motion_plan_samples_per_skill,
                    success=bool(batch_successes[local_i]),
                ))
                for html_record in skill_html_records:
                    if html_record["episode_index"] == episode_index:
                        html_record["motion_plan_gallery"] = motion_plan_paths[-1]
                        html_record["motion_plan_kind"] = records[0].get("kind", "window")

        progbar.set_postfix(
            {"running_success_rate": f"{np.mean(all_successes[:n_episodes]).item() * 100:.1f}%"}
        )

    # Wait till all video rendering threads are done.
    for thread in threads:
        thread.join()

    if failure_first_video_limit is not None:
        from lerobot.utils.eval_video_selection import episode_index, retain_failure_first_videos

        kept = retain_failure_first_videos(
            videos_dir, all_successes[:n_episodes], failure_first_video_limit
        )
        video_paths = [path for path in video_paths if episode_index(path) in kept]
        raw_video_paths = [path for path in raw_video_paths if episode_index(path) in kept]
        skill_video_paths = [path for path in skill_video_paths if Path(path).is_file()]
        for record in skill_html_records:
            if record["episode_index"] not in kept:
                record["video_path"] = None

    # Compile eval info.
    info = {
        "per_episode": [
            {
                "episode_ix": i,
                "sum_reward": sum_reward,
                "max_reward": max_reward,
                "success": success,
                "seed": seed,
            }
            for i, (sum_reward, max_reward, success, seed) in enumerate(
                zip(
                    sum_rewards[:n_episodes],
                    max_rewards[:n_episodes],
                    all_successes[:n_episodes],
                    all_seeds[:n_episodes],
                    strict=True,
                )
            )
        ],
        "aggregated": {
            "avg_sum_reward": float(np.nanmean(sum_rewards[:n_episodes])),
            "avg_max_reward": float(np.nanmean(max_rewards[:n_episodes])),
            "pc_success": float(np.nanmean(all_successes[:n_episodes]) * 100),
            "eval_s": time.time() - start,
            "eval_ep_s": (time.time() - start) / n_episodes,
        },
    }

    if return_episode_data:
        info["episodes"] = episode_data

    if max_episodes_rendered > 0:
        info["video_paths"] = video_paths
        info["skill_video_paths"] = skill_video_paths
    info["raw_video_paths"] = raw_video_paths
    info["episode_metadata_paths"] = episode_metadata_paths
    info["skill_plot_paths"] = skill_plot_paths
    info["skill_timeline_paths"] = skill_timeline_paths
    info["skill_token_records"] = skill_token_records
    info["skill_html_records"] = skill_html_records
    info["motion_plan_paths"] = motion_plan_paths
    info["predictor_diagnostics"] = predictor_diagnostics
    info["goal_predicate_episodes"] = goal_predicate_episodes
    info["partial_success"] = _aggregate_goal_predicate_episodes(
        goal_predicate_episodes
    )
    if task0_intervention_episodes:
        from lerobot.utils.task0_intervention import summarize_interventions
        info["task0_intervention_episodes"] = task0_intervention_episodes
        info["task0_intervention_summary"] = summarize_interventions(task0_intervention_episodes)

    return info


def _compile_episode_data(
    rollout_data: dict, done_indices: Tensor, start_episode_index: int, start_data_index: int, fps: float
) -> dict:
    """Convenience function for `eval_policy(return_episode_data=True)`

    Compiles all the rollout data into a Hugging Face dataset.

    Similar logic is implemented when datasets are pushed to hub (see: `push_to_hub`).
    """
    ep_dicts = []
    total_frames = 0
    for ep_ix in range(rollout_data[ACTION].shape[0]):
        # + 2 to include the first done frame and the last observation frame.
        num_frames = done_indices[ep_ix].item() + 2
        total_frames += num_frames

        # Here we do `num_frames - 1` as we don't want to include the last observation frame just yet.
        ep_dict = {
            ACTION: rollout_data[ACTION][ep_ix, : num_frames - 1],
            "episode_index": torch.tensor([start_episode_index + ep_ix] * (num_frames - 1)),
            "frame_index": torch.arange(0, num_frames - 1, 1),
            "timestamp": torch.arange(0, num_frames - 1, 1) / fps,
            DONE: rollout_data["done"][ep_ix, : num_frames - 1],
            "next.success": rollout_data["success"][ep_ix, : num_frames - 1],
            REWARD: rollout_data["reward"][ep_ix, : num_frames - 1].type(torch.float32),
        }

        # For the last observation frame, all other keys will just be copy padded.
        for k in ep_dict:
            ep_dict[k] = torch.cat([ep_dict[k], ep_dict[k][-1:]])

        for key in rollout_data[OBS_STR]:
            ep_dict[key] = rollout_data[OBS_STR][key][ep_ix, :num_frames]

        ep_dicts.append(ep_dict)

    data_dict = {}
    for key in ep_dicts[0]:
        data_dict[key] = torch.cat([x[key] for x in ep_dicts])

    data_dict["index"] = torch.arange(start_data_index, start_data_index + total_frames, 1)

    return data_dict


def _skill_token_table(policy: PreTrainedPolicy) -> torch.Tensor | None:
    """FSQ codebook table for the similarity metrics: every flat code's grid coordinate z_q
    (little-endian strides, z_q = level_id - half — the codebook's own geometry, the same
    representation the policies' skill_proj conditioning consumes)."""
    levels = _skill_fsq_levels(policy)
    n_tokens = int(np.prod(levels))
    if n_tokens <= 1:
        return None
    half = torch.tensor([(lv - 1) / 2.0 for lv in levels], dtype=torch.float32)
    coords = torch.tensor(
        [_token_to_fsq_coord(t, levels) for t in range(n_tokens)], dtype=torch.float32
    )
    return coords - half[None, :]


def _save_skill_trace_plots(
    policy: PreTrainedPolicy, output_dir: Path, episode_index: int, episode_steps: int | None = None
) -> tuple[list[str], list[str], list[dict]]:
    get_skill_trace = getattr(policy, "get_skill_trace", None)
    if get_skill_trace is None:
        return [], [], []

    trace = get_skill_trace()
    if not trace:
        return [], [], []

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logging.warning(f"Could not save SkillVLA skill plots because matplotlib failed to import: {exc}")
        return [], [], []

    def _merge_action_chunks(chunks: list[dict], length: int, dim: int) -> np.ndarray | None:
        if not chunks:
            return None

        merged = np.full((length, dim), np.nan, dtype=np.float32)
        for chunk in chunks:
            start = int(chunk.get("start", 0))
            actions = np.asarray(chunk.get("actions", []), dtype=np.float32)
            if actions.ndim != 2 or start >= length:
                continue
            end = min(start + actions.shape[0], length)
            if end <= start:
                continue
            merged[start:end, : min(dim, actions.shape[1])] = actions[: end - start, :dim]

        if np.isnan(merged).all():
            return None
        return merged

    def _codebook_similarity(pred_token, label_token) -> dict[str, float | int]:
        default = {
            "codebook_cosine": np.nan,
            "codebook_l2": np.nan,
            "codebook_label_neighbor_rank": -1,
        }
        if pred_token is None or label_token is None:
            return default
        codebook = _skill_token_table(policy)
        if codebook is None or codebook.numel() == 0:
            return default
        pred = int(pred_token)
        label = int(label_token)
        if pred < 0 or label < 0 or pred >= codebook.shape[0] or label >= codebook.shape[0]:
            return default
        cb = codebook
        pred_vec = cb[pred]
        label_vec = cb[label]
        dists = torch.linalg.vector_norm(cb - label_vec[None, :], dim=-1)
        rank = int((dists < dists[pred]).sum().item() + 1)
        return {
            "codebook_cosine": float(F.cosine_similarity(pred_vec[None], label_vec[None]).item()),
            "codebook_l2": float(torch.linalg.vector_norm(pred_vec - label_vec).item()),
            "codebook_label_neighbor_rank": rank,
        }

    action_names = ["x", "y", "z", "r", "p", "yaw", "gripper"]
    skill_dir = output_dir / "skill_plots" / f"episode_{episode_index:04d}"
    timeline_dir = output_dir / "skill_timelines" / f"episode_{episode_index:04d}"
    skill_dir.mkdir(parents=True, exist_ok=True)
    timeline_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    timeline_paths = []
    skill_start_timesteps = []
    token_records = []
    length_records = []
    for record in trace:
        skill_index = int(record.get("skill_index", len(saved_paths)))
        batch_index = int(record.get("batch_index", 0))
        episode_timestep = int(record.get("episode_timestep", 0))
        codebook_token = record.get("codebook_token")
        raw_actions_value = record.get("raw_actions")
        raw_actions = None if raw_actions_value is None else np.asarray(raw_actions_value)
        skill_length = int(record.get("length", 0 if raw_actions is None else raw_actions.shape[0]))
        dataset_skill_length = record.get("dataset_skill_length")
        dataset_prior_length = record.get("dataset_prior_length")
        label_prior_length = record.get("label_prior_length")
        label_codebook_token = record.get("label_codebook_token")
        token_match = record.get("token_match")
        similarity = _codebook_similarity(codebook_token, label_codebook_token)
        skill_source = record.get("skill_source", "unknown")
        has_label_records = bool(record.get("has_label_records", False))
        has_label_prior = bool(record.get("has_label_prior", False))
        end_signal_timestep = record.get("end_signal_timestep")
        end_signal_prob = record.get("end_signal_prob")
        skill_start_timesteps.append(
            (
                episode_timestep,
                skill_index,
                codebook_token,
                label_codebook_token,
                token_match,
                end_signal_timestep,
                end_signal_prob,
                skill_length,
                similarity["codebook_cosine"],
            )
        )
        token_records.append({
            "episode": episode_index + batch_index,
            "skill_idx": skill_index + 1,
            "episode_timestep": episode_timestep,
            "skill_source": skill_source,
            "codebook_token": codebook_token if codebook_token is not None else -1,
            "label_codebook_token": label_codebook_token if label_codebook_token is not None else -1,
            "token_match": token_match if token_match is not None else False,
            "has_label_records": has_label_records,
            "has_label_prior": has_label_prior,
            "skill_length": skill_length,
            "dataset_skill_length": dataset_skill_length if dataset_skill_length is not None else -1,
            "dataset_prior_length": dataset_prior_length if dataset_prior_length is not None else -1,
            "label_prior_length": label_prior_length if label_prior_length is not None else -1,
            "end_signal_timestep": end_signal_timestep if end_signal_timestep is not None else -1,
            "end_signal_prob": end_signal_prob if end_signal_prob is not None else -1.0,
            "codebook_cosine": similarity["codebook_cosine"],
            "codebook_l2": similarity["codebook_l2"],
            "codebook_label_neighbor_rank": similarity["codebook_label_neighbor_rank"],
            "eval_minus_dataset_skill_length": (
                skill_length - int(dataset_skill_length) if dataset_skill_length is not None else None
            ),
            "eval_minus_dataset_prior_length": (
                skill_length - int(dataset_prior_length) if dataset_prior_length is not None else None
            ),
            "pred_minus_label_prior_length": (
                skill_length - int(label_prior_length) if label_prior_length is not None else None
            ),
        })
        length_records.append(
            {
                "skill_idx": skill_index + 1,
                "pred_codebook_token": codebook_token,
                "label_codebook_token": label_codebook_token,
                "eval_prior_length": skill_length,
                "dataset_skill_length": dataset_skill_length,
                "dataset_prior_length": dataset_prior_length,
                "label_prior_length": label_prior_length,
                "end_signal_timestep": end_signal_timestep,
                "end_signal_prob": end_signal_prob,
                **similarity,
            }
        )
        if raw_actions is None:
            continue
        timesteps = np.arange(raw_actions.shape[0])
        dim = raw_actions.shape[1]
        labels = action_names[:dim] + [f"a{i}" for i in range(len(action_names), dim)]
        dataset_prior = record.get("dataset_prior_raw_actions")
        dataset_prior = None if dataset_prior is None else np.asarray(dataset_prior)
        label_prior = record.get("label_prior_raw_actions")
        label_prior = None if label_prior is None else np.asarray(label_prior)
        expert_actions = _merge_action_chunks(
            record.get("expert_raw_actions", []),
            length=raw_actions.shape[0],
            dim=dim,
        )

        fig, axes = plt.subplots(dim, 1, figsize=(12, max(2.0 * dim, 7.0)), sharex=True)
        axes = np.atleast_1d(axes)
        for action_index in range(dim):
            axes[action_index].plot(
                timesteps,
                raw_actions[:, action_index],
                linewidth=1.5,
                label="pred-token sim-start VQAE prior",
            )
            if label_prior is not None and label_prior.ndim == 2:
                axes[action_index].plot(
                    np.arange(label_prior.shape[0]),
                    label_prior[:, action_index],
                    linewidth=1.2,
                    linestyle="-.",
                    alpha=0.9,
                    label="label-token sim-start VQAE prior",
                )
            if dataset_prior is not None and dataset_prior.ndim == 2:
                axes[action_index].plot(
                    np.arange(dataset_prior.shape[0]),
                    dataset_prior[:, action_index],
                    linewidth=1.2,
                    linestyle=":",
                    alpha=0.9,
                    label="dataset-start VQAE prior",
                )
            if expert_actions is not None:
                axes[action_index].plot(
                    timesteps,
                    expert_actions[:, action_index],
                    linewidth=1.3,
                    linestyle="--",
                    alpha=0.9,
                    label="action expert",
                )
            axes[action_index].set_ylabel(labels[action_index])
            axes[action_index].grid(True, alpha=0.25)
            if action_index == 0:
                axes[action_index].legend(loc="best")

        token_str = f" [token #{codebook_token}]" if codebook_token is not None else ""
        label_token = record.get("label_codebook_token")
        if label_token is not None:
            token_str += f" / label #{label_token}"
        fig.suptitle(f"Skill {skill_index + 1}{token_str} raw actions: VQAE prior vs action expert")
        axes[-1].set_xlabel("skill timestep")
        fig.tight_layout()

        plot_path = skill_dir / f"skill_{skill_index + 1:03d}_batch_{batch_index:02d}.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        saved_paths.append(str(plot_path))

    if skill_start_timesteps:
        skill_start_timesteps = sorted(skill_start_timesteps)
        x_values = [step for step, *_rest in skill_start_timesteps]
        y_values = [skill_index + 1 for _, skill_index, *_rest in skill_start_timesteps]
        if episode_steps is not None and episode_steps > 0:
            x_values = [*x_values, episode_steps]
            y_values = [*y_values, y_values[-1]]

        fig, ax = plt.subplots(figsize=(12, 3.5))
        ax.step(x_values, y_values, where="post", linewidth=2.0)
        for (
            timestep,
            skill_index,
            codebook_token,
            label_token,
            token_match,
            end_timestep,
            end_prob,
            skill_length,
            codebook_cosine,
        ) in skill_start_timesteps:
            ax.axvline(timestep, color="tab:red", alpha=0.3, linewidth=1.0)
            if end_timestep is not None:
                ax.axvline(int(end_timestep), color="tab:green", alpha=0.35, linewidth=1.0, linestyle="--")
            if label_token is not None:
                sim_label = "" if np.isnan(codebook_cosine) else f"\ncos={codebook_cosine:.2f}"
                token_label = f"\np#{codebook_token}/l#{label_token}{sim_label}"
            else:
                token_label = f"\np#{codebook_token}" if codebook_token is not None else ""
            if end_timestep is not None:
                token_label += f"\nend@{int(end_timestep)}"
            ax.text(
                timestep,
                skill_index + 1,
                f"S{skill_index + 1}{token_label}",
                rotation=90,
                va="bottom",
                ha="right",
                fontsize="small",
            )
        ax.set_title("Skill calls over task timesteps")
        ax.set_xlabel("task timestep")
        ax.set_ylabel("active skill")
        ax.set_yticks([skill_index + 1 for _, skill_index, *_rest in skill_start_timesteps])
        ax.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()

        timeline_path = timeline_dir / "skill_timeline.png"
        fig.savefig(timeline_path, dpi=150)
        plt.close(fig)
        timeline_paths.append(str(timeline_path))

        pred_tokens = [
            -1 if pred_token is None else int(pred_token)
            for _step, _skill_index, pred_token, _label_token, _match, *_rest in skill_start_timesteps
        ]
        label_tokens = [
            np.nan if label_token is None else int(label_token)
            for _step, _skill_index, _pred_token, label_token, _match, *_rest in skill_start_timesteps
        ]
        fig, ax = plt.subplots(figsize=(max(8, len(skill_start_timesteps) * 1.1), 4.0))
        skill_x = np.arange(1, len(skill_start_timesteps) + 1)
        ax.plot(skill_x, pred_tokens, marker="o", linewidth=1.8, label="pred token")
        ax.plot(skill_x, label_tokens, marker="x", linewidth=1.8, linestyle="--", label="label token")
        for i, (_step, _skill_index, pred_token, label_token, match, *_rest) in enumerate(skill_start_timesteps, start=1):
            label = f"p{pred_token}/l{label_token}" if label_token is not None else f"p{pred_token}/l?"
            ax.text(i, pred_tokens[i - 1], label, fontsize="small", ha="center", va="bottom")
            if label_token is not None and not bool(match):
                ax.axvspan(i - 0.35, i + 0.35, color="tab:red", alpha=0.08)
        ax.set_title("Predicted vs label skill tokens")
        ax.set_xlabel("skill")
        ax.set_ylabel("codebook token")
        ax.set_xticks(skill_x)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        fig.tight_layout()

        token_compare_path = timeline_dir / "pred_vs_label_tokens.png"
        fig.savefig(token_compare_path, dpi=150)
        plt.close(fig)
        timeline_paths.append(str(token_compare_path))

        cosine_values = [
            float(cosine)
            for *_prefix, cosine in skill_start_timesteps
            if not np.isnan(cosine)
        ]
        if cosine_values:
            similarity_x = [
                i
                for i, (*_prefix, cosine) in enumerate(skill_start_timesteps, start=1)
                if not np.isnan(cosine)
            ]
            fig, ax = plt.subplots(figsize=(max(8, len(skill_start_timesteps) * 1.1), 4.0))
            ax.plot(similarity_x, cosine_values, marker="o", linewidth=1.8)
            ax.set_ylim(-1.05, 1.05)
            ax.set_title("Predicted vs label skill embedding cosine")
            ax.set_xlabel("skill order")
            ax.set_ylabel("codebook cosine similarity")
            ax.set_xticks(np.arange(1, len(skill_start_timesteps) + 1))
            ax.grid(True, alpha=0.25)
            fig.tight_layout()

            similarity_path = timeline_dir / "pred_vs_label_codebook_similarity.png"
            fig.savefig(similarity_path, dpi=150)
            plt.close(fig)
            timeline_paths.append(str(similarity_path))

    return saved_paths, timeline_paths, token_records


def _as_scalar_int(value: Any) -> int:
    arr = np.asarray(value)
    return int(arr.reshape(-1)[0])


def _as_int_list(value: Any) -> list[int]:
    arr = np.asarray(value)
    return [int(x) for x in arr.reshape(-1).tolist()]


def _load_label_skill_token_sequences(
    dataset_dir: str | Path,
    *,
    episode_offset: int = 0,
    n_episodes: int | None = None,
    task_ids: set[int] | None = None,
) -> dict[int, list[list[dict]]]:
    """Load real FSQ skill-token records grouped by LIBERO task_index."""
    try:
        import pandas as pd
    except Exception as exc:
        raise RuntimeError("pandas is required to load label skill tokens from a LeRobot dataset.") from exc

    dataset_dir = Path(dataset_dir)
    data_files = sorted((dataset_dir / "data").glob("**/*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet data files found under {dataset_dir / 'data'}")

    columns = [
        "episode_index",
        "frame_index",
        "task_index",
        "skill_sequence",
        "skill_length_sequence",
        "skill_sequence_len",
    ]
    frames = [pd.read_parquet(path, columns=columns) for path in data_files]
    df = pd.concat(frames, ignore_index=True).sort_values(["episode_index", "frame_index"])
    if task_ids is not None:
        df = df[df["task_index"].map(_as_scalar_int).isin(task_ids)]

    episode_skills: dict[int, tuple[int, list[dict]]] = {}
    for episode_index, ep_df in df.groupby("episode_index", sort=True):
        task_index = _as_scalar_int(ep_df["task_index"].iloc[0])
        row = ep_df.iloc[0]
        seq = _as_int_list(row["skill_sequence"])
        lengths = _as_int_list(row["skill_length_sequence"])
        seq_len = _as_scalar_int(row["skill_sequence_len"])
        first_frame = _as_scalar_int(ep_df["frame_index"].iloc[0])
        real_tokens = seq[1 : max(1, seq_len - 1)]  # drop BOS and EOS/PAD
        real_lengths = lengths[1 : 1 + len(real_tokens)]

        records: list[dict] = []
        cursor = first_frame
        for token, skill_length in zip(real_tokens, real_lengths, strict=False):
            skill_length = int(skill_length)
            frame_start = cursor
            frame_end = cursor + max(1, skill_length)
            records.append(
                {
                    "token": int(token),
                    "frame_start": frame_start,
                    "frame_end": frame_end,
                    "skill_length": int(frame_end - frame_start),
                }
            )
            cursor = frame_end
        episode_skills[int(episode_index)] = (task_index, records)

    by_task: dict[int, list[tuple[int, list[dict]]]] = defaultdict(list)
    for episode_index, (task_index, records) in episode_skills.items():
        by_task[task_index].append((episode_index, records))

    out: dict[int, list[list[dict]]] = {}
    for task_index, episodes in by_task.items():
        selected = [records for _episode_index, records in sorted(episodes)]
        if episode_offset:
            selected = selected[episode_offset:]
        if n_episodes is not None:
            selected = selected[:n_episodes]
        out[task_index] = selected
    return out


def _load_gt_skill_sequences(
    dataset_dir: str | Path,
    *,
    n_episodes: int | None = None,
    task_ids: set[int] | None = None,
) -> dict[int, list[list[dict]]]:
    """GT skill sequences for Stage-2 oracle eval, grouped by LIBERO task_index.

    Reads the (no-BOS) ``skill_sequence`` = [skill0 .. skill_{N-1}, EOS, PAD...] and the matching
    ``skill_length_sequence`` (GT demo frames per skill). Returns task_index -> per-episode list of
    ``[{"token", "gt_length"}]`` (consumed by ``policy.set_forced_skill_token_sequences``).
    """
    try:
        import pandas as pd
    except Exception as exc:
        raise RuntimeError("pandas is required to load GT skill sequences.") from exc

    dataset_dir = Path(dataset_dir)
    data_files = sorted((dataset_dir / "data").glob("**/*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet data files found under {dataset_dir / 'data'}")
    columns = ["episode_index", "frame_index", "task_index", "skill_sequence",
               "skill_length_sequence", "skill_sequence_len"]
    df = pd.concat([pd.read_parquet(p, columns=columns) for p in data_files], ignore_index=True)
    df = df.sort_values(["episode_index", "frame_index"])
    if task_ids is not None:
        df = df[df["task_index"].map(_as_scalar_int).isin(task_ids)]

    # Real FSQ codes are < skill_num_embeddings; EOS/PAD are >= it. Filter specials by VALUE
    # (scheme-agnostic — works with or without a leading BOS), matching stage1's eval_oracle loader.
    info_path = dataset_dir / "meta" / "info.json"
    num_emb = json.loads(info_path.read_text()).get("skill_num_embeddings") if info_path.is_file() else None

    by_task: dict[int, list[tuple[int, list[dict]]]] = defaultdict(list)
    for episode_index, ep_df in df.groupby("episode_index", sort=True):
        row = ep_df.iloc[0]
        task_index = _as_scalar_int(row["task_index"])
        seq = _as_int_list(row["skill_sequence"])
        lengths = _as_int_list(row["skill_length_sequence"])
        if num_emb is not None:
            idxs = [i for i in range(len(seq)) if seq[i] < int(num_emb)]
        else:  # fallback (no info.json): no-BOS schema → real skills are the first (seq_len - 1)
            idxs = list(range(max(0, _as_scalar_int(row["skill_sequence_len"]) - 1)))
        records = [
            {"token": int(seq[i]), "gt_length": int(lengths[i] if i < len(lengths) else 0)}
            for i in idxs
        ]
        if records:  # skip skill-less episodes (no real skills)
            by_task[task_index].append((int(episode_index), records))

    out: dict[int, list[list[dict]]] = {}
    for task_index, episodes in by_task.items():
        selected = [records for _ep, records in sorted(episodes)]
        out[task_index] = selected if n_episodes is None else selected[:n_episodes]
    return out


def _episode_exact_override(
    envs: dict,
    init_states_path: str | Path,
    suite_name: str,
    *,
    gt_skill_dataset_dir: str | Path | None = None,
    n_episodes: int | None = None,
) -> dict[tuple[str, int], list[list[dict]]] | None:
    """EPISODE-EXACT eval: replace each task env's LIBERO built-in init
    states with the matched DATASET episodes' MuJoCo init states (the prebuilt
    ``eval_init_states.npz``; ordered by episode_index), so every rollout reproduces a specific
    dataset episode's scene. Tasks with no matched episode are dropped (closed). Needs SyncVectorEnv
    (eval.use_async_envs=false).

    With ``gt_skill_dataset_dir`` (use_gt_skill): joins the skillvla dataset's GT skill sequences and
    returns {(task_group, task_id): [skills_ep0, ...]} aligned to the SAME episode order as the
    injected init states (index i pairs with init state i) — i.e. each rollout gets THAT scene's own
    GT sequence, not just a same-task one. Returns None when no GT dir is given (scene override only).
    """
    npz = np.load(str(init_states_path), allow_pickle=True)
    # scene_file (minus '_demo.hdf5') == the LIBERO task .name → a unique task_id.
    from libero.libero import benchmark  # noqa: PLC0415

    suite = benchmark.get_benchmark_dict()[suite_name]()
    name_to_id = {str(t.name): i for i, t in enumerate(suite.tasks)}
    per_task: dict[int, list[dict]] = defaultdict(list)
    for ep, st, sf in zip(npz["episode_index"], npz["init_states"], npz["scene_file"], strict=True):
        sf = str(sf)
        task_name = sf[: -len("_demo.hdf5")] if sf.endswith("_demo.hdf5") else sf
        tid = name_to_id.get(task_name)
        if tid is not None:
            per_task[tid].append({"episode_index": int(ep), "init_state": np.asarray(st, np.float64)})
    for tid in per_task:
        per_task[tid].sort(key=lambda r: r["episode_index"])

    # Per-EPISODE GT skills (value-filtered specials, mirroring stage1's eval_oracle loader).
    skills_by_ep: dict[int, list[dict]] | None = None
    if gt_skill_dataset_dir:
        import pandas as pd  # noqa: PLC0415

        gt_dir = Path(gt_skill_dataset_dir)
        info_path = gt_dir / "meta" / "info.json"
        num_emb = json.loads(info_path.read_text()).get("skill_num_embeddings") if info_path.is_file() else None
        data_files = sorted((gt_dir / "data").glob("**/*.parquet"))
        if not data_files:
            raise FileNotFoundError(f"No parquet data files found under {gt_dir / 'data'}")
        cols = ["episode_index", "frame_index", "skill_sequence", "skill_length_sequence"]
        df = pd.concat([pd.read_parquet(p, columns=cols) for p in data_files], ignore_index=True)
        skills_by_ep = {}
        for episode_index, ep_df in df.groupby("episode_index", sort=True):
            row = ep_df.sort_values("frame_index").iloc[0]
            seq, lens = _as_int_list(row["skill_sequence"]), _as_int_list(row["skill_length_sequence"])
            skills = [{"token": int(seq[i]), "gt_length": int(lens[i] if i < len(lens) else 0)}
                      for i in range(len(seq)) if num_emb is None or seq[i] < int(num_emb)]
            if skills:
                skills_by_ep[int(episode_index)] = skills

    forced: dict[tuple[str, int], list[list[dict]]] | None = {} if skills_by_ep is not None else None
    matched = 0
    for task_group, group in envs.items():
        for task_id in list(group.keys()):
            records = per_task.get(int(task_id), [])
            if skills_by_ep is not None:  # keep only episodes that ALSO have a GT sequence (aligned pairing)
                records = [r for r in records if r["episode_index"] in skills_by_ep]
            if not records:
                # No matched dataset episode for this task (e.g. the npz is for a different suite —
                # libero_goal / libero_10 have none): KEEP the task and let it run the ORIGINAL
                # seed-based eval (default LIBERO init states) instead of dropping it.
                logging.warning("episode-exact: no matched episodes for task_id=%s — "
                                "falling back to seed-based reset for it.", task_id)
                continue
            if n_episodes is not None and len(records) < n_episodes:
                logging.warning("episode-exact: task_id=%s has only %d matched episodes (< n_episodes=%d).",
                                task_id, len(records), n_episodes)
            subs = getattr(group[task_id], "envs", None)
            if subs is None:
                raise RuntimeError("Episode-exact eval needs SyncVectorEnv (set eval.use_async_envs=false).")
            init_arr = np.stack([r["init_state"] for r in records]).astype(np.float64)
            for sub in subs:
                base = sub.unwrapped
                base.init_states = True           # ensure reset() takes the set_init_state path
                base._init_states = init_arr      # env indexes by init_state_id (= global episode index)
            if forced is not None:
                forced[(task_group, int(task_id))] = [skills_by_ep[r["episode_index"]] for r in records]
            matched += 1
    total = sum(len(g) for g in envs.values())
    if matched == 0:
        # No task matched (e.g. the npz is for another suite) → episode-exact is a no-op: no scene was
        # overridden. Return None so the caller falls through to the ORIGINAL eval paths (seed-based
        # reset; non-aligned GT loading under use_gt_skill), exactly as if init_states_path were unset.
        logging.warning("episode-exact: 0/%d tasks matched %s — running the ORIGINAL eval.",
                        total, str(init_states_path))
        return None
    logging.info("episode-exact: %d/%d tasks matched (unmatched → seed-based reset).", matched, total)
    return forced


@parser.wrap()
def eval_main(cfg: EvalPipelineConfig):
    logging.info(pformat(asdict(cfg)))

    supported = {"skill_vla"}
    if cfg.policy is None or cfg.policy.type not in supported:
        policy_type = None if cfg.policy is None else cfg.policy.type
        raise ValueError(
            "lerobot_skillvla_eval is reserved for SkillVLA checkpoints "
            f"(expected one of {sorted(supported)}, got {policy_type!r})."
        )

    # Check device is available
    device = get_safe_torch_device(cfg.policy.device, log=True)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(cfg.seed)

    logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")

    logging.info("Making environment.")
    envs = make_env(
        cfg.env,
        n_envs=cfg.eval.batch_size,
        use_async_envs=cfg.eval.use_async_envs,
        trust_remote_code=cfg.trust_remote_code,
    )

    # EPISODE-EXACT eval (opt-in): reset every rollout to a matched DATASET episode's MuJoCo init
    # state; with use_gt_skill the GT sequences returned here are ALIGNED to those same episodes.
    ep_exact_forced = None
    episode_exact = bool(getattr(cfg.eval, "init_states_path", None))
    if episode_exact:
        # Unmatched tasks (e.g. a libero_goal/libero_10 suite the npz doesn't cover) are NOT dropped —
        # they fall back to the original seed-based eval. _episode_exact_override logs the match count.
        ep_exact_forced = _episode_exact_override(
            envs, cfg.eval.init_states_path, cfg.env.task,
            gt_skill_dataset_dir=(getattr(cfg.policy, "gt_skill_dataset_dir", None)
                                  if getattr(cfg.policy, "use_gt_skill", False) else None),
            n_episodes=cfg.eval.n_episodes)

    logging.info("Making policy.")

    policy = make_policy(
        cfg=cfg.policy,
        env_cfg=cfg.env,
        rename_map=cfg.rename_map,
    )

    policy.eval()

    forced_skill_token_sequences_by_task = None
    reference_skill_token_sequences_by_task = None
    # Old skill-predictor "label skill tokens" eval (forcing/comparing GT token sequences) — removed in
    # the Stage-2 redesign (the VLM predicts skills). getattr keeps the new config (which lacks these
    # fields) from crashing; the whole block is skipped for Stage-2.
    needs_label_sequences = getattr(cfg.policy, "use_label_skill_tokens_eval", False) or getattr(
        cfg.policy, "compare_label_skill_tokens_eval", False
    )
    if needs_label_sequences:
        if not cfg.policy.label_skill_dataset_dir:
            raise ValueError(
                "--policy.label_skill_dataset_dir is required when "
                "--policy.use_label_skill_tokens_eval=true or "
                "--policy.compare_label_skill_tokens_eval=true"
            )
        label_sequences = _load_label_skill_token_sequences(
            cfg.policy.label_skill_dataset_dir,
            episode_offset=cfg.policy.label_skill_episode_offset,
            n_episodes=cfg.eval.n_episodes,
            task_ids={task_id for task_map in envs.values() for task_id in task_map},
        )
        target = {} if cfg.policy.use_label_skill_tokens_eval else None
        reference_target = {} if cfg.policy.compare_label_skill_tokens_eval else None
        for task_group, task_map in envs.items():
            for task_id in task_map:
                sequences = label_sequences.get(task_id)
                if sequences is None or len(sequences) < cfg.eval.n_episodes:
                    raise ValueError(
                        f"Not enough label skill-token episodes for task_id={task_id}: "
                        f"found {0 if sequences is None else len(sequences)}, need {cfg.eval.n_episodes}."
                    )
                if target is not None:
                    target[(task_group, task_id)] = sequences[: cfg.eval.n_episodes]
                if reference_target is not None:
                    reference_target[(task_group, task_id)] = sequences[: cfg.eval.n_episodes]
        forced_skill_token_sequences_by_task = target
        reference_skill_token_sequences_by_task = reference_target
        logging.info(
            "Using training-set label skill tokens for eval: "
            f"dataset={cfg.policy.label_skill_dataset_dir}, "
            f"episode_offset={cfg.policy.label_skill_episode_offset}, "
            f"force_tokens={cfg.policy.use_label_skill_tokens_eval}, "
            f"compare_tokens={cfg.policy.compare_label_skill_tokens_eval}"
        )

    # Stage-2 oracle eval: teacher-force the dataset's GT skill sequence (per task) into the policy's
    # cond-encoder (set_forced_skill_token_sequences); skill_advance_mode picks GT vs terminator timing.
    if getattr(cfg.policy, "use_gt_skill", False):
        gt_dir = getattr(cfg.policy, "gt_skill_dataset_dir", None)
        if not gt_dir:
            raise ValueError("--policy.gt_skill_dataset_dir is required when --policy.use_gt_skill=true")
        if ep_exact_forced is not None:
            # EPISODE-EXACT: sequences already aligned to the injected init states (index i ↔ scene i).
            forced_skill_token_sequences_by_task = {}
            for task_group, task_map in envs.items():
                for task_id in task_map:
                    seqs = ep_exact_forced.get((task_group, task_id))
                    if not seqs or len(seqs) < cfg.eval.n_episodes:
                        raise ValueError(
                            f"Not enough EPISODE-EXACT GT episodes for task_id={task_id}: "
                            f"found {0 if not seqs else len(seqs)}, need {cfg.eval.n_episodes} "
                            f"(npz={cfg.eval.init_states_path}, dir={gt_dir})."
                        )
                    forced_skill_token_sequences_by_task[(task_group, task_id)] = seqs[: cfg.eval.n_episodes]
            logging.info(
                "Oracle eval: EPISODE-EXACT GT skills (scene-aligned) | advance_mode=%s | tasks=%d",
                getattr(cfg.policy, "skill_advance_mode", "terminator"),
                len(forced_skill_token_sequences_by_task),
            )
        else:
            eval_task_ids = {task_id for task_map in envs.values() for task_id in task_map}
            gt_by_task = _load_gt_skill_sequences(gt_dir, n_episodes=cfg.eval.n_episodes, task_ids=eval_task_ids)
            forced_skill_token_sequences_by_task = {}
            for task_group, task_map in envs.items():
                for task_id in task_map:
                    seqs = gt_by_task.get(task_id)
                    if not seqs or len(seqs) < cfg.eval.n_episodes:
                        raise ValueError(
                            f"Not enough GT skill episodes for task_id={task_id}: "
                            f"found {0 if not seqs else len(seqs)}, need {cfg.eval.n_episodes} (dir={gt_dir})."
                        )
                    forced_skill_token_sequences_by_task[(task_group, task_id)] = seqs[: cfg.eval.n_episodes]
            logging.info(
                "Oracle eval: GT skills from %s | advance_mode=%s | tasks=%d",
                gt_dir, getattr(cfg.policy, "skill_advance_mode", "terminator"),
                len(forced_skill_token_sequences_by_task),
            )

    # The inference device is automatically set to match the detected hardware, overriding any previous device settings from training to ensure compatibility.
    preprocessor_overrides = {
        "device_processor": {"device": str(policy.config.device)},
        "rename_observations_processor": {"rename_map": cfg.rename_map},
    }

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        preprocessor_overrides=preprocessor_overrides,
    )

    # Create environment-specific preprocessor and postprocessor (e.g., for LIBERO environments)
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
    task_id_to_desc = _libero_task_descriptions(cfg.env.task)

    with torch.no_grad(), torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext():
        info = eval_policy_all(
            envs=envs,
            policy=policy,
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            n_episodes=cfg.eval.n_episodes,
            max_episodes_rendered=cfg.eval.max_videos_per_task,
            video_frame_stride=cfg.eval.video_frame_stride,
            video_fps=cfg.eval.video_fps,
            skill_videos=cfg.eval.skill_videos,
            presentation_videos=cfg.eval.presentation_videos,
            raw_videos=cfg.eval.raw_videos,
            record_skill_transitions=cfg.eval.record_skill_transitions,
            presentation_video_size=cfg.eval.presentation_video_size,
            presentation_tint_alpha=cfg.eval.presentation_tint_alpha,
            videos_dir=Path(cfg.output_dir) / "videos",
            start_seed=cfg.seed,
            max_parallel_tasks=cfg.env.max_parallel_tasks,
            forced_skill_token_sequences_by_task=forced_skill_token_sequences_by_task,
            reference_skill_token_sequences_by_task=reference_skill_token_sequences_by_task,
            skill_html_dir=(Path(cfg.output_dir) / "skill_html") if cfg.eval.skill_html else None,
            skill_html_train_samples=cfg.eval.skill_html_train_samples,
            skill_html_skill_latents_path=cfg.eval.skill_html_skill_latents_path,
            skill_html_raw_dataset_dir=cfg.eval.skill_html_raw_dataset_dir,
            skill_html_image_key=cfg.eval.skill_html_image_key,
            task_descriptions=task_id_to_desc,
            on_task_done_cmd=getattr(cfg.eval, "on_task_done_cmd", None),
            collect_goal_predicate_diagnostics=bool(
                getattr(cfg.eval, "goal_predicate_diagnostics", False)
            ),
        )
        print("Overall Aggregated Metrics:")
        print(info["overall"])

        # Print per-suite stats
        for task_group, task_group_info in info.items():
            print(f"\nAggregated Metrics for {task_group}:")
            print(task_group_info)
    # Close all vec envs
    close_envs(envs)

    # Save info. Task-split submissions (submit_eval.sh eval_num_gpus>1) share ONE output_dir — suffix
    # the summary per chunk (TASK_TAG, e.g. "t0-4") so concurrent jobs don't clobber each other's json.
    _tag = os.environ.get("TASK_TAG", "").strip()
    with open(Path(cfg.output_dir) / (f"eval_info_{_tag}.json" if _tag else "eval_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # Generate index.html for Netlify / static hosting
    if cfg.eval.skill_html:
        try:
            index_path = _write_index_html(
                output_dir=Path(cfg.output_dir),
                per_task_infos=info.get("per_task", []),
                task_descriptions=task_id_to_desc,
                job_name=getattr(cfg, "job_name", ""),
            )
            logging.info("Generated index.html: %s", index_path)
        except Exception as exc:
            logging.warning("Failed to write index.html: %s", exc)

    # Log to wandb if enabled
    wandb_project = getattr(cfg, "wandb_project", None)
    if wandb_project:
        try:
            import wandb

            policy_path = str(cfg.policy.pretrained_path) if cfg.policy and cfg.policy.pretrained_path else "unknown"
            wandb.init(
                project=wandb_project,
                name=cfg.job_name,
                config={
                    "policy_path": policy_path,
                    "env": cfg.env.type,
                    "n_episodes": cfg.eval.n_episodes,
                },
            )

            def _success_to_float(value) -> float:
                if hasattr(value, "item"):
                    value = value.item()
                return float(bool(value))

            task_labels: list[str] = []
            task_success_rates: list[float] = []
            for task_info in sorted(info.get("per_task", []), key=lambda t: t.get("task_id", 0)):
                task_id = task_info.get("task_id", 0)
                successes = task_info.get("metrics", {}).get("successes", [])
                success_values = [_success_to_float(s) for s in successes]
                success_rate = float(np.mean(success_values)) if success_values else float("nan")
                task_labels.append(f"task{int(task_id):02d}")
                task_success_rates.append(success_rate)
            if task_labels:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                height = max(2.8, 0.38 * len(task_labels) + 0.9)
                fig, ax = plt.subplots(figsize=(8.0, height))
                y = np.arange(len(task_labels))
                values = np.nan_to_num(np.asarray(task_success_rates, dtype=np.float32), nan=0.0)
                ax.barh(y, values, color="#4C78A8")
                ax.set_yticks(y)
                ax.set_yticklabels(task_labels)
                ax.invert_yaxis()
                ax.set_xlim(0.0, 1.0)
                ax.set_xlabel("success rate")
                ax.grid(axis="x", alpha=0.25)
                for yi, value in zip(y, values, strict=False):
                    ax.text(min(value + 0.02, 0.98), yi, f"{value:.2f}", va="center", fontsize=8)
                fig.tight_layout()
                # task-split chunks suffix their partial chart (the merge step regenerates the full one)
                chart_path = Path(cfg.output_dir) / (f"task_success_rates_{_tag}.png" if _tag else "task_success_rates.png")
                fig.savefig(chart_path, dpi=160)
                plt.close(fig)
                wandb.log({"charts/task_success_rate": wandb.Image(str(chart_path))})

            # Log videos separately (wandb.Video objects can't be batched with bar charts cleanly)
            fps = cfg.env.fps if hasattr(cfg.env, "fps") else 20
            video_log: dict = {}
            for task_info in info.get("per_task", []):
                task_id = task_info.get("task_id", 0)
                task_group = task_info.get("task_group", "unknown")
                desc = task_id_to_desc.get(task_id, f"task_{task_id}")
                label = f"task{task_id:02d}: {desc}"
                for ep_idx, video_path in enumerate(task_info.get("metrics", {}).get("video_paths", [])):
                    video_path = Path(video_path)
                    if video_path.exists():
                        video_log[f"videos/{task_group}/{label}/ep{ep_idx:02d}"] = wandb.Video(str(video_path), fps=fps)
            if video_log:
                wandb.log(video_log)

            wandb.finish()
            logging.info("Logged eval results to wandb.")
        except Exception as e:
            logging.warning(f"wandb logging failed: {e}")

    logging.info("End of eval")


# ---- typed payload returned by one task eval ----
class TaskMetrics(TypedDict):
    sum_rewards: list[float]
    max_rewards: list[float]
    successes: list[bool]
    video_paths: list[str]
    skill_video_paths: list[str]
    raw_video_paths: list[str]
    episode_metadata_paths: list[str]
    skill_plot_paths: list[str]
    skill_timeline_paths: list[str]
    skill_token_records: list[dict]
    skill_html_paths: list[str]
    skill_html_records: list[dict]
    motion_plan_paths: list[str]
    predictor_diagnostics: list[dict]
    goal_predicate_episodes: list[dict]
    partial_success: dict
    task0_intervention_episodes: list[dict]
    task0_intervention_summary: dict


ACC_KEYS = (
    "sum_rewards",
    "max_rewards",
    "successes",
    "video_paths",
    "skill_video_paths",
    "raw_video_paths",
    "episode_metadata_paths",
    "skill_plot_paths",
    "skill_timeline_paths",
    "skill_token_records",
    "skill_html_paths",
    "motion_plan_paths",
)


def eval_one(
    env: gym.vector.VectorEnv,
    *,
    policy: PreTrainedPolicy,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    env_postprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    n_episodes: int,
    max_episodes_rendered: int,
    video_frame_stride: int,
    video_fps: int | None,
    skill_videos: bool = False,
    presentation_videos: bool = False,
    raw_videos: bool = False,
    record_skill_transitions: bool = False,
    presentation_video_size: int = 768,
    presentation_tint_alpha: float = 0.20,
    videos_dir: Path | None,
    return_episode_data: bool,
    start_seed: int | None,
    paired_policy_rng: bool = False,
    forced_skill_token_sequences: list[list[int]] | None = None,
    reference_skill_token_sequences: list[list[int]] | None = None,
    collect_skill_html: bool = False,
    task_description: str | None = None,
    collect_goal_predicate_diagnostics: bool = False,
) -> TaskMetrics:
    """Evaluates one task_id of one suite using the provided vec env."""

    task_videos_dir = videos_dir

    task_result = eval_policy(
        env=env,
        policy=policy,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        n_episodes=n_episodes,
        max_episodes_rendered=max_episodes_rendered,
        video_frame_stride=video_frame_stride,
        video_fps=video_fps,
        skill_videos=skill_videos,
        presentation_videos=presentation_videos,
        raw_videos=raw_videos,
        record_skill_transitions=record_skill_transitions,
        presentation_video_size=presentation_video_size,
        presentation_tint_alpha=presentation_tint_alpha,
        videos_dir=task_videos_dir,
        return_episode_data=return_episode_data,
        start_seed=start_seed,
        paired_policy_rng=paired_policy_rng,
        forced_skill_token_sequences=forced_skill_token_sequences,
        reference_skill_token_sequences=reference_skill_token_sequences,
        collect_skill_html=collect_skill_html,
        task_description=task_description,
        collect_goal_predicate_diagnostics=collect_goal_predicate_diagnostics,
    )

    per_episode = task_result["per_episode"]
    return TaskMetrics(
        sum_rewards=[ep["sum_reward"] for ep in per_episode],
        max_rewards=[ep["max_reward"] for ep in per_episode],
        successes=[ep["success"] for ep in per_episode],
        video_paths=task_result.get("video_paths", []),
        skill_video_paths=task_result.get("skill_video_paths", []),
        raw_video_paths=task_result.get("raw_video_paths", []),
        episode_metadata_paths=task_result.get("episode_metadata_paths", []),
        skill_plot_paths=task_result.get("skill_plot_paths", []),
        skill_timeline_paths=task_result.get("skill_timeline_paths", []),
        skill_token_records=task_result.get("skill_token_records", []),
        skill_html_paths=[],
        skill_html_records=task_result.get("skill_html_records", []),
        motion_plan_paths=task_result.get("motion_plan_paths", []),
        predictor_diagnostics=task_result.get("predictor_diagnostics", []),
        goal_predicate_episodes=task_result.get("goal_predicate_episodes", []),
        partial_success=task_result.get("partial_success", {"supported": False}),
        task0_intervention_episodes=task_result.get("task0_intervention_episodes", []),
        task0_intervention_summary=task_result.get("task0_intervention_summary", {}),
    )


def run_one(
    task_group: str,
    task_id: int,
    env,
    *,
    policy,
    env_preprocessor,
    env_postprocessor,
    preprocessor,
    postprocessor,
    n_episodes: int,
    max_episodes_rendered: int,
    video_frame_stride: int,
    video_fps: int | None,
    skill_videos: bool = False,
    presentation_videos: bool = False,
    raw_videos: bool = False,
    record_skill_transitions: bool = False,
    presentation_video_size: int = 768,
    presentation_tint_alpha: float = 0.20,
    videos_dir: Path | None,
    return_episode_data: bool,
    start_seed: int | None,
    paired_policy_rng: bool = False,
    forced_skill_token_sequences_by_task: dict[tuple[str, int], list[list[int]]] | None = None,
    reference_skill_token_sequences_by_task: dict[tuple[str, int], list[list[int]]] | None = None,
    skill_html_dir: Path | None = None,
    skill_html_train_samples: int = 6,
    skill_html_skill_latents_path: str | None = None,
    skill_html_raw_dataset_dir: str | None = None,
    skill_html_image_key: str | None = None,
    task_descriptions: dict[int, str] | None = None,
    collect_goal_predicate_diagnostics: bool = False,
):
    """
    Run eval_one for a single (task_group, task_id, env).
    Returns (task_group, task_id, task_metrics_dict).
    This function is intentionally module-level to make it easy to test.
    """
    task_videos_dir = None
    if videos_dir is not None:
        task_videos_dir = videos_dir / f"{task_group}_{task_id}"
        task_videos_dir.mkdir(parents=True, exist_ok=True)

    # Call the existing eval_one (assumed to return TaskMetrics-like dict)
    metrics = eval_one(
        env,
        policy=policy,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        n_episodes=n_episodes,
        max_episodes_rendered=max_episodes_rendered,
        video_frame_stride=video_frame_stride,
        video_fps=video_fps,
        skill_videos=skill_videos,
        presentation_videos=presentation_videos,
        raw_videos=raw_videos,
        record_skill_transitions=record_skill_transitions,
        presentation_video_size=presentation_video_size,
        presentation_tint_alpha=presentation_tint_alpha,
        videos_dir=task_videos_dir,
        return_episode_data=return_episode_data,
        start_seed=start_seed,
        paired_policy_rng=paired_policy_rng,
        forced_skill_token_sequences=(
            None
            if forced_skill_token_sequences_by_task is None
            else forced_skill_token_sequences_by_task.get((task_group, task_id))
        ),
        reference_skill_token_sequences=(
            None
            if reference_skill_token_sequences_by_task is None
            else reference_skill_token_sequences_by_task.get((task_group, task_id))
        ),
        collect_skill_html=skill_html_dir is not None,
        task_description=None if task_descriptions is None else task_descriptions.get(int(task_id)),
        collect_goal_predicate_diagnostics=collect_goal_predicate_diagnostics,
    )
    for metadata_path in metrics.get("episode_metadata_paths", []):
        path = Path(metadata_path)
        metadata = json.loads(path.read_text())
        metadata.update(task_group=task_group, task_id=int(task_id))
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(metadata, indent=2))
        temporary.replace(path)
    if skill_html_dir is not None:
        html_path = _write_task_skill_html(
            task_group=task_group,
            task_id=task_id,
            task_description=None if task_descriptions is None else task_descriptions.get(int(task_id)),
            records=metrics.get("skill_html_records", []),
            policy=policy,
            output_dir=skill_html_dir,
            train_samples=skill_html_train_samples,
            skill_latents_path=skill_html_skill_latents_path,
            raw_dataset_dir=skill_html_raw_dataset_dir,
            image_key=skill_html_image_key,
        )
        metrics["skill_html_paths"] = [] if html_path is None else [html_path]
    metrics.pop("skill_html_records", None)
    # ensure we always provide video_paths key to simplify accumulation
    if max_episodes_rendered > 0:
        metrics.setdefault("video_paths", [])
        metrics.setdefault("skill_video_paths", [])
    metrics.setdefault("skill_plot_paths", [])
    metrics.setdefault("skill_timeline_paths", [])
    metrics.setdefault("skill_html_paths", [])
    # compute per-task pc_success so index.html can show the badge
    successes = metrics.get("successes", [])
    if successes:
        metrics["pc_success"] = sum(1 for s in successes if s) / len(successes) * 100
    return task_group, task_id, metrics


def eval_policy_all(
    envs: dict[str, dict[int, gym.vector.VectorEnv]],
    policy,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    env_postprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    n_episodes: int,
    *,
    max_episodes_rendered: int = 0,
    video_frame_stride: int = 1,
    video_fps: int | None = None,
    skill_videos: bool = False,
    presentation_videos: bool = False,
    raw_videos: bool = False,
    record_skill_transitions: bool = False,
    presentation_video_size: int = 768,
    presentation_tint_alpha: float = 0.20,
    videos_dir: Path | None = None,
    return_episode_data: bool = False,
    start_seed: int | None = None,
    paired_policy_rng: bool = False,
    max_parallel_tasks: int = 1,
    forced_skill_token_sequences_by_task: dict[tuple[str, int], list[list[int]]] | None = None,
    reference_skill_token_sequences_by_task: dict[tuple[str, int], list[list[int]]] | None = None,
    skill_html_dir: Path | None = None,
    skill_html_train_samples: int = 6,
    skill_html_skill_latents_path: str | None = None,
    skill_html_raw_dataset_dir: str | None = None,
    skill_html_image_key: str | None = None,
    task_descriptions: dict[int, str] | None = None,
    on_task_done_cmd: str | None = None,
    collect_goal_predicate_diagnostics: bool = False,
) -> dict:
    """
    Evaluate a nested `envs` dict: {task_group: {task_id: vec_env}}.
    A task entry may also be a zero-arg factory returning the vec env; it is then
    created right before its task runs and closed right after, so only one task's
    simulator (and its GPU render contexts) exists at a time.
    on_task_done_cmd: shell command run (best-effort) AFTER EACH task's videos are written — used to
    stitch the multi-model side-by-side grid task-by-task (progressive, like stage1) instead of once
    at job end. "{task_id}"/"{task_group}" placeholders are substituted. Sequential path only.
    This implementation flattens tasks, runs them sequentially or via ThreadPoolExecutor,
    accumulates per-group and overall statistics, and returns the same aggregate metrics
    schema as the single-env evaluator (avg_sum_reward / avg_max_reward / pc_success / timings)
    plus per-task infos.
    """
    start_t = time.time()
    if paired_policy_rng and max_parallel_tasks > 1:
        raise ValueError(
            "paired_policy_rng requires max_parallel_tasks=1 because "
            "Python/NumPy/Torch RNG state is process-global."
        )

    # Flatten envs into list of (task_group, task_id, env)
    tasks = [(tg, tid, vec) for tg, group in envs.items() for tid, vec in group.items()]

    # accumulators: track metrics at both per-group level and across all groups
    group_acc: dict[str, dict[str, list]] = defaultdict(lambda: {k: [] for k in ACC_KEYS})
    overall: dict[str, list] = {k: [] for k in ACC_KEYS}
    per_task_infos: list[dict] = []

    # small inline helper to accumulate one task's metrics into accumulators
    def _accumulate_to(group: str, metrics: dict):
        # metrics expected to contain 'sum_rewards', 'max_rewards', 'successes', optionally 'video_paths'
        # but eval_one may store per-episode lists; we assume metrics uses scalars averaged per task as before.
        # To be robust, accept scalars or lists.
        def _append(key, value):
            if value is None:
                return
            if isinstance(value, list):
                group_acc[group][key].extend(value)
                overall[key].extend(value)
            else:
                group_acc[group][key].append(value)
                overall[key].append(value)

        _append("sum_rewards", metrics.get("sum_rewards"))
        _append("max_rewards", metrics.get("max_rewards"))
        _append("successes", metrics.get("successes"))
        # video_paths is list-like
        paths = metrics.get("video_paths", [])
        if paths:
            group_acc[group]["video_paths"].extend(paths)
            overall["video_paths"].extend(paths)
        skill_video_paths = metrics.get("skill_video_paths", [])
        if skill_video_paths:
            group_acc[group]["skill_video_paths"].extend(skill_video_paths)
            overall["skill_video_paths"].extend(skill_video_paths)
        for key in ("raw_video_paths", "episode_metadata_paths"):
            group_acc[group][key].extend(metrics.get(key, []))
            overall[key].extend(metrics.get(key, []))
        skill_plot_paths = metrics.get("skill_plot_paths", [])
        if skill_plot_paths:
            group_acc[group]["skill_plot_paths"].extend(skill_plot_paths)
            overall["skill_plot_paths"].extend(skill_plot_paths)
        skill_timeline_paths = metrics.get("skill_timeline_paths", [])
        if skill_timeline_paths:
            group_acc[group]["skill_timeline_paths"].extend(skill_timeline_paths)
            overall["skill_timeline_paths"].extend(skill_timeline_paths)
        skill_token_records = metrics.get("skill_token_records", [])
        if skill_token_records:
            group_acc[group]["skill_token_records"].extend(skill_token_records)
            overall["skill_token_records"].extend(skill_token_records)
        skill_html_paths = metrics.get("skill_html_paths", [])
        if skill_html_paths:
            group_acc[group]["skill_html_paths"].extend(skill_html_paths)
            overall["skill_html_paths"].extend(skill_html_paths)
        motion_paths = metrics.get("motion_plan_paths", [])
        group_acc[group]["motion_plan_paths"].extend(motion_paths)
        overall["motion_plan_paths"].extend(motion_paths)

    # Choose runner (sequential vs threaded)
    task_runner = partial(
        run_one,
        policy=policy,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        n_episodes=n_episodes,
        max_episodes_rendered=max_episodes_rendered,
        video_frame_stride=video_frame_stride,
        video_fps=video_fps,
        skill_videos=skill_videos,
        presentation_videos=presentation_videos,
        raw_videos=raw_videos,
        record_skill_transitions=record_skill_transitions,
        presentation_video_size=presentation_video_size,
        presentation_tint_alpha=presentation_tint_alpha,
        videos_dir=videos_dir,
        return_episode_data=return_episode_data,
        start_seed=start_seed,
        paired_policy_rng=paired_policy_rng,
        forced_skill_token_sequences_by_task=forced_skill_token_sequences_by_task,
        reference_skill_token_sequences_by_task=reference_skill_token_sequences_by_task,
        skill_html_dir=skill_html_dir,
        skill_html_train_samples=skill_html_train_samples,
        skill_html_skill_latents_path=skill_html_skill_latents_path,
        skill_html_raw_dataset_dir=skill_html_raw_dataset_dir,
        skill_html_image_key=skill_html_image_key,
        task_descriptions=task_descriptions,
        collect_goal_predicate_diagnostics=collect_goal_predicate_diagnostics,
    )

    def _run_task(task_group, task_id, env):
        # env may be a zero-arg factory: create the vec env now, close it after
        # the task so its simulator memory is released before the next one.
        live = env() if callable(env) else env
        try:
            return task_runner(task_group, task_id, live)
        finally:
            if callable(env):
                try:
                    live.close()
                except Exception as exc:  # noqa: BLE001
                    logging.warning(
                        "Failed to close lazy env %s/%s: %s", task_group, task_id, exc
                    )

    if max_parallel_tasks <= 1:
        # sequential path (single accumulator path on the main thread)
        # NOTE: keeping a single-threaded accumulator avoids concurrent list appends or locks
        for task_group, task_id, env in tasks:
            tg, tid, metrics = _run_task(task_group, task_id, env)
            _accumulate_to(tg, metrics)
            per_task_infos.append({"task_group": tg, "task_id": tid, "metrics": metrics})
            if on_task_done_cmd:   # progressive per-task stitch (best-effort; never fail the eval)
                try:
                    cmd = on_task_done_cmd.format(task_id=tid, task_group=tg)
                    subprocess.run(cmd, shell=True, check=False)
                except Exception as exc:  # noqa: BLE001
                    logging.warning("on_task_done_cmd failed for task %s: %s", tid, exc)
    else:
        # threaded path: submit all tasks, consume completions on main thread and accumulate there
        with cf.ThreadPoolExecutor(max_workers=max_parallel_tasks) as executor:
            fut2meta = {}
            for task_group, task_id, env in tasks:
                fut = executor.submit(_run_task, task_group, task_id, env)
                fut2meta[fut] = (task_group, task_id)
            for fut in cf.as_completed(fut2meta):
                tg, tid, metrics = fut.result()
                _accumulate_to(tg, metrics)
                per_task_infos.append({"task_group": tg, "task_id": tid, "metrics": metrics})

    # compute aggregated metrics helper (robust to lists/scalars)
    def _agg_from_list(xs):
        if not xs:
            return float("nan")
        arr = np.array(xs, dtype=float)
        return float(np.nanmean(arr))

    # compute per-group aggregates
    groups_aggregated = {}
    for group, acc in group_acc.items():
        groups_aggregated[group] = {
            "avg_sum_reward": _agg_from_list(acc["sum_rewards"]),
            "avg_max_reward": _agg_from_list(acc["max_rewards"]),
            "pc_success": _agg_from_list(acc["successes"]) * 100 if acc["successes"] else float("nan"),
            "n_episodes": len(acc["sum_rewards"]),
            "video_paths": list(acc["video_paths"]),
            "skill_video_paths": list(acc["skill_video_paths"]),
            "skill_plot_paths": list(acc["skill_plot_paths"]),
            "skill_timeline_paths": list(acc["skill_timeline_paths"]),
            "skill_token_records": list(acc["skill_token_records"]),
            "skill_html_paths": list(acc["skill_html_paths"]),
            "motion_plan_paths": list(acc["motion_plan_paths"]),
        }

    # overall aggregates
    overall_agg = {
        "avg_sum_reward": _agg_from_list(overall["sum_rewards"]),
        "avg_max_reward": _agg_from_list(overall["max_rewards"]),
        "pc_success": _agg_from_list(overall["successes"]) * 100 if overall["successes"] else float("nan"),
        "n_episodes": len(overall["sum_rewards"]),
        "eval_s": time.time() - start_t,
        "eval_ep_s": (time.time() - start_t) / max(1, len(overall["sum_rewards"])),
        "video_paths": list(overall["video_paths"]),
        "skill_video_paths": list(overall["skill_video_paths"]),
        "skill_plot_paths": list(overall["skill_plot_paths"]),
        "skill_timeline_paths": list(overall["skill_timeline_paths"]),
        "skill_token_records": list(overall["skill_token_records"]),
        "skill_html_paths": list(overall["skill_html_paths"]),
        "motion_plan_paths": list(overall["motion_plan_paths"]),
    }

    return {
        "per_task": per_task_infos,
        "per_group": groups_aggregated,
        "overall": overall_agg,
    }


def main():
    init_logging()
    register_third_party_plugins()
    eval_main()


if __name__ == "__main__":
    main()
