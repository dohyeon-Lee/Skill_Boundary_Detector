#!/usr/bin/env python3
"""Resolve NewTask FT for a Stage-1 VSA with a frozen skill-only route.

Every architecture setting is inherited from the source checkpoint's
``config.json``; this resolver only selects the checkpoint, the new-task
dataset, Expert freezing, the skill-flow/visual-auxiliary loss probes, and the
optimizer schedule.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

from lerobot.configs.uv_fullskill import DUAL_BOTTLENECK_NAMES, UV_BSPLINE_SKILL_LABELS, UV_BSPLINE_SKILL_WOVIS_LABELS
from lerobot.utils.checkpoint_retention import validate_retention_mode
from lerobot.utils.gradient_checkpointing import parse_checkpointing

_HERE = Path(__file__).resolve()
_TRAIN_SKILLVLA = _HERE.parents[3]
sys.path.insert(0, str(_TRAIN_SKILLVLA.parent / "train_skills" / "src"))
from train_skills_config import (  # noqa: E402
    apply_droid_training_group,
    as_bool,
    as_list,
    load_stage1_component_config,
    print_shell,
    resolve_path,
    resolve_run_checkpoint,
    resolve_skillvla_dataset_run,
    resolve_selected_ft_data,
    resolve_transition_randomization,
    resolve_training_episodes,
    training_episode_suffix,
)

DEFAULT_CONFIG_PATH = _HERE.parent.parent / "vsa_ft_config.yaml"
OUTPUT_GROUP = "skillVLA_FT"
# Arch0--Arch3 share trainable parameters between the skill-only and deployed
# routes, so the frozen-core contract cannot hold for them.  Do not maintain a
# positive architecture-name allow-list here: Stage-1 keeps gaining new
# core-exit families, and their checkpoint contract is the source of truth.
_SHARED_ROUTE_ARCHITECTURES = frozenset(
    f"arch{number}" for number in range(4)
)


def _load_sibling(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_STAGE1 = _load_sibling(
    "stage1_train_config", _TRAIN_SKILLVLA / "PT/src/stage1_train_config.py"
)
_AUX = _load_sibling(
    "auxiliary_train_config",
    _TRAIN_SKILLVLA / "PT/src/auxiliary/auxiliary_train_config.py",
)
_at = _STAGE1._at


def _checkpoint_dir(project_root: Path, outputs_root: Path, value) -> Path:
    """``{run, checkpoint}`` (searched across output groups) or a legacy path string."""
    if isinstance(value, dict):
        path = resolve_run_checkpoint(outputs_root, "VSA", value, field="warm_start.vsa_checkpoint")
    else:
        path = Path(resolve_path(project_root, str(value).strip())) if str(value or "").strip() else None
    if path is None:
        raise ValueError("warm_start.vsa_checkpoint is required for NewTask FT.")
    if (path / "pretrained_model" / "config.json").is_file():
        path = path / "pretrained_model"
    for name in ("config.json", "model.safetensors", "policy_preprocessor.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"Incomplete VSA checkpoint, missing {name}: {path}")
    return path


def _checkpoint_run_and_step(checkpoint: Path) -> tuple[str, str]:
    # <run>/checkpoints/<step>/pretrained_model
    step_dir = checkpoint.parent
    if step_dir.parent.name != "checkpoints":
        raise ValueError(
            "warm_start.vsa_checkpoint must be <run>/checkpoints/<step>/pretrained_model, "
            f"got {checkpoint}."
        )
    step = step_dir.resolve().name if step_dir.name == "last" else step_dir.name
    return step_dir.parent.parent.name, _step_label(step)


def _step_label(step: str) -> str:
    """``170000`` -> ``170k`` (same convention as relabeled_85k); others unchanged."""
    if step.isdigit() and int(step) > 0 and int(step) % 1000 == 0:
        return f"{int(step) // 1000}k"
    return step


def _suffix(config: dict) -> str:
    run_config = config.get("run", {})
    if not isinstance(run_config, dict):
        raise ValueError("run must be a mapping.")
    unknown = set(run_config) - {"suffix", "common_suffix"}
    if unknown:
        raise ValueError(f"Unsupported run settings: {sorted(unknown)}.")
    suffixes = []
    for field in ("suffix", "common_suffix"):
        suffix = str(run_config.get(field, "") or "").strip().strip("_")
        if suffix and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", suffix) is None:
            raise ValueError(f"run.{field} contains unsupported characters.")
        if suffix and suffix not in suffixes:
            suffixes.append(suffix)
    return "_".join(suffixes)


def build_settings(config: dict, *, _allow_joint_adaptation: bool = False) -> dict:
    config = resolve_selected_ft_data(config)
    # This resolver and its launcher implement FT exclusively. Legacy snapshots
    # may still contain newtask_ft, but users need not repeat the mode in YAML.
    if config.get("stage1_component") != "VSA":
        raise ValueError("NewTask FT VSA requires stage1_component: VSA.")
    inherited_sections = {"architecture", "vision", "skill_flow", "termination_loss",
                          "cumulative_xyz_loss", "mask_actions_after_skill_end"} & set(config)
    if inherited_sections:
        raise ValueError(
            "NewTask FT inherits the model contract from the checkpoint; remove "
            f"{sorted(inherited_sections)} from the YAML."
        )
    project_root = Path(str(config["project_root"])).expanduser()
    dataset_root = project_root / str(config.get("dataset_root", "dataset"))
    outputs_root = project_root / str(config.get("outputs_root", "outputs"))

    checkpoint = _checkpoint_dir(
        project_root, outputs_root, _at(config, "warm_start", "vsa_checkpoint", default="")
    )
    source = json.loads((checkpoint / "config.json").read_text())
    label = str(source.get("architecture_label", "")).strip().lower()
    if label.endswith("_dgd"):
        label = label[:-4] + "_dGD"
    if source.get("type") != "skill_expert":
        raise ValueError(f"VSA checkpoint must be policy.type=skill_expert: {checkpoint}")
    if not label:
        raise ValueError(f"VSA checkpoint has no architecture_label: {checkpoint}")
    architecture_family = label.split("_", 1)[0]
    if architecture_family in _SHARED_ROUTE_ARCHITECTURES:
        raise ValueError(
            "NewTask FT requires a core-exit architecture with a separable "
            f"skill-only route; {label!r} belongs to the shared-route Arch0--Arch3 family."
        )
    if source.get("training_skill_source", "gt") != "gt":
        raise ValueError("NewTask FT requires a checkpoint trained with GT skills.")
    if source.get("skill_flow_latent_best_of_n_enabled", False):
        raise ValueError("NewTask FT does not support latent Best-of-N checkpoints.")

    dataset_source = str(_at(config, "dataset", "source"))
    skillvla_root = dataset_root / str(
        _at(config, "dataset", "skillvla_root", default="skillvla_dataset")
    )
    run_tag, dataset_relabeled = resolve_skillvla_dataset_run(
        skillvla_root / dataset_source,
        str(_at(config, "dataset", "run")),
        _at(config, "dataset", "relabeled", default=""),
    )
    dataset_dir = skillvla_root / dataset_source / run_tag / "skillvla"
    episodes = resolve_training_episodes(config, dataset_dir)
    contract = _STAGE1._read_dataset_contract(dataset_dir, run_tag)

    # --- new dataset vs. frozen checkpoint contract --------------------------
    mismatches = []
    if source.get("skill_fsq_levels") != contract["levels"]:
        mismatches.append(
            f"skill_fsq_levels: checkpoint={source.get('skill_fsq_levels')}, dataset={contract['levels']}"
        )
    if str(source.get("proprio_grounding", "none")) != contract["proprio_grounding"]:
        mismatches.append(
            f"proprio_grounding: checkpoint={source.get('proprio_grounding')!r}, "
            f"dataset={contract['proprio_grounding']!r}"
        )
    for feature, key, group in (
        ("observation.state", "state_dim", "input_features"),
        ("action", "action_dim", "output_features"),
    ):
        saved = _at(source, group, feature, "shape")
        if saved is not None and int(saved[0]) != contract[key]:
            mismatches.append(f"{feature} dim: checkpoint={saved[0]}, dataset={contract[key]}")
    if mismatches:
        raise ValueError("NewTask FT dataset/checkpoint mismatch: " + "; ".join(mismatches))
    _AUX.newtask_ft_code_space_id(
        source,
        checkpoint,
        dataset_dir.parent,
        verify_fsq_source=as_bool(_at(config, "fsq", "verify_source", default=True)),
    )
    needs_focus_uv = _STAGE1.requires_focus_uv(
        label, foveated_vision_enabled=bool(source.get("foveated_vision_enabled", False))
    )
    if needs_focus_uv and contract["focus_uv_path"] is None:
        raise FileNotFoundError(
            f"{label} needs skill_focus_uv.npz in the new-task dataset "
            f"({dataset_dir.parent}); rebuild it with focus_uv.enabled=true."
        )
    if needs_focus_uv and contract["focus_uv_normalization"] != "minus_one_to_one":
        raise ValueError(
            f"{label} requires skill_focus_uv_normalization='minus_one_to_one', got "
            f"{contract['focus_uv_normalization']!r}."
        )

    dino_model = _STAGE1._local_model_path(project_root, str(source["dino_model_path"]))
    tokenizer = _STAGE1._local_model_path(project_root, str(source["tokenizer_path"]))
    fsq_path = dataset_dir.parent / "FSQ.pt"
    if not dino_model.is_dir():
        raise FileNotFoundError(f"DINO model not found: {dino_model}")
    if not fsq_path.is_file():
        raise FileNotFoundError(f"FSQ checkpoint not found: {fsq_path}")

    adaptation = config.get("adaptation", {}) or {}
    if not isinstance(adaptation, dict):
        raise ValueError("adaptation must be a mapping.")
    legacy_keys = {
        "train_dino", "dino_lr_scale", "unfreeze_action_head", "full_unfreeze", "dsbc",
    }
    unknown_adaptation = set(adaptation) - ({"skill_flow_loss", "freeze_expert", "freeze_skill_core", "train_skill_prefix_only", "train_bridge_layers_and_head", "visual_aux_loss", "termination_loss"} | legacy_keys)
    if unknown_adaptation:
        raise ValueError(
            f"Unsupported adaptation settings: {sorted(unknown_adaptation)}. "
            "Standalone VSA FT exposes adaptation.full_unfreeze, adaptation.train_dino, adaptation.dino_lr_scale, "
            "adaptation.skill_flow_loss, adaptation.freeze_expert "
            "adaptation.freeze_skill_core, adaptation.train_skill_prefix_only, adaptation.train_bridge_layers_and_head, adaptation.visual_aux_loss and adaptation.termination_loss."
        )

    skill_flow_loss = as_bool(adaptation.get("skill_flow_loss", False))
    freeze_expert = as_bool(adaptation.get("freeze_expert", False))
    freeze_skill_core = as_bool(adaptation.get("freeze_skill_core", False))
    train_skill_prefix_only = as_bool(adaptation.get("train_skill_prefix_only", False))
    train_bridge_layers_and_head = as_bool(adaptation.get("train_bridge_layers_and_head", False))
    if train_skill_prefix_only and (
        _allow_joint_adaptation or freeze_expert or freeze_skill_core or train_bridge_layers_and_head
        or as_bool(adaptation.get("full_unfreeze", False))
        or config.get("skillvla_backbone", "pi05") != "pi05"
        or label not in (*UV_BSPLINE_SKILL_LABELS, *DUAL_BOTTLENECK_NAMES)
    ):
        raise ValueError("adaptation.train_skill_prefix_only requires standalone pi05 independent-planner FT without other Expert freezing modes.")
    if train_bridge_layers_and_head and (
        _allow_joint_adaptation or freeze_expert or freeze_skill_core
        or as_bool(adaptation.get("full_unfreeze", False))
    ):
        raise ValueError("adaptation.train_bridge_layers_and_head requires standalone FT without other Expert freezing modes.")
    if freeze_skill_core and (
        freeze_expert or _allow_joint_adaptation
        or label not in (*UV_BSPLINE_SKILL_LABELS, *DUAL_BOTTLENECK_NAMES)
    ):
        raise ValueError("adaptation.freeze_skill_core requires standalone independent-planner FT and freeze_expert=false.")
    visual_aux_loss = as_bool(adaptation.get("visual_aux_loss", True))
    termination_loss = as_bool(adaptation.get("termination_loss", True))
    # Retain the checkpoint's integrated termination head for evaluation.
    # The FT toggle changes only its supervision, not the model architecture.
    vlm_termination_loss_weight = 1.0 if termination_loss else 0.0
    uses_bspline_plan = label in _STAGE1.BSPLINE_ARCH_LABELS
    skill_loss_kind = "bspline" if uses_bspline_plan else "flow"
    if _allow_joint_adaptation:
        if freeze_expert:
            raise ValueError("adaptation.freeze_expert is supported only by standalone VSA FT.")
        # Joint owns these choices and reuses this resolver only for the VSA
        # checkpoint/dataset contract. They are intentionally absent from the
        # standalone VSA YAML.
        train_dino = as_bool(adaptation.get("train_dino", False))
        dino_lr_scale = float(adaptation.get("dino_lr_scale", 1.0))
        unfreeze_action_head = as_bool(adaptation.get("unfreeze_action_head", False))
        unfreeze_skill_layers = False
        full_unfreeze = as_bool(adaptation.get("full_unfreeze", False))
        dsbc_enabled = as_bool(adaptation.get("dsbc", False))
        if full_unfreeze and unfreeze_action_head:
            raise ValueError(
                "adaptation.full_unfreeze already trains the action head; set only one of "
                "full_unfreeze / unfreeze_action_head."
            )
    else:
        # Preserve old default-valued config snapshots, but reject removed
        # standalone choices instead of silently changing their behavior.
        fixed_defaults = {
            "unfreeze_action_head": False,
            "dsbc": False,
        }
        for key, expected in fixed_defaults.items():
            if key not in adaptation:
                continue
            actual = float(adaptation[key]) if key == "dino_lr_scale" else as_bool(adaptation[key])
            if actual != expected:
                raise ValueError(
                    f"adaptation.{key} is no longer a standalone VSA FT choice; "
                    f"remove it (fixed value: {expected!r})."
                )
        train_dino = as_bool(adaptation.get("train_dino", True))
        dino_lr_scale = float(adaptation.get("dino_lr_scale", 1.0))
        full_unfreeze = as_bool(adaptation.get("full_unfreeze", False))
        if full_unfreeze and (freeze_expert or freeze_skill_core):
            raise ValueError("adaptation.full_unfreeze cannot be combined with freeze_expert or freeze_skill_core.")
        # Keep the historical unfrozen skill-loss variant, but explicit Expert
        # freezing takes precedence. Frozen layers/heads still backpropagate
        # auxiliary loss into their trainable visual inputs and bridges.
        unfreeze_action_head = not full_unfreeze and not train_skill_prefix_only and (train_bridge_layers_and_head or freeze_skill_core or (skill_flow_loss and not freeze_expert))
        unfreeze_skill_layers = skill_flow_loss and not freeze_expert and not freeze_skill_core and not full_unfreeze and not train_bridge_layers_and_head and not train_skill_prefix_only
        dsbc_enabled = False

    if (freeze_expert or freeze_skill_core or train_bridge_layers_and_head) and skill_flow_loss and label in UV_BSPLINE_SKILL_WOVIS_LABELS:
        # No skill-side visual bridge survives in these planners, and all
        # remaining parameters on the fullskill route are frozen. Resolve the
        # effective switch before targets, loss activation and run naming.
        print(
            f"{label}: adaptation.skill_flow_loss=true -> false automatically: "
            "the fullskill core is frozen and the fullskill route has no visual input "
            "or trainable parameters.",
            file=sys.stderr,
        )
        skill_flow_loss = False

    if skill_flow_loss and not (source.get("skill_flow_enabled", False) or uses_bspline_plan):
        raise ValueError(
            "adaptation.skill_flow_loss=true requires a checkpoint with skill_flow_enabled=true "
            "or a Fullskill Bspline plan."
        )
    skill_flow_active = bool(
        (freeze_expert or unfreeze_action_head or full_unfreeze or train_skill_prefix_only)
        and skill_flow_loss
        and (source.get("skill_flow_enabled", False) or uses_bspline_plan)
    )
    if skill_flow_active and not uses_bspline_plan:
        # The skill-flow loss returns, so the new dataset must fit the checkpoint's trajectory horizon.
        horizon = int(source.get("skill_flow_max_length", 0) or 0)
        if source.get("skill_flow_target", "canonical") == "canonical" and (
            contract["skill_observed_max_length"] > horizon
        ):
            raise ValueError(
                "The new dataset's longest skill does not fit the checkpoint's skill-flow horizon: "
                f"dataset={contract['skill_observed_max_length']}, checkpoint={horizon}."
            )
    if dino_lr_scale <= 0:
        raise ValueError("adaptation.dino_lr_scale must be positive.")

    transition_jitter = resolve_transition_randomization(
        config, contract, checkpoint_policy=source,
    )

    checkpoint_archive = str(_at(config, "training", "checkpoint_archive", default=""))
    keep_checkpoints = _at(config, "training", "keep_checkpoints", default=-1)
    protect_checkpoints = _at(config, "training", "protect_checkpoints", default=[])
    if checkpoint_archive not in ("", "scratch", "scratch2"):
        raise ValueError("training.checkpoint_archive must be empty, scratch, or scratch2.")
    protect_checkpoints = validate_retention_mode(
        keep_checkpoints, protect_checkpoints, checkpoint_archive, "skill_expert",
    )

    steps = int(_at(config, "training", "schedule", "steps", default=20000))
    scheduler_mode = str(
        _at(config, "training", "schedule", "lr_mode", default="warmup_constant")
    ).strip().lower()
    warmup_steps = int(_at(config, "training", "schedule", "warmup_steps", default=500))
    decay_steps = int(_at(config, "training", "schedule", "lr_decay_steps", default=steps))
    batch_size = int(_at(config, "training", "dataloader", "batch_size", default=32))
    num_workers = int(_at(config, "training", "dataloader", "workers", default=8))
    # Keep worker startup/reuse operational defaults out of the public YAML.
    # Explicit values in historical snapshots still restore their old behavior.
    persistent_workers = as_bool(_at(config, "training", "dataloader", "persistent_workers", default=num_workers > 0))
    worker_context = str(_at(config, "training", "dataloader", "multiprocessing_context", default="spawn" if num_workers > 0 else "") or "").strip()
    prefetch_factor = int(_at(config, "training", "dataloader", "prefetch_factor", default=4))
    if worker_context not in {"", "spawn", "fork", "forkserver"}:
        raise ValueError("training.dataloader.multiprocessing_context must be spawn|fork|forkserver.")
    if num_workers < 0 or prefetch_factor < 1 or (persistent_workers and num_workers == 0):
        raise ValueError("Invalid FT dataloader settings; persistent_workers requires workers > 0.")
    num_gpus = int(_at(config, "training", "dataloader", "gpus", default=1))
    if min(steps, batch_size, num_gpus, decay_steps) <= 0 or warmup_steps < 0:
        raise ValueError("Invalid training schedule/dataloader values.")
    if scheduler_mode not in {"cosine_decay", "warmup_constant"}:
        raise ValueError("training.schedule.lr_mode must be cosine_decay or warmup_constant.")
    debug_every = int(_at(config, "training", "vsa_debug", "every", default=0))
    debug_initial = [int(v) for v in as_list(_at(config, "training", "vsa_debug", "initial", default=[]))]
    if debug_every < 0 or any(v <= 0 for v in debug_initial):
        raise ValueError("training.vsa_debug values must be non-negative/positive.")
    periodic = range(debug_every, steps + 1, debug_every) if debug_every > 0 else ()
    debug_schedule = sorted(set(debug_initial).union(periodic))
    checkpoint_global, checkpoint_streams = parse_checkpointing(
        _at(config, "training", "gradient_checkpointing", default=False)
    )

    source_run, source_step = _checkpoint_run_and_step(checkpoint)
    run_name = f"{source_run}_{source_step}_{dataset_source}_ft_bs{batch_size}"
    if _allow_joint_adaptation:
        if train_dino:
            run_name += "_dino"
        if unfreeze_action_head:
            run_name += "_head"
        if full_unfreeze:
            run_name += "_full"
        if (unfreeze_action_head or full_unfreeze) and not skill_flow_loss and source.get("skill_flow_enabled", False):
            run_name += "_noskill"
        if dsbc_enabled:
            run_name += "_dsbc"
    elif train_skill_prefix_only:
        run_name += "_skillprefix"
        if skill_flow_loss:
            run_name += "_skillbspline" if uses_bspline_plan else "_skillflow"
    elif train_bridge_layers_and_head:
        run_name += "_bridgehead"
        if skill_flow_loss:
            run_name += "_skillbspline" if uses_bspline_plan else "_skillflow"
    elif full_unfreeze:
        run_name += "_full"
        if skill_flow_loss:
            run_name += "_skillbspline" if uses_bspline_plan else "_skillflow"
    elif freeze_skill_core:
        run_name += "_skillcore"
        if skill_flow_loss:
            run_name += "_skillbspline" if uses_bspline_plan else "_skillflow"
    elif freeze_expert:
        run_name += "_frozenexpert"
        if skill_flow_loss:
            run_name += "_skillbspline" if uses_bspline_plan else "_skillflow"
    elif skill_flow_loss:
        run_name += "_skillbspline" if uses_bspline_plan else "_skillflow"
    if not visual_aux_loss:
        run_name += "_novisaux"
    if source.get("vlm_termination_enabled", False) and not termination_loss:
        run_name += "_notermloss"
    run_name += training_episode_suffix(config, episodes)
    suffix = _suffix(config)
    if suffix:
        run_name += f"_{suffix}"
    if len(run_name) > 240 and config.get('dataset', {}).get('episode_ids'):
        # Long inherited PT names must still leave room for explicit selection
        # identity. Retain both ends and bind the full name with a fingerprint.
        import hashlib
        digest = hashlib.sha256(run_name.encode()).hexdigest()[:10]
        run_name = f'{run_name[:156]}_run{digest}_{run_name[-64:]}'
    elif len(run_name) > 240:
        # Preserve the source model's trailing architecture probes and the FT
        # recipe. Bind the omitted middle to a digest so long PT names remain
        # distinct without requiring a manually maintained output alias.
        import hashlib
        digest = hashlib.sha256(run_name.encode()).hexdigest()[:10]
        prefix = run_name[:64].rsplit('_', 1)[0]
        suffix = run_name[-148:].split('_', 1)[-1]
        run_name = f'{prefix}_run{digest}_{suffix}'
    if len(run_name) > 240:
        raise ValueError(f"Run name exceeds the filesystem limit ({len(run_name)} chars): {run_name}")

    settings = apply_droid_training_group(config, {
        "project_root": project_root,
        "lerobot_root": project_root / "lerobot",
        "skillvla_dataset_dir": dataset_dir,
        "dataset_episodes": json.dumps(episodes, separators=(',', ':')),
        "dataset_relabeled": dataset_relabeled,
        "repo_id": f"dohyeon/{dataset_source}",
        "vsa_checkpoint_path": checkpoint,
        "architecture_label": label,
        # Both supported action experts (gemma_300m / gemma_2b) have 18 layers.
        # The model's actual connection predicate resolves the new mode;
        # the split count alone does not describe sparse `_last` connections.
        "trainable_expert_layers": (18 - int(source.get("visual_bridge_last_n_layers", 1)) if train_skill_prefix_only else "auto" if train_bridge_layers_and_head else 0 if freeze_expert else 18 if full_unfreeze or unfreeze_skill_layers else int(source.get("visual_bridge_last_n_layers", 1))
                                   + int(freeze_skill_core and label in UV_BSPLINE_SKILL_LABELS
                                         and label not in UV_BSPLINE_SKILL_WOVIS_LABELS)),
        "fsq_path": fsq_path,
        "dino_model_path": dino_model,
        "tokenizer_path": tokenizer,
        "freeze_vision_encoder": not train_dino,
        "freeze_expert": freeze_expert,
        "vsa_top_crop_enabled": as_bool(source.get("vsa_top_crop_enabled", False)),
        "vsa_top_crop_zoom": float(source.get("vsa_top_crop_zoom", 1.1)),
        "bspline_gripper_action": as_bool(source.get("bspline_gripper_action", False)),
        "freeze_skill_core": freeze_skill_core,
        "train_skill_prefix_only": train_skill_prefix_only,
        "train_bridge_layers_and_head": train_bridge_layers_and_head,
        "unfreeze_action_head": unfreeze_action_head,
        "unfreeze_skill_layers": unfreeze_skill_layers,
        "full_unfreeze": full_unfreeze,
        "skill_flow_loss": skill_flow_loss,
        "skill_flow_active": skill_flow_active,
        "visual_aux_loss": visual_aux_loss,
        "termination_loss": termination_loss,
        "vlm_termination_loss_weight": vlm_termination_loss_weight,
        "skill_loss_kind": skill_loss_kind,
        "dsbc_enabled": dsbc_enabled,
        "dino_lr_scale": dino_lr_scale,
        "transition_jitter_pmax": transition_jitter["jitter_pmax"],
        "transition_jitter_pmax_percent": transition_jitter["jitter_pmax_percent"],
        "transition_jitter_preserve_gripper": transition_jitter["jitter_preserve_gripper"],
        "transition_jitter_early_start_pmax": transition_jitter["jitter_early_start_pmax"],
        "transition_jitter_late_start_pmax": transition_jitter["jitter_late_start_pmax"],
        "transition_jitter_early_end_pmax": transition_jitter["jitter_early_end_pmax"],
        "transition_jitter_late_end_pmax": transition_jitter["jitter_late_end_pmax"],
        "transition_jitter_distribution": transition_jitter["jitter_distribution"],
        "gradient_checkpointing": checkpoint_global,
        **{name + "_checkpointing": json.dumps(checkpoint_global if value is None else value)
           for name, value in checkpoint_streams.items()},
        "vsa_debug_schedule": "[" + ",".join(str(v) for v in debug_schedule) + "]",
        "lr": float(_at(config, "training", "optimizer", "base_lr", default=2.5e-5)) * num_gpus,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "dataloader_persistent_workers": persistent_workers,
        "dataloader_multiprocessing_context": worker_context,
        "dataloader_prefetch_factor": prefetch_factor,
        "num_gpus": num_gpus,
        "steps": steps,
        "scheduler_mode": scheduler_mode,
        "scheduler_warmup_steps": warmup_steps,
        "scheduler_decay_steps": decay_steps,
        "log_freq": int(_at(config, "training", "schedule", "log_every", default=100)),
        "save_freq": int(_at(config, "training", "schedule", "save_every", default=2000)),
        "checkpoint_archive": checkpoint_archive,
        "keep_checkpoints": keep_checkpoints,
        "protect_checkpoints": json.dumps(protect_checkpoints, separators=(",", ":")),
        "run_name": run_name,
        "output_dir": outputs_root / OUTPUT_GROUP / "VSA" / run_name,
        "wandb_enable": as_bool(_at(config, "logging", "wandb", "enable", default=True)),
        "wandb_project": str(_at(config, "logging", "wandb", "project", default="VLA_NewTask_FT")),
        "train_partition": ",".join(as_list(config.get("train_partition", ["big"]))) or "big",
        "train_qos": str(config.get("train_qos", "big_qos")),
        "train_gres": str(_at(config, "slurm", "gres", default="gpu:1")),
        "train_cpus_per_task": int(_at(config, "slurm", "cpus", default=16)),
        "train_mem": str(_at(config, "slurm", "memory", default="128G")),
        "train_time": str(_at(config, "slurm", "time", default="48:00:00")),
        "train_nodelist": str(config.get("train_nodelist", "")),
        "train_exclude_nodes": ",".join(as_list(config.get("train_exclude_nodes", []))),
    }, dataset_dir, run_key='run_name', output_key='output_dir')
    from skillvla_backend import finalize
    if config.get('skillvla_backbone', 'pi05').startswith('groot_'):
        depth = int(source['groot_native_settings']['expert_layers'])
        settings['trainable_expert_layers'] = (0 if freeze_expert else depth // 2
                                              if freeze_skill_core else depth)
    settings['pi_base'] = checkpoint if config.get('skillvla_backbone', 'pi05') == 'pi05' else project_root / str(config['warm_start']['pi_base'])
    return finalize(config, settings)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--shell", action="store_true")
    args = parser.parse_args()
    settings = build_settings(load_stage1_component_config(args.config))
    if args.shell:
        print_shell(settings)
    else:
        for key, value in settings.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
