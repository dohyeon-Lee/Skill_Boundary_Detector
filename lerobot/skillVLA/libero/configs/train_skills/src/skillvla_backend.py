"""Shared PT/FT backbone selection; pi0.5 remains the default for old snapshots."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

BACKBONES = ("pi05", "groot_integrate", "groot_seperate")

# Audited against the completed general GR00T PT/FT run
# bs16_libero_90_full_full_lab_lr_n1_7_lerobot (including saved optimizer groups).
GROOT_LAB_OPTIMIZER = dict(base_lr=1.6e-5, betas=[0.9, 0.999], eps=1e-8,
                         weight_decay=1e-5, grad_clip_norm=1.0)


def prepare_training(config, path):
    """Apply the GR00T recipe after component overrides, before resolution.

    Kept in the shared common YAML so submission snapshots freeze these values
    along with the backbone selection. Old snapshots use the audited defaults.
    """
    ft = "FT" in Path(path).parts
    overrides = config.get("groot_training", {})
    training = config.setdefault("training", {})
    training.setdefault("optimizer", {}).update({**GROOT_LAB_OPTIMIZER, **overrides.get("optimizer", {})})
    training.setdefault("schedule", {}).update({"lr_mode": "warmup_constant", "warmup_steps": 500 if ft else 1000,
                                               **overrides.get("schedule", {})})
    config["groot_optimizer_grouping"] = "native_n17"


def backend(config):
    value = config.get("skillvla_backbone", "pi05")
    if value not in BACKBONES:
        raise ValueError(f"skillvla_backbone must be one of {BACKBONES}, got {value!r}")
    return value


def prepare(config, path):
    selected = backend(config)
    if selected == "pi05" or not config.get("stage1_component"):
        return config
    config = copy.deepcopy(config)
    prepare_training(config, path)
    root = Path(config["project_root"])
    warm = config.setdefault("warm_start", {})
    warm["pi_base"] = warm.get("groot_base", "models/groot_n1_7_base")
    if "FT" not in Path(path).parts:
        return config
    component = config["stage1_component"]
    key = "vsa_checkpoint" if component == "VSA" else "predictor_checkpoint"
    override = warm.get("backend_sources", {}).get(selected, {}).get(key)
    if override is None:
        # Derive the PT run from its actual recipe, including crop/gripper probes.
        pt = root / "lerobot/skillVLA/libero/configs/train_skillVLA/PT"
        if component == "VSA":
            resolver, recipe = pt / "src/stage1_train_config.py", pt / "VSA/vsa_train_config.yaml"
        else:
            resolver, recipe = pt / "src/auxiliary/auxiliary_train_config.py", pt / "Predictor/predictor_train_config.yaml"
        spec = importlib.util.spec_from_file_location("_groot_pt_selector_" + component, resolver)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cfg = module.load_stage1_component_config(recipe)
        cfg["skillvla_backbone"] = selected
        cfg["warm_start"]["pi_base"] = warm["pi_base"]
        settings = module.build_settings(cfg)
        override = {"run": settings.get("pt_run_name", settings.get("run_name")), "checkpoint": "100000"}
    from train_skills_config import resolve_run_checkpoint
    warm[key] = str(resolve_run_checkpoint(root / config["outputs_root"], component, override, field=f"warm_start.{selected}.{key}"))
    source = json.loads((Path(warm[key]) / "config.json").read_text())
    if source.get("skillvla_backbone", "pi05") != selected:
        raise ValueError(f"Selected {selected}, but {warm[key]} belongs to {source.get('skillvla_backbone', 'pi05')}")
    if component == "VSA":
        config["groot_uv_conditioning"] = source.get("groot_uv_conditioning", "attention")
        config["groot_training_revision"] = source.get("groot_training_revision", "legacy_v0")
        config["groot_native_settings"] = source.get("groot_native_settings", {})
        config["groot_bridge"] = {"mode": source.get("groot_bottleneck_bridge", "native"),
                                  "heads": source.get("groot_bridge_heads", 8),
                                  "gate_init": source.get("groot_bridge_gate_init", 0.01)}
    return config


def runpod_training(config, settings):
    """Apply frozen RunPod execution geometry after native identity/LR resolution.

    Keeping the source recipe's batch for naming preserves run directories,
    warm-start selectors and retention monitoring. Only runtime values change.
    The source LR is already the effective LR, including any native GPU scaling.
    """
    value = config.get('_runpod_training')
    if value is None:
        return settings
    if config.get('server') != 'runpod':
        raise ValueError('_runpod_training is only valid in a frozen RunPod recipe')
    gpus, batch, global_batch = (value[k] for k in ('gpu_count', 'batch_size', 'global_batch_size'))
    if any(type(n) is not int or n <= 0 for n in (gpus, batch, global_batch)):
        raise ValueError('Invalid RunPod training geometry')
    lr = float(value['lr'])
    if (batch * gpus != global_batch or settings['num_gpus'] != gpus
            or not math.isfinite(lr) or lr <= 0):
        raise ValueError('RunPod training geometry does not preserve the source batch/LR')
    settings.update(batch_size=batch, lr=lr)
    return settings


def finalize(config, settings, *, run_key="run_name", output_key="output_dir"):
    selected = backend(config)
    settings["skillvla_backbone"] = selected
    if selected == "pi05":
        return runpod_training(config, settings)
    optimizer = {**GROOT_LAB_OPTIMIZER, **config.get("training", {}).get("optimizer", {})}
    # General GR00T uses an explicit LR, without SkillVLA's GPU-count scaling.
    settings["lr"] = optimizer["base_lr"]
    for name in ("betas", "eps", "weight_decay", "grad_clip_norm"):
        settings["optimizer_" + name] = optimizer[name]
    settings["groot_optimizer_grouping"] = config.get("groot_optimizer_grouping", "native_n17")
    if config.get("stage1_component") == "VSA":
        settings["groot_use_bf16"] = config.get("groot_training", {}).get("use_bf16", False)
        mode = config.get("groot_uv_conditioning", config.get("groot_training", {}).get("uv_conditioning", "attention"))
        if mode not in {"attention", "attention_ffn"}:
            raise ValueError("groot_training.uv_conditioning must be attention|attention_ffn")
        settings["groot_uv_conditioning"] = mode
        bridge = config.get("groot_bridge", config.get("groot_training", {}).get("bridge", {}))
        if set(bridge) - {"mode", "heads", "gate_init"}:
            raise ValueError("groot_training.bridge supports mode, heads and gate_init")
        settings["groot_bottleneck_bridge"] = bridge.get("mode", "native")
        settings["groot_bridge_heads"] = bridge.get("heads", 8)
        settings["groot_bridge_gate_init"] = bridge.get("gate_init", 0.01)
        if settings["groot_bottleneck_bridge"] not in {"native", "gated"}:
            raise ValueError("groot_training.bridge.mode must be native|gated")
        revision = config.get("groot_training_revision", "pi05_aligned_v1")
        settings["groot_training_revision"] = revision
        if revision == "pi05_aligned_v1":
            native = json.loads((Path(settings["pi_base"]) / "config.json").read_text())
            processor = json.loads((Path(settings["pi_base"]) / "processor_config.json").read_text())["processor_kwargs"]
            if not processor["use_albumentations"]:
                raise ValueError("GR00T aligned SkillVLA requires the native albumentations processor assets")
            if settings.get("vsa_top_crop_enabled") in (True, "true"):
                raise ValueError("GR00T uses checkpoint-native cropping; disable the extra pi0.5 Top zoom")
            actual = {
                "expert_layers": native["diffusion_model_cfg"]["num_layers"],
                "early_expert_layers": native["diffusion_model_cfg"]["num_layers"] // 2,
                "vlm_layers": native["select_layer"],
                "vl_frontend_layers": native["vl_self_attention_cfg"]["num_layers"],
                "max_action_dim": native["max_action_dim"],
                "max_state_dim": native["max_state_dim"],
                "inference_steps": native["num_inference_timesteps"],
                "timestep_buckets": native["num_timestep_buckets"],
                "noise_beta_alpha": native["noise_beta_alpha"],
                "noise_beta_beta": native["noise_beta_beta"],
                "noise_s": native["noise_s"],
                "flow_convention": "noise_at_zero",
                "image_processing": {key: processor[key] for key in (
                    "use_albumentations", "shortest_image_edge", "crop_fraction", "image_target_size",
                    "image_crop_size", "letter_box_transform")},
            }
            overrides = config.get("groot_training", {})
            unknown = set(overrides) - {"use_bf16", "uv_conditioning", "optimizer", "schedule", "bottleneck", "native", "bridge"}
            if unknown:
                raise ValueError(f"Unsupported groot_training settings: {sorted(unknown)}")
            for key, value in overrides.get("native", {}).items():
                if key not in actual or value != actual[key]:
                    raise ValueError(f"groot_training.native.{key} must match pretrained GR00T: {actual.get(key)!r}")
            settings["groot_native_settings"] = json.dumps(actual, separators=(",", ":"))
            settings["num_inference_steps"] = actual["inference_steps"]
            for key, value in overrides.get("bottleneck", {}).items():
                if key not in {"tokens", "width", "heads"}:
                    raise ValueError(f"Unsupported groot_training.bottleneck setting: {key}")
                settings["visual_bottleneck_" + key] = value
        else:
            settings["groot_native_settings"] = json.dumps(config.get("groot_native_settings", {}), separators=(",", ":"))
    name = settings[run_key]
    if selected not in name:
        name = name.replace("pi05vlm_9_9_noproprio", selected)
        if selected not in name:
            name += "_" + selected
    if settings.get("groot_uv_conditioning") == "attention_ffn" and not name.endswith("_uvffn"):
        name += "_uvffn"
    if settings.get("groot_training_revision") == "pi05_aligned_v1" and "_aligned1" not in name:
        name += "_aligned1"
    if settings.get("groot_bottleneck_bridge") == "gated":
        gate = format(float(settings["groot_bridge_gate_init"]), ".6g").replace(".", "p")
        name += f"_gatedbridge_h{settings['groot_bridge_heads']}_g{gate}"
        if not settings.get("bspline_gripper_action", False):
            name += "_proprio8"
    if len(name) > 230:
        digest = hashlib.sha256(name.encode()).hexdigest()[:10]
        name = name[:65] + "_run" + digest + "_" + name[-120:] + "_" + selected
    settings[run_key] = name
    settings[output_key] = Path(settings[output_key]).parent / name
    settings["groot_base_path"] = settings["pi_base"]
    processor = Path(settings["pi_base"]) / "processor"
    if processor.is_dir():
        # Remote launchers scan resolved inputs, including nested processor
        # assets when the destination already has the base weight directory.
        settings["groot_processor_path"] = processor
    return runpod_training(config, settings)


def freeze_ft_source(path):
    """Pin auto-derived PT selectors in the private submission snapshot only."""
    from train_skills_config import load_stage1_component_config
    import yaml
    path = Path(path)
    if '.config_snapshots' not in path.parts:
        raise ValueError('FT source pinning only writes private submission snapshots')
    config = load_stage1_component_config(path)
    selected = backend(config)
    if selected == 'pi05' or config.get('stage1_component') not in {'VSA', 'Predictor'}:
        return
    key = 'vsa_checkpoint' if config['stage1_component'] == 'VSA' else 'predictor_checkpoint'
    source = Path(config['warm_start'][key])
    checkpoint = source.parent
    run = checkpoint.parent.parent.name
    raw = yaml.safe_load(path.read_text())
    sources = raw.setdefault('warm_start', {}).setdefault('backend_sources', {})
    sources.setdefault(selected, {})[key] = {'run': run, 'checkpoint': checkpoint.name}
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-ft-source', type=Path, required=True)
    freeze_ft_source(parser.parse_args().freeze_ft_source)
