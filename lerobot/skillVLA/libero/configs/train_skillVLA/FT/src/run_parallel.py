"""Freeze and preflight enabled FT recipes before submitting any job."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys
import uuid

import yaml

FT = Path(__file__).resolve().parents[1]
CONFIGS = FT.parents[1]
ROOT = CONFIGS.parents[3]
sys.path.insert(0, str(ROOT))
COMPONENTS = {
    "pi05": (CONFIGS / "train_pi05/FT", "pi05_FT_config.yaml", "TRAIN_PI05_CONFIG",
             CONFIGS / "train_pi05/PT/src/train_pi05_config.py"),
    "vsa": (FT / "VSA", "vsa_ft_config.yaml", "NEWTASK_FT_VSA_CONFIG",
            FT / "VSA/src/newtask_ft_vsa_config.py"),
    "predictor": (FT / "Predictor", "predictor_ft_config.yaml", "SKILL_AUX_TRAIN_CONFIG",
                  FT.parent / "PT/src/auxiliary/auxiliary_train_config.py"),
}


def merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def read_yaml(path):
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def target_args(value):
    """Reuse the native launchers' destinations; never evaluate shell fragments."""
    if isinstance(value, bool):
        raise ValueError("parallel_training target must be slurm, yonsei, runpod or a Slurm job ID")
    value = str(value).strip()
    if value == "slurm":
        return []
    if value in {"yonsei", "runpod"}:
        return ["--" + value]
    if re.fullmatch(r"[1-9][0-9]*", value):
        return ["--" + value]
    raise ValueError(f"Invalid parallel_training target {value!r}; use slurm, yonsei, runpod or a job ID")


def training_destinations(common):
    destinations = common.get("parallel_training", {})
    if not isinstance(destinations, dict) or set(destinations) != set(COMPONENTS):
        raise ValueError("parallel_training must specify pi05, vsa and predictor")
    for name, entry in destinations.items():
        field = f"parallel_training.{name}"
        if not isinstance(entry, dict) or set(entry) - {"enabled", "target", "slurm", "gradient_checkpointing"}:
            raise ValueError(f"{field} accepts enabled, target, slurm and gradient_checkpointing")
        if type(entry.get("enabled", True)) is not bool:
            raise ValueError(f"{field}.enabled must be true or false")
        if not entry.get("enabled", True):
            continue
        target_args(entry.get("target"))
        if not isinstance(entry.get("slurm", {}), dict):
            raise ValueError(f"{field}.slurm must be a mapping")
        if "gradient_checkpointing" not in entry:
            continue
        value = entry["gradient_checkpointing"]
        if isinstance(value, bool):
            continue
        if name == "predictor":
            if (not isinstance(value, dict) or set(value) - {"llm", "vision"}
                    or any(type(flag) is not bool for flag in value.values())):
                raise ValueError(f"{field}.gradient_checkpointing requires a bool or {{llm: bool, vision: bool}}")
        else:
            module = "pi05_checkpointing.py" if name == "pi05" else "gradient_checkpointing.py"
            parser = runpy.run_path(str(ROOT / "lerobot/src/lerobot/utils" / module))
            try:
                parser["checkpointing_components" if name == "pi05" else "parse_checkpointing"](value)
            except ValueError as error:
                raise ValueError(f"{field}.gradient_checkpointing: {error}") from error
    active = {name: destinations[name] for name in COMPONENTS if destinations[name].get("enabled", True)}
    if not active:
        raise ValueError("parallel_training must enable at least one component")
    return active


def apply_training_overrides(common, name, config):
    """Pin per-job runtime settings after component defaults have been merged."""
    result = deepcopy(config)
    entry = common["parallel_training"][name]
    result["slurm"] = merge(result.get("slurm", {}), entry.get("slurm", {}))
    if "gradient_checkpointing" in entry:
        result.setdefault("training", {})["gradient_checkpointing"] = deepcopy(entry["gradient_checkpointing"])
    return result


def pi05_recipe(common, component):
    data = common["dataset"]
    selector = common.get("warm_start", {}).get("pi05_checkpoint")
    if not isinstance(selector, dict) or set(selector) - {"run", "checkpoint", "outputs_root"}:
        raise ValueError("warm_start.pi05_checkpoint requires {run, checkpoint}; outputs_root is optional")
    run, step = str(selector.get("run", "")).strip(), str(selector.get("checkpoint", "")).strip()
    if not run or not step or any("/" in value or value in {".", ".."} for value in (run, step)):
        raise ValueError("warm_start.pi05_checkpoint.run and checkpoint must be nonempty folder names")
    cfg = deepcopy(component)
    cfg.update(ft_dataset=data["source"], ft_pretrained_run_name=run, ft_pretrained_checkpoint=step,
               ft_episode_selection={key: deepcopy(data[key]) for key in
                   ("episode_selection", "n_episodes", "episode_ids") if key in data})
    for key in ("dataset_root", "outputs_root"):
        if key in common:
            cfg[key] = common[key]
    # An older component root must not silently override the common raw dataset.
    cfg.pop("ft_dataset_root", None)
    cfg.pop("ft_pretrained_outputs_root", None)
    if selector.get("outputs_root"):
        cfg["ft_pretrained_outputs_root"] = selector["outputs_root"]
    suffix = str(common.get("run", {}).get("common_suffix", "") or "").strip("_")
    if suffix and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", suffix):
        raise ValueError("run.common_suffix contains unsupported characters")
    cfg["ft_exp"] = "_".join(filter(None, (str(cfg.get("ft_exp", "") or ""), suffix)))
    return cfg


def selected_frames(dataset, episodes):
    """Hash original signals, not only IDs: rebuilt/renumbered corpora must match."""
    import numpy as np
    import pandas as pd

    columns = ["episode_index", "frame_index", "task_index", "action", "observation.state"]
    files = sorted((Path(dataset) / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No frame data under {dataset}/data")
    frames = pd.concat([pd.read_parquet(file, columns=columns) for file in files], ignore_index=True)
    if episodes is not None:
        frames = frames[frames.episode_index.isin(episodes)]
    if frames.empty or frames.duplicated(["episode_index", "frame_index"]).any():
        raise ValueError(f"Missing or duplicate training frames in {dataset}")
    frames = frames.sort_values(["episode_index", "frame_index"])
    ids = sorted(int(x) for x in frames.episode_index.unique())
    if episodes is not None and ids != sorted(episodes):
        raise ValueError(f"Missing selected episodes in {dataset}")
    info_path = Path(dataset) / "meta/info.json"
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    # SkillVLA stores episode-relative XYZ; raw original VLA data stores world
    # XYZ. Compare them in the same frame, retaining orientation and fingers.
    states = np.asarray(frames["observation.state"].tolist(), dtype="<f4")
    grounding = info.get("proprio_grounding", "none")
    if grounding == "none":
        ep_ids = frames.episode_index.to_numpy()
        for episode in ids:
            mask = ep_ids == episode
            states[mask, :3] -= states[mask, :3][0].copy()
    elif grounding != "episode_start_xyz":
        raise ValueError(f"Unsupported proprio_grounding {grounding!r}: {dataset}")
    digest = hashlib.sha256()
    for column in columns:
        dtype = "<i8" if column in columns[:3] else "<f8"
        array = np.asarray(states if column == "observation.state" else frames[column].tolist(), dtype=dtype)
        array[array == 0] = 0  # +0 and -0 carry the same training signal.
        digest.update(column.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    source_indices = info.get("source_episode_indices")
    originals = [source_indices[ep] for ep in ids] if source_indices is not None else None
    return {"episodes": ids, "source_episode_indices": originals,
            "frames": len(frames), "signals_sha256": digest.hexdigest()}


def resolve(component, config, env):
    return resolve_script(COMPONENTS[component][3], config, env)


def resolve_script(resolver, config, env):
    command = [sys.executable, str(resolver), "--config", str(config), "--shell"]
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"{Path(resolver).name} preflight failed:\n{result.stderr.strip()}")
    settings = {}
    for line in result.stdout.splitlines():
        words = shlex.split(line)
        if len(words) == 2 and words[0] == "export" and "=" in words[1]:
            key, value = words[1].split("=", 1)
            try:
                value = json.loads(value)
            except ValueError:
                pass
            settings[key.lower()] = value
    return settings


def pin_checkpoint(component, cfg, settings):
    """Freeze `last` and GR00T auto-source selection before queued jobs start."""
    key = "ft_pretrained_model_path" if component == "pi05" else component + "_checkpoint_path"
    path = Path(settings[key]).resolve()
    if path.parent.parent.name != "checkpoints":
        raise ValueError(f"Expected a saved PT checkpoint: {path}")
    run, step = path.parents[2].name, path.parent.name
    if component == "pi05":
        cfg.update(ft_pretrained_run_name=run, ft_pretrained_checkpoint=step)
    else:
        warm = cfg.setdefault("warm_start", {})
        selected = cfg.get("skillvla_backbone", "pi05")
        sources = warm if selected == "pi05" else warm.setdefault("backend_sources", {}).setdefault(selected, {})
        sources[component + "_checkpoint"] = {"run": run, "checkpoint": step}


def validate_training_data(settings):
    """Compare active components only; disabled PT checkpoints are not dependencies."""
    def ids(value):
        return json.loads(value) if isinstance(value, str) else value
    datasets, episodes, grounding = {}, None, None
    for name, row in settings.items():
        selected = ids(row["ft_dataset_episodes" if name == "pi05" else "dataset_episodes"])
        if datasets and selected != episodes:
            raise ValueError("The enabled native resolvers selected different episodes; no jobs submitted")
        episodes = selected
        datasets[name] = row["ft_dataset_dir" if name == "pi05" else "skillvla_dataset_dir"]
        if name == "pi05":
            current = row["ft_proprio_grounding"]
        else:
            info = json.loads((Path(datasets[name]) / "meta/info.json").read_text())
            current = info.get("proprio_grounding", "none")
            if name == "vsa":
                policy = json.loads((Path(row["vsa_checkpoint_path"]) / "config.json").read_text())
                if policy.get("proprio_grounding", "none") != current:
                    raise ValueError("VSA PT and the SkillVLA dataset use different XYZ grounding")
        if grounding is not None and current != grounding:
            raise ValueError("Enabled PT components and the dataset use different XYZ grounding")
        grounding = current
    if {"vsa", "predictor"} <= datasets.keys() and datasets["vsa"] != datasets["predictor"]:
        raise ValueError("VSA and Predictor resolved different SkillVLA datasets")
    signals = [selected_frames(dataset, episodes) for dataset in dict.fromkeys(datasets.values())]
    if any(value != signals[0] for value in signals[1:]):
        raise ValueError("Raw pi05 and SkillVLA frame/action/state signals differ; no jobs submitted")
    if "pi05" in settings:
        pretrained = Path(settings["pi05"]["ft_pretrained_model_path"])
        for required in ("config.json", "model.safetensors", "policy_preprocessor.json"):
            if not (pretrained / required).is_file():
                raise FileNotFoundError(f"Incomplete pi05 PT checkpoint: {pretrained / required}")
        if json.loads((pretrained / "config.json").read_text()).get("type") != "pi05":
            raise ValueError("warm_start.pi05_checkpoint must be an original pi05 checkpoint")
    return grounding, signals[0]


def prepare(common_path, bundle, env, component_configs=None):
    common = read_yaml(common_path)
    destinations = training_destinations(common)
    # Validate every destination before writing recipes or resolving large inputs.
    args = {name: target_args(entry.get("target")) for name, entry in destinations.items()}
    bundle.mkdir(parents=True, exist_ok=False)
    # Pin the global + machine overlays as well as the common/component recipes.
    freeze_layers(common_path, bundle)
    common_layer = {k: v for k, v in common.items() if k not in {"parallel_training", "sbd_preview"}}
    recipes, settings = {}, {}
    for name, (directory, filename, variable, _) in COMPONENTS.items():
        if name not in destinations:
            continue
        component = read_yaml((component_configs or {}).get(name, directory / filename))
        if name == "pi05":
            cfg = pi05_recipe(common, component)
        else:
            cfg = merge(common_layer, component)
            cfg.pop("newtask_ft_common", None)
            cfg.pop("stage1_common", None)
        cfg = apply_training_overrides(common, name, cfg)
        path = bundle / filename
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        recipes[name] = path
        settings[name] = resolve(name, path, env)
        pin_checkpoint(name, cfg, settings[name])
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        # pi05 names include the PT step. A `last` selector now has its final
        # numeric step; report exactly the name the queued job will use.
        if name == "pi05" and str(settings[name]["ft_pretrained_checkpoint"]) != cfg["ft_pretrained_checkpoint"]:
            settings[name] = resolve(name, path, env)

    grounding, source = validate_training_data(settings)
    jobs = []
    for name, (directory, _, variable, _) in COMPONENTS.items():
        if name not in destinations:
            continue
        row = settings[name]
        if destinations[name]["target"] == "runpod":
            from tools.remote import runpod
            loader = runpy.run_path(str(CONFIGS / "src/global_config_loader.py"))
            profile = loader["load_global_config"](bundle / "global_config.yaml", server="runpod")
            runpod.training_distribution(directory / "submit_train.sh", row,
                                         runpod.resources(profile)["gpu_count"])
        jobs.append({"component": name, "target": destinations[name]["target"],
                     "script": str(directory / "submit_train.sh"), "args": args[name],
                     "config_variable": variable, "config": str(recipes[name]),
                     "checkpoint": row["ft_pretrained_model_path"] if name == "pi05" else row[name + "_checkpoint_path"],
                     "output": row["ft_output_dir"] if name == "pi05" else row["output_dir"]})
    return {"common_config": str(common_path), "proprio_grounding": grounding,
            "selection": source, "jobs": jobs}


def freeze_layers(common_path, bundle):
    """Keep the nearest already-frozen global/server layer when chaining stages."""
    import shutil
    common_path, bundle = Path(common_path), Path(bundle)
    shutil.copy2(common_path, bundle / "newtask_ft_common_config.yaml")
    global_path = next(p / "global_config.yaml" for p in
                       (common_path.parent, *common_path.parents)
                       if (p / "global_config.yaml").is_file())
    shutil.copy2(global_path, bundle / "global_config.yaml")
    loader = runpy.run_path(str(CONFIGS / "src/global_config_loader.py"))
    servers = loader["server_config_dir"](global_path)
    if servers:
        shutil.copytree(servers, bundle / "servers")


def launch_environment():
    """A chained GPU build must not make fresh FT submissions reuse its GPU."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBD_SRUN_", "SBD_SLURM_"))
           and k not in {"SBD_SCHEDULER", "SBD_GLOBAL_CONFIG", "SBD_CONFIG_SNAPSHOT_ROOT",
                         "CUDA_VISIBLE_DEVICES", "SOURCE_DATA", "TRAIN_DATA", "SKILLVLA_ENV_SNAPSHOT"}}
    env["PYTHONPATH"] = str(ROOT / "lerobot/src") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def submit(manifest, bundle, env):
    """Only native submission wrappers run here; each trains independently."""
    def one(job):
        log = bundle / (job["component"] + ".submit.log")
        job_env = {**env, job["config_variable"]: job["config"],
                   "SBD_GLOBAL_CONFIG": str(bundle / "global_config.yaml")}
        if job["target"] == "slurm":
            job_env["SBD_SCHEDULER"] = "slurm"
        print(f"Submitting {job['component']} → {job['target']}; log: {log}", flush=True)
        with log.open("w") as stream:
            try:
                proc = subprocess.run(["bash", job["script"], *job["args"]],
                                      cwd=Path(job["script"]).parent, env=job_env,
                                      stdout=stream, stderr=subprocess.STDOUT)
                code = proc.returncode
            except OSError as error:
                stream.write(str(error) + "\n")
                code = 127
        return {"component": job["component"], "returncode": code, "log": str(log)}
    with ThreadPoolExecutor(max_workers=max(1, len(manifest["jobs"]))) as pool:
        results = list(pool.map(one, manifest["jobs"]))
    (bundle / "submission_results.json").write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        print(f"{result['component']}: {'submitted' if result['returncode'] == 0 else 'FAILED'} — {result['log']}")
    return 1 if any(result["returncode"] for result in results) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=FT / "newtask_ft_common_config.yaml")
    parser.add_argument("--plan", action="store_true", help="Validate and freeze recipes without submitting jobs")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare selected-episode PCA/labels without submitting FT")
    options = parser.parse_args()
    # Inherited scheduler selectors must not route all three jobs to the caller's GPU.
    env = launch_environment()
    bundle = FT / ".parallel_runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    try:
        if read_yaml(options.config)["dataset"].get("prepare_selected", False):
            from selected_ft_data import plan, start
            manifest = plan(options.config.resolve(), bundle, env)
            manifest["prepare_only"] = options.prepare_only
            (bundle / "preparation.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            print(f"Source: {manifest['source_dataset']}")
            print(f"Selected task episodes: {manifest['task_episodes']}")
            print(f"Prepared dataset: {manifest['subset_name']}")
            print(f"PCA: {manifest['pca_source'].upper()}; SBD mean: {manifest['mean_source'].upper()}")
            print(f"Build run: {manifest['run_tag']}")
            print(f"Build target (only if cache is incomplete): {manifest['target']}; " +
                  ("prepare only" if options.prepare_only else
                   f"FT components {', '.join(manifest['training_components'])} follow cache validation or build + preflight"))
            print(f"Manifest: {bundle / 'preparation.json'}", flush=True)
            return 0 if options.plan else start(manifest, bundle, env)
        if options.prepare_only:
            raise ValueError("--prepare-only requires dataset.prepare_selected: true")
        manifest = prepare(options.config.resolve(), bundle, env)
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Shared data: {len(manifest['selection']['episodes'])} episodes, {manifest['selection']['frames']} frames")
        print(f"XYZ grounding: {manifest['proprio_grounding']} (baseline / VSA / SkillVLA data)")
        for job in manifest["jobs"]:
            print(f"{job['component']} → {job['target']}\n  PT: {job['checkpoint']}\n  output: {job['output']}")
        print(f"Manifest: {bundle / 'manifest.json'}", flush=True)
        return 0 if options.plan else submit(manifest, bundle, env)
    except (OSError, ValueError, KeyError) as error:
        print(f"Parallel FT failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
