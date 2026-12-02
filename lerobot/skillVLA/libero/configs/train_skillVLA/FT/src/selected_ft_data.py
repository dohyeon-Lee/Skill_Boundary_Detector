"""Prepare selected episodes with independent PCA/mean references, then submit FT."""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_parallel as parallel

FT, CONFIGS, ROOT = parallel.FT, parallel.CONFIGS, parallel.ROOT
BUILD = FT.parent / "build_data"


def write_json(path, value):
    temporary = Path(path).with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def build_choices(data):
    """Resolve independent PCA/mean switches without selecting any episodes."""
    pca_source = str(data.get("pca_source", "ft")).strip().lower()
    mean_source = str(data.get("mean_source", "pt")).strip().lower()
    for key, value in (("pca_source", pca_source), ("mean_source", mean_source)):
        if value not in {"pt", "ft"}:
            raise ValueError(f"dataset.{key} must be pt|ft, got {value!r}")
    mode = "ft" if mean_source == "pt" else "ft_own"
    # Keep the selected FSQ/grounding family; these two switches own its FT
    # mode/PCA suffix. The native build resolver validates the complete name.
    run_tag, replaced = re.subn(r"_(?:ft_own|ft_epi|ft)(?=_|$)", "_" + mode,
                                str(data["run"]).removesuffix("_pcapt"), count=1)
    if replaced != 1:
        raise ValueError("dataset.run must name an FT build (ft, ft_own or ft_epi)")
    if pca_source == "pt":
        run_tag += "_pcapt"
    return dict(pca_source=pca_source, mean_source=mean_source, mode=mode, run_tag=run_tag)


def selection_spec(config):
    """Deterministic identity shared by the launcher and individual FT loaders."""
    import pandas as pd
    sys.path.insert(0, str(CONFIGS / "train_skills/src"))
    from train_skills_config import resolve_training_episodes
    from episode_combinations import resolve

    config = resolve(config)
    data = config["dataset"]
    choices = build_choices(data)
    pca_source, mean_source = choices['pca_source'], choices['mean_source']
    mode, run_tag = choices['mode'], choices['run_tag']
    if data.get("episode_selection") != "per_task":
        raise ValueError("prepare_selected requires dataset.episode_selection: per_task")
    root = Path(config["project_root"]) / config["dataset_root"]
    source = root / data["source"]
    episodes = resolve_training_episodes(config, source)
    if episodes is None:
        raise ValueError("prepare_selected requires one explicit/first episode per task, not all episodes")
    pairs = pd.concat([pd.read_parquet(p, columns=["episode_index", "task_index"])
                       for p in sorted((source / "data").rglob("*.parquet"))]).drop_duplicates()
    picked = pairs[pairs.episode_index.isin(episodes)].sort_values("task_index")
    if picked.episode_index.duplicated().any() or (picked.groupby("task_index").size() != 1).any():
        raise ValueError("prepare_selected currently requires exactly one episode per selected task")
    task_episodes = {str(int(row.task_index)): int(row.episode_index) for row in picked.itertuples()}
    # PCA corpus and SBD mean reference are independent; the FSQ taxonomy stays fixed.
    recipe = parallel.read_yaml(BUILD / "train_skillVLA_config.yaml")
    recipe.update(PCA=pca_source, skillvla_data_mode=mode, source_dataset="",
                  skillvla_dataset_root=data.get("skillvla_root", "skillvla"),
                  cleanup_intermediate=False)
    recipe.pop("skillvla_output_suffix", None)
    signals = parallel.selected_frames(source, episodes)
    fsq_meta = Path(config["project_root"]) / config["outputs_root"] / "FSQ" / recipe["fsq_run_name"] / "fsq_meta.json"
    taxonomy = hashlib.sha256(fsq_meta.read_bytes()).hexdigest()
    identity = {"schema": 1, "source": data["source"], "selection": signals,
                "recipe": recipe, "fsq_metadata_sha256": taxonomy}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    prefix = data["source"].removesuffix("_full_full")
    name = f"{prefix}_selected_ep1_{digest}"
    recipe["source_dataset"] = name
    return {"source_dataset": str(source), "subset_name": name, "subset_dir": str(root / name),
            "source_episode_ids": episodes, "task_episodes": task_episodes,
            "selection": signals, "identity": digest, "build_recipe": recipe,
            "pca_source": pca_source, "mean_source": mean_source, "run_tag": run_tag,
            "combination": data.get('resolved_combination')}


def materialized_config(config, *, require_ready=True):
    """Keep individual VSA/Predictor submission working after preparation."""
    from episode_combinations import resolve
    config = resolve(config)
    if not config.get("dataset", {}).get("prepare_selected", False):
        return config
    spec = selection_spec(config)
    subset = Path(spec["subset_dir"])
    if require_ready and not (subset / "selected_ft_manifest.json").is_file():
        raise FileNotFoundError("Selected-episode data is not prepared. Run FT/run_parallel.sh first "
                                "(or FT/run_parallel.sh --prepare-only); --plan previews the selection.")
    ready = (subset.parent / config['dataset'].get('skillvla_root', 'skillvla') / spec['subset_name']
             / spec['run_tag'] / 'selected_ft_build.json')
    if require_ready and not ready.is_file():
        raise FileNotFoundError("Selected-episode PCA/labels are not ready. Run FT/run_parallel.sh "
                                "--prepare-only and wait for preparation to finish.")
    if require_ready and json.loads(ready.read_text()).get('identity') != spec['identity']:
        raise ValueError(f"Selected FT build proof does not match this episode selection: {ready}")
    result = deepcopy(config)
    result["dataset"].update(source=spec["subset_name"], run=spec["run_tag"], prepare_selected=False,
                             n_episodes=1, episode_ids=[], combination_id=[])
    if spec.get('combination'):
        result['dataset']['resolved_combination'] = spec['combination']
    return result


def plan(common_path, bundle, env):
    common = parallel.read_yaml(common_path)
    destinations = parallel.training_destinations(common)
    build_options = common.get('selected_data_build', {})
    if not isinstance(build_options, dict) or set(build_options) - {'target'}:
        raise ValueError('selected_data_build accepts only a target')
    target = build_options.get("target", "slurm")
    args = parallel.target_args(target)
    if args in (["--yonsei"], ["--runpod"]):
        raise ValueError("selected_data_build.target must be a lab Slurm job ID or slurm; FT targets may be remote")
    bundle.mkdir(parents=True, exist_ok=False)
    parallel.freeze_layers(common_path, bundle)
    # Merge global roots without materializing the not-yet-created selection.
    loader = runpy.run_path(str(CONFIGS / "src/global_config_loader.py"))
    merged = {**loader["load_global_config"](bundle / "global_config.yaml"), **common}
    if merged.get('scheduler', 'slurm') != 'slurm':
        raise ValueError('Selected-data preparation requires a Slurm checkout; FT may be submitted remotely')
    # Resolve the public combination ID once, before checkpoint preflight
    # temporarily disables preparation and before deriving the pi05 recipe.
    from episode_combinations import resolve
    merged = resolve(merged)
    common['dataset'] = deepcopy(merged['dataset'])
    spec = selection_spec(merged)
    effective = deepcopy(common)
    effective["dataset"].update(source=spec["subset_name"], run=spec["run_tag"], prepare_selected=False,
                                n_episodes=1, episode_ids=[], combination_id=[])
    if spec.get('combination'):
        effective['dataset']['resolved_combination'] = spec['combination']
    effective_path = bundle / "prepared_common.yaml"
    # Freeze each training recipe now; waiting for build must not reread edits.
    components = {}
    for role, (directory, filename, _, _) in parallel.COMPONENTS.items():
        if role not in destinations:
            continue
        value = parallel.apply_training_overrides(common, role, parallel.read_yaml(directory / filename))
        components[role] = value
        (bundle / filename).write_text(yaml.safe_dump(value, sort_keys=False))
    # Validate/pin PT sources before submitting the build. Full FT contracts are
    # validated by the native resolvers again once labels are materialized.
    grounding = None
    if "pi05" in destinations:
        baseline = parallel.pi05_recipe(common, components["pi05"])
        preview = bundle / "pi05_source_check.yaml"
        preview.write_text(yaml.safe_dump(baseline, sort_keys=False))
        pi = parallel.resolve("pi05", preview, env)
        parallel.pin_checkpoint("pi05", baseline, pi)
        effective["warm_start"]["pi05_checkpoint"].update(
            run=baseline["ft_pretrained_run_name"], checkpoint=baseline["ft_pretrained_checkpoint"])
        pi_source = Path(pi["ft_pretrained_model_path"])
        for required in ("config.json", "model.safetensors", "policy_preprocessor.json"):
            if not (pi_source / required).is_file():
                raise FileNotFoundError(f"Missing pi05 PT checkpoint file: {pi_source / required}")
        if json.loads((pi_source / "config.json").read_text()).get("type") != "pi05":
            raise ValueError("warm_start.pi05_checkpoint must be an original pi05 policy")
        grounding = pi["ft_proprio_grounding"]
    sys.path.insert(0, str(CONFIGS / "train_skills/src"))
    from train_skills_config import load_stage1_component_config, resolve_run_checkpoint
    for role in ("vsa", "predictor"):
        if role not in destinations:
            continue
        filename = parallel.COMPONENTS[role][1]
        value = parallel.merge(common, components[role])
        value.pop("newtask_ft_common", None)
        value["dataset"]["prepare_selected"] = False
        preview = bundle / ("source_" + filename)
        preview.write_text(yaml.safe_dump(value, sort_keys=False))
        cfg = load_stage1_component_config(preview)
        selector = cfg["warm_start"][role + "_checkpoint"]
        source = (resolve_run_checkpoint(Path(cfg["project_root"]) / cfg["outputs_root"],
                    "VSA" if role == "vsa" else "Predictor", selector)
                  if isinstance(selector, dict) else Path(cfg["project_root"]) / str(selector))
        for required in ("config.json", "model.safetensors", "policy_preprocessor.json"):
            if not (source / required).is_file():
                raise FileNotFoundError(f"Missing {role} PT checkpoint file: {source / required}")
        policy = json.loads((source / "config.json").read_text())
        if policy.get('type') != ('skill_expert' if role == 'vsa' else 'skill_aux'):
            raise ValueError(f"warm_start.{role}_checkpoint has an incompatible policy type")
        if role == "vsa":
            current_grounding = policy.get("proprio_grounding", "none")
            if grounding is not None and current_grounding != grounding:
                raise ValueError("pi05 and VSA PT checkpoints have different XYZ grounding")
            grounding = current_grounding
        pin = deepcopy(effective)
        parallel.pin_checkpoint(role, pin, {role + "_checkpoint_path": str(source)})
        effective["warm_start"] = pin["warm_start"]
    effective_path.write_text(yaml.safe_dump(effective, sort_keys=False, allow_unicode=True))
    build_recipe = spec.pop("build_recipe")
    build_recipe["skillset_single_gpu_workers"] = max(1, int(build_recipe.get("skillset_single_gpu_workers", 1)))
    for key in ("dataset_root", "outputs_root"):
        build_recipe[key] = merged[key]
    path = bundle / "train_skillVLA_config.yaml"
    path.write_text(yaml.safe_dump(build_recipe, sort_keys=False, allow_unicode=True))
    build = parallel.resolve_script(BUILD / "src/train_skillVLA_config.py", path, env)
    if build["run_tag"] != spec["run_tag"]:
        raise ValueError(f"dataset.run family must match selected build: {build['run_tag']}")
    if grounding is not None and build["proprio_grounding"] != grounding:
        raise ValueError("The selected-data build and enabled PT checkpoints use different XYZ grounding")
    spec.update(target=target, args=args, prepared_common=str(effective_path),
                training_components=list(destinations),
                build_config=str(path), build_run=str(build["skillvla_run_dir"]),
                pca_file=str(Path(build['skillset_dir']) / 'action_probe_pca.npz'),
                pca_reference_sha256=build['skillset_pca_reference_sha256'],
                mean_reference=build['skillset_global_threshold_source'],
                build_settings={key: build['skillvla_' + key] for key in
                    ['partition', 'qos', 'gres', 'cpus_per_task', 'mem', 'time', 'nodelist', 'exclude_nodes']})
    write_json(bundle / "preparation.json", spec)
    return spec


def materialize_raw(spec):
    """Atomic native subset generation; videos/metadata/stats contain selected episodes only."""
    target = Path(spec["subset_dir"])
    proof = target / "selected_ft_manifest.json"
    if target.exists():
        if not proof.is_file() or json.loads(proof.read_text())["identity"] != spec["identity"]:
            raise ValueError(f"Unverified selected dataset already exists: {target}; refusing to overwrite")
        saved = json.loads(proof.read_text())
        if saved.get('materialized_signals') != parallel.selected_frames(target, None):
            raise ValueError(f"Cached selected-episode data was modified or is incomplete: {target}")
        return
    path = CONFIGS / "generate_training_dataset/split_dataset/build_training_dataset.py"
    module_spec = importlib.util.spec_from_file_location("selected_raw_subset", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    source = Path(spec["source_dataset"])
    info, tasks, data, episodes = module.load_dataset(source)
    chosen = spec["source_episode_ids"]
    if parallel.selected_frames(source, chosen) != spec['selection']:
        raise ValueError('Original selected episodes changed after planning; no build was started')
    task_ids = sorted(int(x) for x in data[data.episode_index.isin(chosen)].task_index.unique())
    with tempfile.TemporaryDirectory(prefix="." + target.name + ".", dir=target.parent) as temporary:
        stage = Path(temporary) / "dataset"
        module.build_subset(source, stage, info, tasks, data, episodes, task_ids, chosen, False)
        write_json(stage / "selected_ft_manifest.json", {"identity": spec["identity"],
            "source_dataset": str(source), "source_episode_ids": chosen,
            "task_episodes": spec["task_episodes"], "selection": spec["selection"],
            'materialized_signals': parallel.selected_frames(stage, None)})
        stage.rename(target)


def submit_preparation(spec, bundle, env):
    log = bundle / "prepare.submit.log"
    with log.open("w") as stream:
        result = subprocess.run(["bash", str(HERE / "submit_selected.sh"), *spec["args"]],
            cwd=FT, env={**env, "FT_SELECTED_BUNDLE": str(bundle)},
            stdout=stream, stderr=subprocess.STDOUT)
    print(log.read_text(), end="", flush=True)
    print(f"Preparation submission log: {log}")
    return result.returncode


def start(spec, bundle, env):
    """Reuse verified labels on CPU before requesting a preparation GPU."""
    if cached_ready(spec):
        print("Selected raw data, PCA and labels are ready; skipping the GPU preparation job.", flush=True)
        return run(bundle, cached=True)
    return submit_preparation(spec, bundle, env)


def freeze_config(path):
    """Pin a prepared dataset alias in an individual submit-time snapshot."""
    sys.path.insert(0, str(CONFIGS / 'train_skills/src'))
    from train_skills_config import load_stage1_component_config
    config = load_stage1_component_config(path)
    # Evaluation snapshots can sit beside the FT common YAML without
    # inheriting its training dataset. Their gt_dataset is already explicit.
    if 'dataset' not in config:
        return
    config = materialized_config(config)
    original = parallel.read_yaml(path)
    original['dataset'] = config['dataset']
    temporary = path.with_suffix('.tmp')
    temporary.write_text(yaml.safe_dump(original, sort_keys=False, allow_unicode=True))
    temporary.replace(path)


def build_proof(spec):
    """Check existing label/PCA artifacts without modifying their readiness proof."""
    artifact = Path(spec["build_run"])
    for name in ["skillvla/meta/info.json", "skill_initial_state.npz", "skill_focus_uv.npz",
                 "FSQ.pt", "fsq_source.json", "segmentation_contract.json"]:
        if not (artifact / name).is_file():
            raise FileNotFoundError(f"Build did not produce {artifact / name}")
    import numpy as np
    with np.load(spec['pca_file'], allow_pickle=False) as pca:
        metadata = json.loads(str(pca['metadata'].item()))
        if metadata.get('dataset') != spec['subset_name']:
            raise ValueError('PCA artifact does not belong to this selected-episode build')
        reference = metadata.get('pca_reference_sha256', '')
        expected = spec.get('pca_reference_sha256', '')
        if reference != expected or (spec.get('pca_source', 'ft') == 'pt' and not reference):
            raise ValueError('PCA artifact does not match the requested PT/FT source')
        samples = int(pca['sample_count'].item())
    return {
        'identity': spec['identity'], 'source_episode_ids': spec['source_episode_ids'],
        'PCA': spec.get('pca_source', 'ft'), 'pca_sample_count': samples,
        'pca_reference_sha256': reference,
        'mean_source': spec.get('mean_source', 'pt'),
        'threshold': ('PT reference' if spec.get('mean_source', 'pt') == 'pt'
                      else 'selected FT episodes'),
        'mean_reference': spec.get('mean_reference', '')}


def verify_build(spec):
    """Publish readiness only after the native builder completed successfully."""
    write_json(Path(spec['build_run']) / 'selected_ft_build.json', build_proof(spec))


def cached_ready(spec):
    """A cache hit requires both complete artifacts and matching provenance."""
    raw = Path(spec['subset_dir']) / 'selected_ft_manifest.json'
    built = Path(spec['build_run']) / 'selected_ft_build.json'
    if not raw.is_file() or not built.is_file():
        return False
    saved_raw = json.loads(raw.read_text())
    if saved_raw.get('identity') != spec['identity']:
        raise ValueError(f'Selected raw data proof does not match this episode selection: {raw}')
    try:
        signals = parallel.selected_frames(spec['subset_dir'], None)
        proof = build_proof(spec)
    except FileNotFoundError:
        return False
    if saved_raw.get('materialized_signals') != signals:
        raise ValueError(f'Cached selected-episode data was modified or is incomplete: {raw.parent}')
    if json.loads(built.read_text()) != proof:
        raise ValueError(f'Cached PCA/labels do not match the requested episode selection or PCA/mean sources: {built}')
    return True


def run(bundle, *, cached=False):
    spec = json.loads((bundle / "preparation.json").read_text())
    state = bundle / "preparation_status.json"
    attempted = False
    try:
        if not cached and not os.environ.get('SLURM_JOB_ID'):
            raise ValueError('Run selected-data preparation through run_parallel.sh inside its Slurm GPU job')
        lock_path = Path(spec["subset_dir"]).parent / ("." + spec["subset_name"] + ".lock")
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cached:
                if not cached_ready(spec):
                    raise FileNotFoundError('Selected-data cache became incomplete; no FT jobs submitted')
                write_json(state, {"state": "CACHED_DATA_READY", "pid": os.getpid()})
            else:
                write_json(state, {"state": "PREPARING_RAW", "pid": os.getpid()})
                materialize_raw(spec)
                write_json(state, {"state": "BUILDING_LABELS", "pid": os.getpid()})
                env = {**os.environ, "TRAIN_SKILLVLA_CONFIG": spec["build_config"],
                       "SBD_GLOBAL_CONFIG": str(bundle / "global_config.yaml")}
                env.pop("SOURCE_DATA", None)
                env.pop("SKILLVLA_ENV_SNAPSHOT", None)
                # Inside this one-GPU allocation the existing submitter runs its
                # single-GPU builder inline, so a failure cannot launch any FT job.
                subprocess.run(["bash", str(BUILD / "submit_build_all.sh")], cwd=BUILD, env=env, check=True)
                verify_build(spec)
        write_json(state, {"state": "PREFLIGHT_FT", "pid": os.getpid()})
        destination = bundle / "training"
        if destination.exists():
            raise ValueError("Training preflight already exists; refusing duplicate FT submission")
        # prepare() normally reads the three live component recipes. Pin them
        # to the copies taken before the build entered the scheduler queue.
        manifest = parallel.prepare(Path(spec["prepared_common"]), destination, parallel.launch_environment(),
            component_configs={role: bundle / filename for role, (_, filename, _, _) in parallel.COMPONENTS.items()})
        write_json(destination / "manifest.json", manifest)
        if spec.get("prepare_only"):
            write_json(state, {"state": "PREPARED", "training_submitted": False})
            return 0
        write_json(state, {"state": "SUBMITTING_FT", "pid": os.getpid()})
        attempted = True
        code = parallel.submit(manifest, destination, parallel.launch_environment())
        write_json(state, {"state": "FT_SUBMITTED" if code == 0 else "FT_SUBMISSION_FAILED", "exit_code": code})
        return code
    except Exception as error:
        write_json(state, {"state": "FAILED", "reason": str(error),
                           "training_submission_attempted": attempted,
                           "training_submitted": None if attempted else False})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, nargs='?')
    parser.add_argument('--freeze-config', type=Path)
    options = parser.parse_args()
    if options.freeze_config:
        freeze_config(options.freeze_config.resolve())
    elif options.bundle:
        raise SystemExit(run(options.bundle.resolve()))
    else:
        parser.error('provide a preparation bundle or --freeze-config')
