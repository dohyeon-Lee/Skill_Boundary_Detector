#!/usr/bin/env python3
"""Disjoint one-GPU cache jobs followed by one complete-corpus CPU report."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

from config import workflow_dir


def restore_caches(settings):
    source = settings.get("resume_artifact_dir")
    if not source:
        return 0
    source, destination = Path(source), Path(settings["artifact_dir"])
    manifest = source / "source/skillset_manifest.json"
    if json.loads(manifest.read_text()) != settings["source_manifest"]:
        raise ValueError("Resume cache source has a different dataset, checkpoint or episode selection")
    count = 0
    for part in ("pca", "raw", "clusters"):
        for path in (source / part).rglob("*.npz"):
            if part != "pca" and not re.fullmatch(r"ep[0-9]+\.npz", path.name):
                continue  # A killed writer's temporary NPZ is not a finished cache.
            target = destination / path.relative_to(source)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
            try:
                os.link(path, temporary)
            except OSError:
                shutil.copy2(path, temporary)
            temporary.replace(target)
            count += 1
    return count


def balanced_shards(rows, count, artifact):
    """Balance remaining frame work; already inferred episodes still need GMM."""
    if count < 1 or count > len(rows):
        raise ValueError("GPU count must be positive and no greater than episode count")
    weights = []
    cached = {int(path.stem[2:]) for path in Path(artifact).glob("raw/*/ep*.npz")
              if re.fullmatch(r"ep[0-9]+\.npz", path.name)}
    for row in rows:
        episode, length = int(row["episode_index"]), int(row["length"])
        weights.append((episode, max(1, length // 4) if episode in cached else length))
    shards, loads = [[] for _ in range(count)], [0] * count
    for episode, weight in sorted(weights, key=lambda item: (-item[1], item[0])):
        index = min(range(count), key=lambda index: (loads[index], index))
        shards[index].append(episode)
        loads[index] += weight
    return [sorted(shard) for shard in shards]


def prepare(settings, work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    sys.path.append(str(workflow_dir()))
    from dataset_source import prepare_source
    prepare_source(settings)
    imported = restore_caches(settings)
    rows = settings["source_manifest"]["evaluation_episodes"]
    shards = balanced_shards(rows, int(settings["num_gpus"]), settings["artifact_dir"])
    expected = sorted(int(row["episode_index"]) for row in rows)
    flattened = [episode for shard in shards for episode in shard]
    if len(set(expected)) != len(expected) or sorted(flattened) != expected:
        raise ValueError("GPU shards must cover every selected episode exactly once")
    (work / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    for index, episodes in enumerate(shards):
        (work / f"episodes_{index:03d}.json").write_text(json.dumps(episodes))
    plan = dict(episodes=expected, shards=shards, imported_cache_files=imported,
                settings_sha256=hashlib.sha256((work / "settings.json").read_bytes()).hexdigest())
    (work / "pool.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Multi-GPU pool: {len(shards)} GPUs, {len(expected)} unique episodes; "
          f"reused {imported} cache files; shard sizes={[len(shard) for shard in shards]}", flush=True)


def validate_completion(work):
    work = Path(work)
    plan = json.loads((work / "pool.json").read_text())
    if hashlib.sha256((work / "settings.json").read_bytes()).hexdigest() != plan["settings_sha256"]:
        raise ValueError("Pool settings changed after the shards were prepared")
    completed = []
    for index, expected in enumerate(plan["shards"]):
        marker = work / f"worker_{index:03d}_complete.json"
        result = json.loads(marker.read_text())
        if result.get("state") != "CACHES_READY" or sorted(result["episodes"]) != expected:
            raise ValueError(f"Incomplete or mismatched GPU shard {index}")
        completed.extend(result["episodes"])
    if sorted(completed) != plan["episodes"] or len(set(completed)) != len(completed):
        raise ValueError("Completed shards do not cover the full calibration corpus exactly once")
    return len(completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "worker", "merge"])
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--settings-file", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.settings_file is None:
            parser.error("prepare requires --settings-file")
        prepare(json.loads(args.settings_file.read_text()), args.work_dir)
        return
    if args.mode == "worker":
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        plan = json.loads((args.work_dir / "pool.json").read_text())
        if not 0 <= index < len(plan["shards"]):
            raise ValueError("Invalid GPU shard index")
        # The existing worker stops before threshold calibration or HTML.
        runner = workflow_dir() / "run_parallel_ablation.py"
        os.execv(sys.executable, [sys.executable, "-u", str(runner),
                 "--settings-file", str(args.work_dir / "settings.json"),
                 "--episode-shard", str(args.work_dir / f"episodes_{index:03d}.json"),
                 "--worker-index", str(index), "--work-dir", str(args.work_dir)])
    else:
        total = validate_completion(args.work_dir)
        print(f"[global merge] {total} episodes from all GPU shards; full-corpus calibration", flush=True)
        if args.config is None:
            parser.error("merge requires --config")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        runner = Path(__file__).with_name("run_eval.py")
        os.execv(sys.executable, [sys.executable, "-u", str(runner),
                                 "--config", str(args.config),
                                 "--video-only" if os.environ.get("SBD_DP_POOL_VIDEO_ONLY") == "1"
                                 else "--report-only"])


if __name__ == "__main__":
    main()
