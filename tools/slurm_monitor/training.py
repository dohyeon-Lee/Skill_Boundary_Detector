"""Read explicit trainer exit records independently of a Slurm allocation.

Never infer success from a quiet log, a disappeared PID, or a checkpoint count.
Old persistent-shell launches are imported without restarting their trainers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .conversion import progress as conversion_progress
    from .slurm import CONCRETE_JOB_ID, output_paths, read_log, small_json, training_progress
else:
    from conversion import progress as conversion_progress
    from slurm import CONCRETE_JOB_ID, output_paths, read_log, small_json, training_progress


def timestamp(value):
    if not value:
        return ""
    parsed = datetime.fromisoformat(value)
    # Legacy compute-node records used naive UTC; new records include the offset.
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).isoformat()


def collect(project_root, allocations, known=(), history_days=3, cache=None):
    root = Path(project_root)
    def read_json(path):
        if not path:
            return {}
        if cache is None:
            return small_json(path)
        try:
            stat = Path(path).stat()
        except OSError:
            return {}
        version = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size, stat.st_uid)
        key = str(path)
        saved = cache.get(key)
        if saved and saved[0] == version:
            return saved[1]
        value = small_json(path)
        if not isinstance(value, dict) or not value:
            return value  # retry transient read/parse failures on the next poll
        if len(cache) >= 4096:
            cache.pop(next(iter(cache)))
        cache[key] = version, value
        return value

    paths = list((root / ".cache/training_events").glob("*.json"))
    for folder in (".cache/srun_sessions", ".cache/maintenance"):
        paths.extend((root / folder).glob("*/training_status.json"))
    latest = {}
    for allocation in allocations:
        previous = latest.get(allocation["job_id"], {})
        if allocation.get("submitted_at", "") >= previous.get("submitted_at", ""):
            latest[allocation["job_id"]] = allocation
    rows = {}
    cutoff = time.time() - history_days * 86400
    for path in sorted(paths):
        try:
            if path.is_symlink() or path.stat().st_uid != os.getuid():
                continue
            record = read_json(path)
            if not isinstance(record, dict):
                continue
            identifier, started = str(record.get("job_id", "")), record.get("started_at")
            if not CONCRETE_JOB_ID.fullmatch(identifier) or not isinstance(started, str) or not started:
                continue
            manifest = path.parent / "launch.json"
            identity = record.get("run_id") or hashlib.sha256(
                (str(manifest) + "@" + started).encode()).hexdigest()[:32]
            key = "training:" + identity
            if key not in known and path.stat().st_mtime < cutoff:
                continue
            # The journal and session status often describe the same attempt.
            # A terminal row already has precedence below; avoid enriching the
            # duplicate a second time only to discard all of that I/O.
            if rows.get(key, {}).get("terminal"):
                continue
            allocation = latest.get(identifier, {})
            resource = read_json(record.get("resource_status_path", ""))
            if not isinstance(resource, dict):
                resource = {}
            stopped = read_json(root / '.cache/training_stops' / (identity + '.json'))
            # Completed attempts are immutable unless their explicit lifecycle
            # records change. Do not reopen their logs/checkpoints (which may
            # now belong to a later attempt in the same output directory).
            signature = hashlib.sha256(json.dumps(
                (record, resource, stopped, {field: allocation.get(field) for field in
                 ("state", "terminal", "submitted_at", "ended_at")}),
                sort_keys=True, separators=(",", ":")
            ).encode()).hexdigest()
            previous = known.get(key, {}) if isinstance(known, dict) else {}
            if (previous.get("terminal")
                    and previous.get("_terminal_signature") == signature):
                row = copy.deepcopy(previous)
                row["allocation_state"] = allocation.get("state", "UNKNOWN")
                if key not in rows or not rows[key]["terminal"]:
                    rows[key] = row
                continue
            launch = read_json(manifest)
            if not isinstance(launch, dict):
                launch = {}
            logs = {value: read_log(value) for name in ("output", "error")
                    if isinstance((value := record.get(name)), str) and value}
            outputs = record.get("outputs") or list(dict.fromkeys(
                output for text in logs.values() for output in output_paths(text)))
            if not outputs and record.get("resource_status_path"):
                metadata = read_json(Path(record["resource_status_path"]).parent / "trainer.json")
                output = metadata.get("output") if isinstance(metadata, dict) else None
                if isinstance(output, str) and Path(output).is_absolute():
                    outputs = [output]
            state = record.get("state")
            if state not in {"RUNNING", "WAITING_FOR_WORKER", "COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"}:
                continue
            reason = resource.get("reason") or record.get("reason", "")
            if state == "RUNNING" and resource.get("state") == "WAITING_FOR_MEMORY":
                state = "WAITING_FOR_MEMORY"
            if state == "FAILED" and resource.get("state") == "CANCELLED":
                state = "CANCELLED"
            if isinstance(stopped, dict) and stopped.get('state') == 'STOPPED':
                state = 'CANCELLED'
                reason = 'Slurm Desk에서 이 개별 실행의 종료를 요청했습니다.'
            ended = timestamp(record.get("ended_at", ""))
            if state == 'CANCELLED' and not ended and isinstance(stopped, dict) and stopped.get('ended_at'):
                ended = datetime.fromtimestamp(stopped['ended_at'], timezone.utc).isoformat()
            if state in {"RUNNING", "WAITING_FOR_MEMORY", "WAITING_FOR_WORKER"} and allocation.get("terminal"):
                # Even COMPLETED only proves the allocation ended, not its trainers.
                state, ended = "INTERRUPTED", allocation.get("ended_at", "")
                reason = "학습 종료 기록 없이 GPU 할당 종료: " + allocation["state"]
            row = {"kind": "training", "run_id": identity, "job_id": identifier,
                   "job_name": record.get("name") or launch.get("name") or path.parent.name,
                   "state": state, "terminal": state not in {"RUNNING", "WAITING_FOR_MEMORY", "WAITING_FOR_WORKER"},
                   "submitted_at": timestamp(started), "started_at": timestamp(started), "ended_at": ended,
                   "exit_code": record.get("exit_code"), "outputs": outputs,
                   "work_dir": record.get("work_dir") or launch.get("cwd", ""),
                   "log_paths": list(logs), "output_source": "개별 학습 실행 기록",
                   "reason": reason, "status_path": str(path),
                   "allocation_state": allocation.get("state", "UNKNOWN"),
                   "resource_status_path": record.get("resource_status_path", ""),
                   "parent_run_id": record.get("parent_run_id", "")}
            if row["terminal"]:
                row["_terminal_signature"] = signature
            row["training_progress"] = training_progress(row, logs)
            row["conversion_progress"] = conversion_progress(row, launch, logs)
            if not manifest.is_file() and rows.get(key, {}).get("conversion_progress"):
                row["conversion_progress"] = rows[key]["conversion_progress"]
            if row["conversion_progress"] and not row["outputs"]:
                row["outputs"] = [row["conversion_progress"]["output"]]
            build_env = launch.get("environment", {})
            pipeline_path = path.with_name("sbd_build_progress.json")
            pipeline = read_json(pipeline_path)
            if (isinstance(pipeline, dict) and pipeline.get("kind") == "skillvla_build"
                    and pipeline.get("run_id") == identity):
                row["sbd_build_launch_path"] = str(pipeline_path)
            elif (row["work_dir"].rstrip("/").endswith("/train_skills/build_data")
                    and (build_env.get("ABC_SINGLE_GPU_BUILD") == "true"
                         or build_env.get("LIBERO_SINGLE_GPU_BUILD") == "true")
                    and build_env.get("SKILLSET_DIR")
                    and (build_env.get("ABC_EXPECTED_EPISODES") or build_env.get("LIBERO_EXPECTED_EPISODES"))):
                row["sbd_build_launch_path"] = str(manifest)
            elif rows.get(key, {}).get("sbd_build_launch_path"):
                row["sbd_build_launch_path"] = rows[key]["sbd_build_launch_path"]
            if any(launch.get("environment", {}).get(key) for key in
                   ("DP_ABLATION_SETTINGS_JSON", "DP_ABLATION_SETTINGS_FILE")):
                row["sbd_eval_launch_path"] = str(manifest)
            elif rows.get(key, {}).get("sbd_eval_launch_path"):
                row["sbd_eval_launch_path"] = rows[key]["sbd_eval_launch_path"]
            # The journal and latest status file describe the same attempt.
            if key not in rows or not rows[key]["terminal"]:
                rows[key] = row
        except (OSError, ValueError, TypeError):
            continue
    # Group worker events are individual models; omit their launcher container.
    parents = {row["parent_run_id"] for row in rows.values() if row["parent_run_id"]}
    for row in rows.values():
        row["container"] = row["run_id"] in parents
    return rows
