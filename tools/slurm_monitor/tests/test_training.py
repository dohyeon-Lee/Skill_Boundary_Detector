from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_monitor import monitor, only
from monitor import DEFAULT_COMPLETION_PROMPT


def record(m, run="one", state="RUNNING", **extra):
    directory = Path(m.config["project_root"]) / ".cache/training_events"
    directory.mkdir(parents=True, exist_ok=True)
    value = {"run_id": run, "name": run, "job_id": "123", "state": state,
             "started_at": "2026-11-09T00:00:00+00:00", "outputs": ["/repo/" + run], **extra}
    (directory / (run + ".json")).write_text(json.dumps(value))
    return "training:" + run


def test_one_training_finishes_and_sends_while_gpu_and_other_training_continue(monitor):
    allocation_key = only(monitor)
    monitor.update_job(allocation_key, {"prompt": "keep allocation instruction", "armed": True})
    first = record(monitor)
    second = record(monitor, "two")
    monitor.poll()
    monitor.update_job(first, {"prompt": "transfer this model", "armed": True})
    record(monitor, state="COMPLETED", exit_code=0)
    monitor.poll()
    assert monitor.deliver_one()
    assert '"kind": "training"' in monitor.sent[0][1]
    assert '"allocation_state": "RUNNING"' in monitor.sent[0][1]
    assert monitor.jobs[allocation_key]["state"] == "RUNNING"
    assert monitor.jobs[allocation_key]["prompt"] == "keep allocation instruction"
    assert monitor.records[second]["state"] == "RUNNING"
    monitor.poll()
    assert not monitor.deliver_one()
    assert len(monitor.sent) == 1
    row = next(r for r in monitor.snapshot()["jobs"] if r["key"] == first)
    assert row["group"] == "training-ended" and not row["can_cancel"]
    with pytest.raises(ValueError):
        monitor.cancel_job(second)
    assert not monitor.slurm.cancelled


def test_timeout_does_not_claim_unfinished_training_completed(monitor):
    key = record(monitor)
    monitor.poll()
    monitor.update_job(key, {"prompt": "resume", "armed": True})
    monitor.slurm.rows[0].update(state="TIMEOUT", terminal=True, ended_at="2026-11-09T03:36:33")
    monitor.poll()
    assert monitor.records[key]["state"] == "INTERRUPTED"
    assert monitor.deliver_one()
    assert "TIMEOUT" in monitor.sent[0][1]


def test_worker_wait_is_visible_and_not_reported_as_started_or_completed(monitor):
    key = record(monitor, state='WAITING_FOR_WORKER', reason='worker recovering')
    monitor.poll()
    row = next(r for r in monitor.snapshot()['jobs'] if r['key'] == key)
    assert row['state'] == 'WAITING_FOR_WORKER' and not row['terminal']
    assert row['reason'] == 'worker recovering' and not row['can_cancel']
    assert not monitor.deliver_one()
    monitor.slurm.rows[0].update(state='TIMEOUT', terminal=True, ended_at='2026-11-09T03:36:33')
    monitor.poll()
    assert monitor.records[key]['state'] == 'INTERRUPTED'


def test_individual_stop_preserves_allocation_other_run_and_suppresses_auto_resume(monitor, monkeypatch):
    import monitor as module
    run = 'a' * 32
    first = record(monitor, run)
    second = record(monitor, 'b' * 32)
    monitor.poll()
    monitor.update_job(first, {'prompt': 'resume on failure', 'armed': True})
    calls = []
    root = Path(monitor.config['project_root'])
    receipt = root / '.cache/training_stops' / (run + '.json')
    def request(project, target):
        calls.append(target['run_id'])
        return str(receipt)
    monkeypatch.setattr(module.training_control, 'request', request)
    row = next(r for r in monitor.snapshot()['jobs'] if r['key'] == first)
    assert row['can_cancel']
    monitor.cancel_job(first)
    assert calls == [run] and not monitor.slurm.cancelled
    assert monitor.records[second]['state'] == 'RUNNING'
    assert not monitor.records[first]['armed_for_completion']
    monitor.poll()
    assert monitor.records[first]['cancel']['status'] == 'requested'
    receipt.parent.mkdir(parents=True)
    receipt.write_text('{"state":"STOPPED"}')
    monitor.poll()
    assert monitor.records[first]['state'] == 'CANCELLED'
    assert not monitor.deliver_one()
    assert not monitor.slurm.cancelled and monitor.records[second]['state'] == 'RUNNING'


def test_failed_trainer_and_retries_are_independent_and_survive_restart(monitor):
    first = record(monitor)
    monitor.poll()
    monitor.update_job(first, {"prompt": "inspect failure", "armed": True})
    record(monitor, state="FAILED", exit_code=137)
    monitor.poll()
    assert monitor.deliver_one()
    second = record(monitor, "retry")
    monitor.poll()
    monitor.poll()
    assert monitor.records[first]["delivery"]["status"] == "sent"
    assert monitor.records[second]["delivery"]["status"] == "none"
    assert not monitor.deliver_one()
    saved = json.loads(monitor.store.path.read_text())["trainings"]
    assert saved[first]["events"] and second in saved


def test_training_poll_survives_scheduler_query_failure(monitor):
    key = record(monitor)
    monitor.poll()
    monitor.update_job(key, {"prompt": "report", "armed": True})
    monitor.slurm.error = "sacct temporarily down"
    record(monitor, state="COMPLETED", exit_code=0)
    monitor.poll()
    assert monitor.deliver_one()
    assert "sacct" in monitor.poll_error


def test_import_legacy_live_status_and_never_autosend_historical_record(monitor):
    folder = Path(monitor.config["project_root"]) / ".cache/maintenance/live"
    folder.mkdir(parents=True)
    path = folder / "training_status.json"
    log = folder / "train.out"
    log.write_text("output    : /repo/legacy\nschedule  : steps=50000\n")
    path.write_text(json.dumps({"job_id": "123", "state": "RUNNING",
                              "started_at": "2026-11-08T13:08:23", "output": str(log)}))
    monitor.poll()
    legacy = next(r for r in monitor.snapshot()["jobs"] if r.get("kind") == "training")
    assert legacy["outputs"] == ["/repo/legacy"]
    assert legacy["started_at"].endswith("+00:00")
    key = record(monitor, "history", state="COMPLETED", exit_code=0)
    monitor.poll()
    monitor.update_job(key, {"prompt": "manual only", "armed": True})
    monitor.poll()
    assert not monitor.deliver_one()
    monitor.request_send(key)
    assert monitor.deliver_one()


def test_group_only_displays_independent_workers(monitor):
    record(monitor, "parent")
    record(monitor, "worker1", parent_run_id="parent")
    record(monitor, "worker2", parent_run_id="parent")
    monitor.poll()
    names = {r["run_id"] for r in monitor.snapshot()["jobs"] if r.get("kind") == "training"}
    assert names == {"worker1", "worker2"}


def test_resume_without_output_log_uses_guard_metadata(monitor):
    root = Path(monitor.config["project_root"])
    guard = root / "guard"
    guard.mkdir()
    output = root / "outputs/model"
    config = output / "checkpoints/last/pretrained_model"
    config.mkdir(parents=True)
    (config / "train_config.json").write_text(json.dumps({"steps": 100000}))
    (guard / "status.json").write_text(json.dumps({"state": "RUNNING"}))
    (guard / "trainer.json").write_text(json.dumps({"output": str(output)}))
    log = root / "resume.err"
    log.write_text("INFO step:96K smpl:2M ep:11K loss:0.16\n")
    key = record(monitor, outputs=[], error=str(log), resource_status_path=str(guard / "status.json"))
    monitor.poll()
    row = next(row for row in monitor.snapshot()["jobs"] if row["key"] == key)
    assert row["outputs"] == [str(output)]
    assert row["display_name"] == output.name
    assert row["training_progress"][0]["total"] == 100000
    assert row["training_progress"][0]["step"] == 96000


def test_training_uses_same_default_policy_without_notifying_group_container(monitor):
    monitor.config.update(completion_prompt=DEFAULT_COMPLETION_PROMPT, completion_armed=True)
    parent = record(monitor, "parent")
    worker = record(monitor, "worker", parent_run_id="parent")
    monitor.poll()
    row = monitor.records[worker]
    assert row["prompt"] == DEFAULT_COMPLETION_PROMPT and row["armed"]
    record(monitor, "parent", state="FAILED", exit_code=1)
    record(monitor, "worker", state="FAILED", parent_run_id="parent", exit_code=1)
    monitor.poll()
    assert monitor.deliver_one()
    assert '"run_id": "worker"' in monitor.sent[-1][1]
    assert not monitor.deliver_one()


def test_memory_protection_wait_is_not_terminal_or_automatically_resubmitted(monitor):
    resource=Path(monitor.config['project_root'])/'resource.json'
    resource.write_text(json.dumps({'state':'WAITING_FOR_MEMORY','reason':'newest trainer paused'}))
    key=record(monitor,resource_status_path=str(resource))
    monitor.poll()
    monitor.update_job(key,{'prompt':'retry failures','armed':True})
    monitor.poll()
    row=monitor.records[key]
    assert row['state']=='WAITING_FOR_MEMORY' and not row['terminal']
    assert row['reason']=='newest trainer paused'
    assert not monitor.deliver_one()
    resource.write_text(json.dumps({'state':'RUNNING'}))
    monitor.poll()
    assert monitor.records[key]['state']=='RUNNING'
    assert not monitor.deliver_one()


def test_unchanged_finished_attempt_does_not_reread_logs_or_new_checkpoints(monitor, monkeypatch):
    import training
    key = record(monitor, state="COMPLETED", exit_code=0)
    monitor.poll()
    saved = dict(monitor.records[key])
    monkeypatch.setattr(training, "read_log", lambda *args: pytest.fail("Finished logs reopened"))
    monkeypatch.setattr(training, "training_progress", lambda *args: pytest.fail("Finished checkpoint reopened"))
    monitor.poll()
    assert monitor.records[key]["training_progress"] == saved["training_progress"]
    assert monitor.records[key]["state"] == "COMPLETED"


def test_terminal_cache_invalidates_when_explicit_outcome_is_corrected(monitor):
    key = record(monitor, state="FAILED", exit_code=1)
    monitor.poll()
    record(monitor, state="COMPLETED", exit_code=0)
    monitor.poll()
    assert monitor.records[key]["state"] == "COMPLETED"
    assert monitor.records[key]["exit_code"] == 0


def test_terminal_cache_keeps_observing_stop_and_resource_records(monitor):
    root = Path(monitor.config["project_root"])
    resource = root / "resource.json"
    resource.write_text('{"state":"FAILED"}')
    run = "c" * 32
    key = record(monitor, run, state="FAILED", resource_status_path=str(resource))
    monitor.poll()
    resource.write_text('{"state":"CANCELLED","reason":"explicit stop"}')
    monitor.poll()
    assert monitor.records[key]["state"] == "CANCELLED"
    stop = root / ".cache/training_stops" / (run + ".json")
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text('{"state":"STOPPED","ended_at":1796160000}')
    monitor.poll()
    assert "개별 실행의 종료" in monitor.records[key]["reason"]


def test_active_attempt_refreshes_log_when_status_file_is_unchanged(monitor):
    root = Path(monitor.config["project_root"])
    log = root / "train.err"
    log.write_text("schedule : steps=100000\nINFO step:72K smpl:2M\n")
    key = record(monitor, error=str(log))
    monitor.poll()
    assert monitor.records[key]["training_progress"][0]["step"] == 72000
    log.write_text("schedule : steps=100000\nINFO step:73K smpl:2M\n")
    monitor.poll()
    assert monitor.records[key]["training_progress"][0]["step"] == 73000


def test_interrupted_cache_invalidates_when_allocation_changes(monitor):
    key = record(monitor)
    monitor.slurm.rows[0].update(state="NODE_FAIL", terminal=True, ended_at="2026-11-09T03:36:33")
    monitor.poll()
    assert monitor.records[key]["state"] == "INTERRUPTED"
    monitor.slurm.rows[0].update(state="RUNNING", terminal=False, ended_at="")
    monitor.poll()
    assert monitor.records[key]["state"] == "RUNNING"


def test_finished_journal_and_session_duplicate_read_logs_only_once(monitor, monkeypatch):
    import training
    root = Path(monitor.config["project_root"])
    log = root / "train.err"
    log.write_text("Checkpoint policy after step 100000\n")
    key = record(monitor, state="COMPLETED", error=str(log))
    source = root / ".cache/training_events/one.json"
    duplicate = root / ".cache/srun_sessions/session/training_status.json"
    duplicate.parent.mkdir(parents=True)
    duplicate.write_text(source.read_text())
    original = training.read_log
    calls = []
    def read(path):
        calls.append(path)
        return original(path)
    monkeypatch.setattr(training, "read_log", read)
    monitor.poll()
    assert calls == [str(log)]
    assert monitor.records[key]["state"] == "COMPLETED"


def test_status_json_cache_reopens_changed_record_without_hiding_completion(monitor, monkeypatch):
    import training
    key = record(monitor)
    source = Path(monitor.config["project_root"]) / ".cache/training_events/one.json"
    original = training.small_json
    calls = []
    def read(path):
        if str(path) == str(source):
            calls.append(path)
        return original(path)
    monkeypatch.setattr(training, "small_json", read)
    monitor.poll()
    monitor.poll()
    assert len(calls) == 1 and monitor.records[key]["state"] == "RUNNING"
    record(monitor, state="COMPLETED", exit_code=0)
    monitor.poll()
    assert len(calls) == 2 and monitor.records[key]["state"] == "COMPLETED"
