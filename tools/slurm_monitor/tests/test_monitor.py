from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.client import HTTPConnection
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import codex
import slurm
from monitor import DEFAULT_COMPLETION_PROMPT, Monitor
from server import HTTPServer

THREAD = "01a13faa-4bbb-7ca3-8d35-57c2d849bce5"


def job(state="RUNNING", identifier="123", submit="2026-10-24T12:00:00"):
    return {"job_id": identifier, "job_name": "stage1", "state": state,
            "terminal": state in slurm.TERMINAL, "submitted_at": submit,
            "exit_code": "0:0", "elapsed": "01:00:00", "outputs": ["/repo/outputs/model"]}


class FakeSlurm:
    def __init__(self):
        self.rows = [job()]
        self.error = None
        self.cancelled = []

    def collect(self, tracked):
        if self.error:
            raise RuntimeError(self.error)
        return {slurm.job_key(row): row for row in self.rows}

    def enrich(self, row):
        return row

    def cancel(self, row):
        self.cancelled.append(row["job_id"])


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "connection_status", lambda config: {"configured": True, "session_found": True})
    fake = FakeSlurm()
    sent = []
    def sender(config, message):
        sent.append((dict(config), message))
        return {"status": "sent", "receipt": "accepted"}
    m = Monitor(tmp_path / "state", tmp_path, slurm=fake, sender=sender,
                defaults={"thread_id": THREAD, "completion_prompt": "", "completion_armed": False})
    m.sent = sent
    m.poll()
    yield m
    m.close()


def only(m):
    return next(iter(m.jobs))


def test_terminal_evaluation_reuses_unchanged_saved_counters(monitor, monkeypatch):
    previous = {**job('COMPLETED'), 'ended_at': '2026-10-24T13:00:00',
                'evaluation_progress': {'phase': 'final', 'percent': 100}}
    monkeypatch.setattr(monitor.evaluations, 'enrich',
                        lambda row: pytest.fail('Ended counters were rescanned'))
    assert monitor.evaluation_status(dict(previous), previous) == {
        'evaluation_progress': previous['evaluation_progress'], '_evaluation_checked': True}


def test_terminal_non_evaluation_is_not_probed_on_every_refresh(monitor, monkeypatch):
    calls = []
    monkeypatch.setattr(monitor.evaluations, 'enrich', lambda row: calls.append(row) or {})
    previous = {**job('COMPLETED'), 'ended_at': '2026-10-24T13:00:00'}
    previous.update(monitor.evaluation_status(previous, {}))
    assert monitor.evaluation_status(dict(previous), previous) == {'_evaluation_checked': True}
    assert len(calls) == 1


def test_terminal_allocation_metadata_reused_but_changed_outcome_is_refreshed(monitor, monkeypatch):
    monitor.slurm.rows = [{**job('COMPLETED'), 'log_paths': [], 'ended_at': '2026-10-24T13:00:00'}]
    monitor.poll()
    calls = []
    monkeypatch.setattr(monitor.slurm, 'enrich', lambda row: calls.append(row) or row)
    monitor.poll()
    assert not calls
    monitor.slurm.rows[0].update(state='FAILED', exit_code='1:0')
    monitor.poll()
    assert len(calls) == 1 and monitor.jobs[only(monitor)]['state'] == 'FAILED'


def test_slow_training_enrichment_does_not_block_snapshot(monitor, monkeypatch):
    import training
    row = {**job(), 'kind': 'training', 'run_id': 'test', 'job_name': 'train'}
    monkeypatch.setattr(training, 'collect', lambda *args: {'training:test': dict(row)})
    entered, release, answered = threading.Event(), threading.Event(), threading.Event()
    def slow(value):
        if value.get('kind') == 'training':
            entered.set()
            assert release.wait(5)
        return {}
    monkeypatch.setattr(monitor.evaluations, 'enrich', slow)
    worker = threading.Thread(target=monitor.poll)
    worker.start()
    snapshot = None
    try:
        assert entered.wait(2)
        snapshot = threading.Thread(target=lambda: (monitor.snapshot(), answered.set()))
        snapshot.start()
        assert answered.wait(1), 'Filesystem reads held the HTTP snapshot lock'
    finally:
        release.set()
        worker.join(5)
        if snapshot:
            snapshot.join(5)


def test_new_allocations_default_to_saved_failure_policy_and_automatic_delivery(tmp_path, monitor):
    fake = FakeSlurm()
    fake.rows = [job("PENDING", "124")]
    m = Monitor(tmp_path / "preset", tmp_path, slurm=fake, sender=monitor.sender,
                defaults={"thread_id": THREAD})
    try:
        m.poll()
        row = m.jobs[only(m)]
        assert row["prompt"] == DEFAULT_COMPLETION_PROMPT
        assert "저장공간부족으로 인한실패일 경우 재제출 금지" in row["prompt"]
        assert row["armed"] and row["armed_for_completion"]
        fake.rows = [job("FAILED", "124")]
        m.poll()
        assert m.deliver_one()
        assert monitor.sent[-1][1].startswith(DEFAULT_COMPLETION_PROMPT)
        m.poll()
        assert not m.deliver_one()
    finally:
        m.close()


def test_new_history_does_not_send_default_policy_automatically(tmp_path, monitor):
    fake = FakeSlurm()
    fake.rows = [job("FAILED", "124")]
    m = Monitor(tmp_path / "history-preset", tmp_path, slurm=fake, sender=monitor.sender)
    try:
        m.poll()
        row = m.jobs[only(m)]
        assert row["armed"] and row["prompt"] == DEFAULT_COMPLETION_PROMPT
        assert not row["armed_for_completion"]
        assert not m.deliver_one()
    finally:
        m.close()


def test_manual_prompt_and_opt_out_survive_poll_and_restart(tmp_path, monitor):
    folder = tmp_path / "opt-out"
    fake = FakeSlurm()
    m = Monitor(folder, tmp_path, slurm=fake, sender=monitor.sender)
    m.poll()
    m.update_job(only(m), {"prompt": "custom instruction", "armed": False})
    m.poll()
    m.close()
    restored = Monitor(folder, tmp_path, slurm=fake, sender=monitor.sender)
    try:
        restored.poll()
        row = restored.jobs[only(restored)]
        assert row["prompt"] == "custom instruction" and not row["armed"]
    finally:
        restored.close()


def test_no_prompt_means_no_message_even_after_completion(monitor):
    monitor.slurm.rows = [job("COMPLETED")]
    monitor.poll()
    assert not monitor.deliver_one()
    assert not monitor.sent
    assert monitor.jobs[only(monitor)]["delivery"]["status"] == "none"


def test_armed_prompt_sends_once_and_preserves_user_text(monitor):
    key = only(monitor)
    prompt = '노션 SR 갱신\n"quotes" `literal` $(touch /tmp/do-not-run)'
    monitor.update_job(key, {"prompt": prompt, "armed": True})
    monitor.poll()
    assert not monitor.deliver_one()
    monitor.slurm.rows = [job("COMPLETED")]
    monitor.poll()
    assert monitor.deliver_one()
    assert monitor.sent[0][1].startswith(prompt + "\n\n---")
    assert '"job_id": "123"' in monitor.sent[0][1]
    assert monitor.sent[0][0]["thread_id"] == THREAD
    for _ in range(3):
        monitor.poll()
        assert not monitor.deliver_one()
    assert len(monitor.sent) == 1
    assert monitor.jobs[key]["events"][0]["prompt"] == prompt


@pytest.mark.parametrize("state", ["FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"])
def test_failure_states_are_reported_without_claiming_success(monitor, state):
    monitor.update_job(only(monitor), {"prompt": "실패면 원인을 알려줘", "armed": True})
    monitor.slurm.rows = [job(state)]
    monitor.poll()
    monitor.deliver_one()
    assert f'"state": "{state}"' in monitor.sent[0][1]


def test_history_prompt_save_does_not_send_without_explicit_action(monitor):
    monitor.slurm.rows = [job("COMPLETED")]
    monitor.poll()
    key = only(monitor)
    monitor.update_job(key, {"prompt": "과거 결과 정리", "armed": True})
    monitor.poll()
    assert not monitor.deliver_one()
    monitor.request_send(key)
    assert monitor.deliver_one()
    with pytest.raises(ValueError, match="이미"):
        monitor.request_send(key)


def test_disabled_prompt_never_queues(monitor):
    monitor.update_job(only(monitor), {"prompt": "실행하지 않음", "armed": False})
    monitor.slurm.rows = [job("COMPLETED")]
    monitor.poll()
    assert not monitor.deliver_one()


def test_queue_failure_and_missing_entry_never_imply_completion(monitor):
    monitor.update_job(only(monitor), {"prompt": "종료 후 실행", "armed": True})
    monitor.slurm.rows = []
    monitor.poll()
    assert monitor.jobs[only(monitor)]["state"] == "RUNNING"
    monitor.slurm.error = "sacct offline"
    monitor.poll()
    assert monitor.poll_error == "sacct offline"
    assert not monitor.deliver_one()


def test_requeue_keeps_prompt_without_notifying(monitor):
    monitor.update_job(only(monitor), {"prompt": "유지할 지시", "armed": True})
    monitor.slurm.rows = [job("PENDING", submit="2026-10-24T13:00:00")]
    monitor.poll()
    assert len(monitor.jobs) == 1
    row = monitor.jobs[only(monitor)]
    assert row["prompt"] == "유지할 지시" and row["armed"]
    assert not monitor.deliver_one()


def test_unarmed_active_jobs_are_still_reconciled(monitor):
    monitor.update_job(only(monitor), {"prompt": "저장된 지시", "armed": False})
    seen = []
    original = monitor.slurm.collect
    def collect(tracked):
        seen.extend(tracked)
        return original(tracked)
    monitor.slurm.collect = collect
    monitor.slurm.rows = [job("COMPLETED")]
    monitor.poll()
    assert [row["job_id"] for row in seen] == ["123"]
    assert monitor.jobs[only(monitor)]["terminal"]
    assert monitor.jobs[only(monitor)]["prompt"] == "저장된 지시"
    assert not monitor.deliver_one()


@pytest.mark.parametrize("state", ["REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED"])
def test_requeued_allocations_are_displayed_as_waiting(monitor, state):
    monitor.slurm.rows = [job(state)]
    monitor.poll()
    assert monitor.snapshot()["jobs"][0]["group"] == "pending"


def test_unarmed_requeued_job_moves_to_latest_terminal_identity(monitor):
    monitor.update_job(only(monitor), {"prompt": "기존 지시 보존", "armed": False})
    monitor.slurm.rows = [job("CANCELLED", submit="2026-10-24T13:00:00")]
    monitor.poll()
    assert len(monitor.jobs) == 1
    row = monitor.jobs[only(monitor)]
    assert row["terminal"] and row["prompt"] == "기존 지시 보존"
    assert not row["armed"] and not monitor.deliver_one()


def test_restart_retains_sent_receipt_and_never_sends_twice(monitor):
    monitor.update_job(only(monitor), {"prompt": "한 번", "armed": True})
    monitor.slurm.rows = [job("COMPLETED")]
    monitor.poll()
    monitor.deliver_one()
    directory = monitor.store.directory
    monitor.close()
    new = Monitor(directory, monitor.config["project_root"], slurm=monitor.slurm, sender=monitor.sender)
    try:
        new.poll()
        assert not new.deliver_one()
        assert new.jobs[only(new)]["delivery"]["status"] == "sent"
    finally:
        new.close()


def test_restart_during_delivery_requires_manual_reconciliation(monitor):
    row = monitor.jobs[only(monitor)]
    row.update(prompt="지시", armed=True)
    row["delivery"] = {"status": "sending"}
    monitor.save()
    directory = monitor.store.directory
    monitor.close()
    new = Monitor(directory, monitor.config["project_root"], slurm=monitor.slurm, sender=monitor.sender)
    try:
        new.poll()
        assert new.jobs[only(new)]["delivery"]["status"] == "uncertain"
        assert not new.deliver_one()
    finally:
        new.close()


def test_failure_does_not_retry_in_background(monitor):
    calls = []
    def failing(*args):
        calls.append(args)
        return {"status": "failed", "error": "no daemon"}
    monitor.sender = failing
    monitor.update_job(only(monitor), {"prompt": "지시", "armed": True})
    monitor.slurm.rows = [job("COMPLETED")]
    monitor.poll()
    monitor.deliver_one()
    monitor.poll()
    assert not monitor.deliver_one()
    assert len(calls) == 1
    monitor.request_send(only(monitor))
    assert monitor.deliver_one()
    assert len(calls) == 2


def test_save_during_send_cannot_change_payload(monitor):
    key = only(monitor)
    monitor.update_job(key, {"prompt": "원문", "armed": True})
    monitor.slurm.rows = [job("COMPLETED")]
    monitor.poll()
    def sending(config, message):
        with pytest.raises(ValueError, match="전송 중"):
            monitor.update_job(key, {"prompt": "다른 지시"})
        with pytest.raises(ValueError, match="전송 중"):
            monitor.configure({"thread_id": THREAD})
        return {"status": "sent"}
    monitor.sender = sending
    monitor.deliver_one()
    assert monitor.jobs[key]["delivery"]["prompt"] == "원문"


@pytest.mark.parametrize("values", [{"interval": 1}, {"thread_id": "bad"}, {"thread_id": None}, {"codex_remote": "http://bad"}])
def test_invalid_connection_settings_rejected(monitor, values):
    with pytest.raises(ValueError):
        monitor.configure(values)


def test_prompt_and_labels_survive_polling_and_state_is_private(monitor):
    key = only(monitor)
    monitor.update_job(key, {"prompt": "저장됨", "output_label": "직접 보정한 폴더"})
    monitor.poll()
    assert monitor.snapshot()["jobs"][0]["display_name"] == "직접 보정한 폴더"
    assert json.loads(monitor.store.path.read_text())["jobs"][key]["prompt"] == "저장됨"
    assert monitor.store.path.stat().st_mode & 0o077 == 0
    with pytest.raises(RuntimeError, match="이미 실행"):
        Monitor(monitor.store.directory, monitor.config["project_root"])


def test_sender_uses_argv_with_exact_text_and_explicit_codex_home(tmp_path):
    seen = []
    def runner(args, **kwargs):
        seen.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, stdout="Queued message", stderr="")
    config = {"codex_command": "codex", "thread_id": THREAD, "codex_home": str(tmp_path),
              "project_root": str(tmp_path), "codex_remote": "unix:///tmp/test.sock"}
    message = '한글\n`literal` $(literal) "quotes"'
    assert codex.send(config, message, runner)["status"] == "sent"
    args, options = seen[0]
    assert args == ["codex", "--remote", "unix:///tmp/test.sock", "queue", "--thread", THREAD, "--message", message]
    assert options["env"]["CODEX_HOME"] == str(tmp_path)
    assert "shell" not in options


def test_sender_timeout_is_ambiguous_not_safe_to_automatically_retry(tmp_path):
    def runner(args, **kwargs):
        raise subprocess.TimeoutExpired(args, 45)
    result = codex.send({"thread_id": THREAD, "project_root": str(tmp_path)}, "test", runner)
    assert result["status"] == "uncertain"


def test_slurm_parsers_keep_user_arrays_and_actual_failure():
    text = ("123_2|S1eval|CANCELLED by 1025|0:15|1:00|6:00|2026-10-24T12:00:00|start|end|/repo|me\n"
            "124|other|COMPLETED|0:0|1:00|6:00|submit|start|end|/repo|other\n"
            "123_2.batch|batch|COMPLETED|0:0|1:00|6:00|submit|start|end|/repo|me\n")
    rows = slurm.parse_accounting(text, "me")
    assert len(rows) == 1
    row = next(iter(rows.values()))
    assert row["state"] == "CANCELLED" and row["terminal"]
    queue = slurm.parse_queue("123_2|RUNNING|S1eval|1:00|6:00|node100|submit|start\n")
    assert not queue[0]["terminal"]
    assert slurm.expand_log_path("logs/%x_%A_%a.out", row) == "logs/S1eval_123_2.out"


def test_slurm21_query_uses_supported_fields_and_queue_overrides_stale_sacct():
    commands = []
    def runner(args):
        commands.append(args)
        if args[0] == "squeue":
            return "123|PENDING|stage1|0:00|6:00|Resources|2026-10-24T12:00:00|N/A\n"
        return "123|stage1|COMPLETED|0:0|1:00|6:00|2026-10-24T12:00:00|start|end|/repo|me\n"
    rows = slurm.Slurm("me", runner=runner).collect()
    row = next(iter(rows.values()))
    assert row["state"] == "PENDING" and not row["terminal"]
    assert all("StdOut" not in " ".join(command) for command in commands)


def test_old_unarmed_job_outside_history_is_queried_by_id():
    commands = []
    def runner(args):
        commands.append(args)
        if args[0] == "sacct" and "-j" in args:
            return "123|stage1|COMPLETED|0:0|1:00|6:00|2026-10-24T12:00:00|start|end|/repo|me\n"
        return ""
    rows = slurm.Slurm("me", runner=runner).collect([{**job(), "armed": False}])
    assert next(iter(rows.values()))["terminal"]
    assert any("-j" in args and args[args.index("-j") + 1] == "123" for args in commands)


def test_stale_requeued_accounting_attempt_is_replaced_by_latest_id_query():
    def runner(args):
        if args[0] == "squeue":
            return ""
        if "-j" in args:
            return "123|stage1|CANCELLED|0:0|1:00|6:00|2026-10-24T13:00:00|start|end|/repo|me\n"
        return "123|stage1|REQUEUED|0:0|1:00|6:00|2026-10-24T12:00:00|start|end|/repo|me\n"
    rows = slurm.Slurm("me", runner=runner).collect()
    assert len(rows) == 1
    row = next(iter(rows.values()))
    assert row["state"] == "CANCELLED" and row["terminal"]
    assert row["submitted_at"] == "2026-10-24T13:00:00"


def test_live_requeue_identity_does_not_leave_old_running_accounting_row():
    def runner(args):
        if args[0] == "squeue":
            return "123|PENDING|stage1|0:00|6:00|Resources|2026-10-24T13:00:00|N/A\n"
        return "123|stage1|REQUEUED|0:0|1:00|6:00|2026-10-24T12:00:00|start|end|/repo|me\n"
    rows = slurm.Slurm("me", runner=runner).collect()
    assert len(rows) == 1
    assert next(iter(rows.values()))["state"] == "PENDING"


def test_empty_confirmation_does_not_invent_a_terminal_state():
    def runner(args):
        if args[0] == "squeue" or "-j" in args:
            return ""
        return "123|stage1|RUNNING|0:0|1:00|6:00|2026-10-24T12:00:00|start|Unknown|/repo|me\n"
    rows = slurm.Slurm("me", runner=runner).collect()
    assert next(iter(rows.values()))["state"] == "RUNNING"
    assert not next(iter(rows.values()))["terminal"]


def test_grouped_job_uses_all_child_output_folders():
    text = "output : /repo/base\nSTART modelA pid=1 output=/repo/modelA logs=/x\nSTART modelB pid=2 output=/repo/modelB logs=/y\n"
    assert slurm.output_paths(text) == ["/repo/modelA", "/repo/modelB"]
    assert slurm.output_paths("output  : /repo/model\nDONE -> /repo/model\n") == ["/repo/model"]


def test_pending_folder_uses_unique_submission_snapshot_not_current_yaml(tmp_path):
    directory = tmp_path / ".config_snapshots/stage1_eval_config.yaml.20261024-120000_1_1"
    directory.mkdir(parents=True)
    (directory / "stage1_eval_config.yaml").write_text('output_name: "original_model"\n')
    (tmp_path / "stage1_eval_config.yaml").write_text('output_name: "new_model"\n')
    result = slurm.snapshot_output(tmp_path, "2026-10-24T12:00:01")
    assert Path(result[0]).name == "original_model"
    duplicate = tmp_path / ".config_snapshots/stage1_eval_config.yaml.20261024-120000_2_2"
    duplicate.mkdir()
    (duplicate / "stage1_eval_config.yaml").write_text('output_name: "ambiguous"\n')
    assert slurm.snapshot_output(tmp_path, "2026-10-24T12:00:01") is None


def test_http_requires_origin_and_session_token(monitor):
    server = HTTPServer(("127.0.0.1", 0), monitor)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request("GET", "/api/state")
        response = conn.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200 and payload["jobs"]
        body = json.dumps({"key": only(monitor), "values": {"prompt": "UI에서 저장"}})
        conn.request("POST", "/api/job", body, {"Content-Type": "application/json"})
        response = conn.getresponse(); response.read()
        assert response.status == 403
        headers = {"Content-Type": "application/json", "X-Monitor-Token": payload["token"], "Origin": "https://outside.invalid"}
        conn.request("POST", "/api/job", body, headers)
        response = conn.getresponse(); response.read()
        assert response.status == 403
        headers.pop("Origin")
        conn.request("POST", "/api/cancel", json.dumps({"key": only(monitor)}))
        response = conn.getresponse(); response.read()
        assert response.status == 403
        assert not monitor.slurm.cancelled
        conn.request("POST", "/api/cancel", json.dumps({"key": only(monitor)}), headers)
        response = conn.getresponse(); response.read()
        assert response.status == 200
        assert monitor.slurm.cancelled == ["123"]
        conn.request("POST", "/api/job", body, headers)
        response = conn.getresponse(); response.read()
        assert response.status == 200
        assert monitor.jobs[only(monitor)]["prompt"] == "UI에서 저장"
        conn.request("GET", "/", headers={"Host": "outside.invalid"})
        response = conn.getresponse(); response.read()
        assert response.status == 403
        conn.close()
    finally:
        server.shutdown(); server.server_close(); thread.join()


def test_cancel_preserves_instructions_and_waits_for_actual_terminal_state(monitor):
    key = only(monitor)
    monitor.update_job(key, {"prompt": "원문 그대로\n취소면 원인만 확인", "armed": True, "output_label": "내 폴더"})
    before = {field: monitor.jobs[key][field] for field in ("prompt", "armed", "armed_for_completion", "output_label", "delivery", "events")}
    monitor.cancel_job(key)
    assert monitor.slurm.cancelled == ["123"]
    assert {field: monitor.jobs[key][field] for field in before} == before
    assert monitor.jobs[key]["state"] == "RUNNING"
    assert not monitor.deliver_one()
    monitor.poll()
    assert monitor.jobs[key]["cancel"]["status"] == "requested"
    with pytest.raises(ValueError, match="이미 취소"):
        monitor.cancel_job(key)
    monitor.slurm.rows = [job("CANCELLED")]
    monitor.poll()
    assert monitor.deliver_one()
    assert monitor.sent[0][1].startswith(before["prompt"] + "\n\n---")
    assert '"state": "CANCELLED"' in monitor.sent[0][1]


def test_cancel_failure_does_not_change_prompt_or_mark_terminal(monitor):
    monitor.update_job(only(monitor), {"prompt": "저장됨", "armed": True})
    def fail(row):
        raise RuntimeError("응답 시간 초과")
    monitor.slurm.cancel = fail
    with pytest.raises(ValueError, match="시간 초과"):
        monitor.cancel_job(only(monitor))
    row = monitor.jobs[only(monitor)]
    assert row["cancel"]["status"] == "uncertain"
    assert not row["terminal"] and row["armed"] and row["prompt"] == "저장됨"
    assert not monitor.deliver_one()


def test_terminal_job_cannot_be_cancelled(monitor):
    monitor.slurm.rows = [job("COMPLETED")]
    monitor.poll()
    with pytest.raises(ValueError, match="실행 중"):
        monitor.cancel_job(only(monitor))
    assert not monitor.slurm.cancelled


@pytest.mark.parametrize("identifier", ["123", "123_2", "123+1"])
def test_scancel_only_runs_for_verified_owner_and_submission(identifier):
    commands = []
    def runner(args):
        commands.append(args)
        return identifier + "|me|RUNNING|2026-10-24T12:00:00\n" if args[0] == "squeue" else ""
    slurm.Slurm("me", runner=runner).cancel(job(identifier=identifier))
    assert commands[-1] == ["scancel", "--user", "me", identifier]


@pytest.mark.parametrize("reply", ["", "123|other|RUNNING|2026-10-24T12:00:00\n",
    "123|me|RUNNING|2026-10-24T13:00:00\n", "123|me|COMPLETED|2026-10-24T12:00:00\n"])
def test_scancel_rejects_missing_foreign_reused_or_ended_job(reply):
    commands = []
    def runner(args):
        commands.append(args)
        return reply
    with pytest.raises(ValueError):
        slurm.Slurm("me", runner=runner).cancel(job())
    assert all(args[0] != "scancel" for args in commands)


@pytest.mark.parametrize("identifier", ["--user=other", "123;touch /tmp/x", "123_[1-5]"])
def test_scancel_rejects_options_shell_text_and_collapsed_arrays(identifier):
    with pytest.raises(ValueError):
        slurm.Slurm("me", runner=lambda args: pytest.fail("must not run")).cancel(job(identifier=identifier))


def test_armed_instructions_and_receipts_survive_upgrade_restart(monitor):
    key = only(monitor)
    monitor.update_job(key, {"prompt": "기존\n종료 후 지시", "armed": True, "output_label": "이름 유지"})
    before = json.loads(monitor.store.path.read_text())
    monitor.close()
    new = Monitor(monitor.store.directory, monitor.config["project_root"], slurm=monitor.slurm, sender=monitor.sender)
    try:
        new.poll()
        for field in ("prompt", "armed", "armed_for_completion", "output_label", "delivery", "events"):
            assert new.jobs[key][field] == before["jobs"][key][field]
        assert new.config == before["config"]
        assert not new.deliver_one()
    finally:
        new.close()


def test_training_metrics_keep_abbreviations_and_exact_checkpoint_steps():
    assert slurm.training_steps("schedule : steps=100000\nINFO step:63.2K smpl:1M loss:0.1\n") == (63200, 100000, True)
    assert slurm.training_steps("INFO step:63,200 smpl:1M\n") == (63200, None, False)
    assert slurm.training_steps("INFO step:60K smpl:1M\nCheckpoint policy after step 60000\n") == (60000, None, False)
    assert slurm.training_steps("eval task step:100\n") == (None, None, False)
    assert slurm.training_steps("INFO t_train.py:1014 cfg.steps=100000 (100K)\n"
                                "INFO step:500 smpl:8K loss:0.1\n") == (500, 100000, False)
    assert slurm.training_steps("schedule: steps=20000\nINFO cfg.steps=100000 (100K)\n"
                                "INFO step:1K smpl:16K\n") == (1000, 100000, True)


def test_fsq_epoch_logs_resolve_output_and_progress_without_loading_checkpoints(tmp_path):
    output = str(tmp_path / 'FSQ3332_put_relative')
    text = (f'Output    : {output}\n[FSQ] Loaded 10258 skills\n'
            '[FSQ-v3]   50/2000 train=0.15 pair-w=0 val=0.14\n'
            '[FSQ-v3]  170/2000 train=0.14 pair-w=0.1\n')
    assert slurm.output_paths(text) == [output]
    row = {**job(), 'job_name': 'ABC_FSQ', 'work_dir': '/repo/train_skills/FSQ',
           'outputs': slurm.output_paths(text)}
    progress = slurm.training_progress(row, {'/fsq.out': text})[0]
    assert (progress['step'], progress['total'], progress['unit']) == (170, 2000, 'epoch')
    assert progress['output'] == output and progress['approximate'] is False
    # FSQ model tensors are not LeRobot training-state files. Never use an
    # unrelated/stale step counter from an output directory as epoch progress.
    checkpoint = Path(output) / 'checkpoints/last/training_state'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'training_step.json').write_text('{"step":100000}')
    assert slurm.training_progress(row, {'/fsq.out': text})[0]['step'] == 170
    assert slurm.training_progress({**row, 'job_name': 'FSQ_eval'}, {'/log': text}) == []


def test_training_live_counter_requires_matching_run_and_output(tmp_path):
    status = tmp_path / 'training_status.json'
    live = status.with_name('training_progress.json')
    output = str(tmp_path / 'model')
    row = {**job(), 'outputs': [output], 'status_path': str(status), 'run_id': 'new-run'}
    logs = {'/log': 'INFO cfg.steps=20000\n'}
    live.write_text(json.dumps({'run_id': 'new-run', 'output': output, 'step': 2, 'total': 20000}))
    assert slurm.training_progress(row, logs)[0]['step'] == 2
    live.write_text(json.dumps({'run_id': 'old-run', 'output': output, 'step': 19000, 'total': 20000}))
    assert slurm.training_progress(row, logs)[0]['step'] is None
    event_progress = tmp_path / 'progress/new-run.json'
    event_progress.parent.mkdir()
    event_progress.write_text(json.dumps({'run_id': 'new-run', 'output': output, 'step': 5, 'total': 20000}))
    assert slurm.training_progress(row, logs)[0]['step'] == 5


@pytest.mark.parametrize('saved_micro_step', [None, 32000])
def test_live_optimizer_clock_overrides_micro_batch_logs_and_checkpoints(tmp_path, saved_micro_step):
    output = tmp_path / 'model'
    status = tmp_path / 'training_status.json'
    live = tmp_path / 'progress' / 'groot-run.json'
    live.parent.mkdir()
    live.write_text(json.dumps({'run_id': 'groot-run', 'output': str(output),
                               'step': 2136, 'total': 10000,
                               'optimizer_step': 2136, 'native_micro_step': 34176}))
    if saved_micro_step is not None:
        checkpoint = output / 'checkpoints/last'
        (checkpoint / 'pretrained_model').mkdir(parents=True)
        (checkpoint / 'training_state').mkdir()
        (checkpoint / 'pretrained_model/train_config.json').write_text('{"steps":160000}')
        (checkpoint / 'training_state/training_step.json').write_text(
            json.dumps({'step': saved_micro_step}))
    row = {**job(), 'outputs': [str(output)], 'status_path': str(status), 'run_id': 'groot-run'}
    progress = slurm.training_progress(row, {'/log': 'cfg.steps=160000\nstep:34K smpl:34K\n'})[0]
    assert (progress['step'], progress['total'], progress['approximate']) == (2136, 10000, False)
    assert progress['source'] == str(live)


def test_fsq_initialization_does_not_claim_calibration_is_a_finished_epoch():
    text = ('schedule : epochs=2000\n[FSQ-v3] trajectories=10258 train=9231 val=1027\n'
            '[FSQ-v3] z_head init calibration: samples=9231, codebook 7->54 active\n')
    progress = slurm.training_progress({**job(), 'job_name': 'ABC_FSQ'}, {'/log': text})[0]
    assert (progress['step'], progress['total'], progress['unit']) == (None, 2000, 'epoch')


def test_fresh_pi05_progress_has_target_before_any_checkpoint(tmp_path):
    output = str(tmp_path / 'model')
    row = {**job(), 'job_name': 'pi05_ABC_PT', 'work_dir': '/repo/abc/train_pi05/PT', 'outputs': [output]}
    logs = {'/log': 'INFO cfg.steps=100000 (100K)\nINFO step:500 smpl:8K\n'}
    progress = slurm.training_progress(row, logs)[0]
    assert (progress['step'], progress['total']) == (500, 100000)
    assert progress['step'] / progress['total'] * 100 == .5


def test_fresh_training_target_falls_back_only_to_matching_guard_config(tmp_path):
    output = str(tmp_path / 'model');guard = tmp_path / 'guard';guard.mkdir()
    row = {**job(), 'outputs': [output], 'resource_status_path': str(guard / 'status.json')}
    logs = {'/log': 'INFO step:500 smpl:8K\n'}
    metadata = {'output': output, 'config': {'steps': 100000}}
    (guard / 'trainer.json').write_text(json.dumps(metadata))
    assert slurm.training_progress(row, logs)[0]['total'] == 100000
    metadata['output'] = str(tmp_path / 'other_model')
    (guard / 'trainer.json').write_text(json.dumps(metadata))
    assert slurm.training_progress(row, logs)[0]['total'] is None


def test_training_checkpoint_fallback_and_rounded_live_log(tmp_path):
    checkpoint = tmp_path / "model/checkpoints/last"
    (checkpoint / "pretrained_model").mkdir(parents=True)
    (checkpoint / "training_state").mkdir()
    (checkpoint / "pretrained_model/train_config.json").write_text('{"steps": 100000}')
    (checkpoint / "training_state/training_step.json").write_text('{"step": 50000}')
    row = {**job(), "work_dir": "/repo/PT/VSA", "outputs": [str(tmp_path / "model")]}
    progress = slurm.training_progress(row, {})[0]
    assert (progress["step"], progress["total"], progress["approximate"]) == (50000, 100000, False)
    progress = slurm.training_progress(row, {"/log": "step:55K smpl:880K"})[0]
    assert (progress["step"], progress["approximate"]) == (55000, True)
    (checkpoint / "training_state/training_step.json").write_text('{incomplete')
    assert slurm.training_progress(row, {})[0]["step"] is None
    assert slurm.training_progress({**row, "job_name": "S1eval"}, {}) == []
    assert slurm.training_progress({**row, "work_dir": "/repo/PT/eval"}, {}) == []


def test_grouped_training_models_use_their_own_logs(tmp_path):
    a, b = str(tmp_path / "A"), str(tmp_path / "B")
    (tmp_path / "a.err").write_text("step:12K smpl:192K\n")
    (tmp_path / "b.err").write_text("step:9K smpl:144K\n")
    text = (f"schedule: steps=100000\nSTART a output={a} logs={tmp_path}/a.{{out,err}}\n"
            f"START b output={b} logs={tmp_path}/b.{{out,err}}\n")
    rows = slurm.training_progress({**job(), "outputs": [a, b]}, {"parent.out": text})
    assert [row["step"] for row in rows] == [12000, 9000]
    assert all(row["total"] == 100000 for row in rows)


@pytest.mark.parametrize('batch_flag', ['0', '1'])
def test_interactive_allocation_never_inherits_old_training_log(tmp_path, batch_flag):
    logs = tmp_path/'logs'
    logs.mkdir()
    old = logs/'stage1_123.err'
    old.write_text('output_dir: /repo/old_plan90\nschedule: steps=100000\nstep:56K smpl:896K\n')
    client = slurm.Slurm('me', runner=lambda args:
                         f'BatchFlag={batch_flag} Command=bash WorkDir={tmp_path}')
    row = client.enrich({**job(), 'outputs':['/repo/old_plan90'],
                         'training_progress':[{'step':56000}], 'snapshot_path':'/old/config',
                         'evaluation_progress':{'percent':50}})
    if batch_flag == '0':
        assert row['allocation_only'] is True
        assert row['outputs'] == row['training_progress'] == row['log_paths'] == []
        assert row['evaluation_progress'] is None
        assert 'snapshot_path' not in row
        assert old.is_file()
    else:
        assert not row.get('allocation_only')
        assert row['training_progress'][0]['step'] == 56000


def test_allocation_snapshot_hides_stale_progress_and_keeps_individual_training(monitor):
    key = only(monitor)
    monitor.jobs[key].update(allocation_only=True, outputs=['/repo/old_plan90'],
                             training_progress=[{'step':56000}], evaluation_progress={'percent':50})
    child = {**job(), 'kind':'training', 'run_id':'current', 'outputs':['/repo/new_plan30'],
             'training_progress':[{'step':27000,'total':100000}]}
    monitor.data['trainings']['training:current'] = child
    rows = {row['key']:row for row in monitor.snapshot()['jobs']}
    assert rows[key]['display_name'] == 'GPU 할당 #123'
    assert rows[key]['training_progress'] == rows[key]['outputs'] == []
    assert rows[key]['evaluation_progress'] is None
    assert rows['training:current']['training_progress'][0]['step'] == 27000
    assert rows['training:current']['display_name'] == 'new_plan30'
