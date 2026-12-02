# Yonsei workflow dispatch

Run any executable shell workflow under `lerobot/skillVLA` with `--yonsei`:

```bash
./submit_eval.sh --yonsei
./submit_train.sh --yonsei
./submit_build_all.sh --yonsei
```

The option is handled before local argument parsing, config snapshots, or Slurm
submission. Ordinary commands and sourced shell helpers keep their existing
behavior. Existing workflow arguments and config environment variables still
work; `--` ends remote-option parsing. `--yonsei --12345` selects an allocation
**on Yonsei**, rather than an allocation on the sending server.

Connection and GPU/partition/QoS settings come from
`lerobot/skillVLA/servers/yonsei.yaml`: `remote_host`, `remote_project_root`,
`train_gres`, and `slurm_profile`. Existing transfer overrides `YONSEI_HOST`,
`YONSEI_SCRATCH2_BASE`, or `YONSEI_PROJECT_ROOT` can select another workspace.
The target workspace must already have a working `.venv`, SSH access, rsync,
and Slurm. Model-specific environments such as `.venv_groot_lerobot` are reused
when installed there.

SkillVLA PT/FT simulator evaluation also reads `server_eval_num_gpus` and
`server_eval_max_workers_per_gpu` from this server profile, taking priority over
the experiment YAML's `eval_num_gpus` / `eval_max_workers_per_gpu`. Yonsei defaults
to four separate one-GPU jobs with one worker each; the experiment's local packing
remains unchanged. `--yonsei --JOB_ID` uses that allocation's single GPU instead.
Its resource requests are also overridden by `server_eval_cpus: 8`,
`server_eval_memory: 64G`, and `server_eval_time: '3:00:00'`. These apply per
one-GPU job on the next submission; existing job snapshots are unchanged.
These server overrides do not change episode count, replanning or training.

Before executing, the sender freezes the current code (including uncommitted
changes), YAMLs, experiment arguments, and selected input paths. The native
training/evaluation config resolvers identify required datasets/checkpoints.
Utility/report YAMLs and explicit file arguments supply additional input paths.
Inputs already in the remote workspace are reused; missing inputs are copied
with rsync through a staging directory and published without replacing an
existing destination. Checkpoint selectors such as `last` retain their native
meaning; use a numeric step to pin a specific save. Inputs should be complete
before starting a transfer.

Every launch uses its own code checkout under
`<remote_project_root>/.cache/yonsei_launches/<id>/project`, so changing local or
remote source files cannot move a queued shell reader's offsets. Data, models,
and training outputs use the destination workspace through links. New evaluation
launches also save reports at the matching path in the normal Yonsei workspace,
`<remote_project_root>/.../eval/outputs/<run>`. The frozen checkout links to that
run directory; monitoring and automatic collection read the normal workspace.
Older launches retain their original private output locations.
Its `console.log` and `status.json` track the launcher; Slurm tracks the jobs
it submits. Launcher completion does not mean training/evaluation completion.
Local receipts are under `.cache/yonsei_launches/<id>/`.

## Automatic result collection and Yonsei Desk

For resolved evaluation workflows, `--yonsei` automatically starts a persistent
local watcher. It tracks actual Slurm jobs (including all array elements), not
just the submitting shell. After successful completion it copies that run's
HTML, videos and statistics back to the corresponding local eval output folder.
The received folder always ends in `_yonsei`. If that name already belongs to
another run, a launch ID is inserted before `_yonsei`; existing results are
preserved. Datasets are not automatically downloaded.

Training launches automatically transfer completed checkpoints while training
continues. A nonempty `protect_checkpoints` list (under `training`, or at the
config root) restricts transfers to those steps; an absent/empty list transfers
every saved checkpoint. The trainer's effective protection list is used when
available. DP/SkillVLA/pi05 standard saves include model, processors, optimizer,
scheduler and RNG state; periodic FSQ epoch saves are also supported. This
applies to new `--yonsei` launches using the updated source snapshot.

Completed saves are sealed into a hard-link staging folder before native
retention, then collected by the lab watcher without blocking training on SSH.
The receiving run directory ends in `_yonsei`. Checkpoints are published only
after an rsync checksum and native checkpoint structure validation; interrupted
transfers retry. Existing local runs/checkpoints are never overwritten. After
verified receipt, only transfer staging links are removed remotely; original
training checkpoints remain subject to the normal training retention settings.
Yonsei Desk displays the selection, copied steps and retry state.

Transfers resume after connection failures. Results are staged in a hidden
directory, verified with rsync checksums, then published atomically. Absolute
references within reports/JSON are relocated, and `yonsei_origin.json` records
the source. Remote results remain in place. A failed evaluation is shown as
failed and is not automatically resubmitted. Transfer failures show a retry
status and preserve their partial download. The watcher survives terminal and
browser closure and catches up when this server reconnects.

## Completion notifications

Yonsei Desk can send confirmed training/evaluation completion messages to the
same conversation configured in Slurm Desk. Enable it in the private, ignored
`.cache/yonsei_desk/notifications.json` file:

```json
{"enabled": true, "enabled_at": 1796251800, "prompt": "Verify results and update the requested Notion rows."}
```

Use the current Unix timestamp for `enabled_at`. Existing live launches are armed
when observed; finished history is not replayed. Launcher success alone does not
trigger a completion notification: actual jobs, including every array element,
must reach a confirmed terminal state. Failed attempts are reported with their
actual state. The prompt should specify the authorized response to failures and
any restrictions on new jobs. The monitor itself does not submit evaluations or
write to Notion; it queues the instructions and evidence for the connected agent.

Each launch keeps `notification.json` beside its submission receipt. Sending runs
outside the polling thread. Accepted messages are never automatically resent;
ambiguous transport failures and interrupted sends require checking the target
conversation before manual retry. Disabling notifications does not change jobs,
checkpoint collection, or the saved Slurm Desk connection settings.

The unified Desk exposes **Yonsei Desk** at `/yonsei/` (default:
`http://127.0.0.1:8765/yonsei/`). It shows submitted Slurm IDs, queue/execution
state, completed episode counts, current success rate, per-model/task outcomes,
and result collection status. Completed local reports can be opened directly;
video range requests are supported. Episode statistics come from explicit
completed outcomes, not from the rollout's frame counter. Refreshing the Desk
does not restart an evaluation or submit GPU jobs.

Watcher receipts are in `.cache/yonsei_launches/<id>/`; consolidated state and
daemon logs are in `.cache/yonsei_desk/`. Only workflows launched with `--yonsei`
are tracked, not unrelated jobs belonging to other users or old manual runs.

The snapshot replaces sending-server GPU types, partition/QoS/node constraints,
scheduler mode, and project paths with Yonsei settings. CPU stages retain CPU
resources from the Yonsei profile. Checkpoint offloading back to Yonsei is
disabled on Yonsei itself. Credentials, local CUDA assignments, and the sending
server's Slurm allocation are not forwarded. No Pod is created and no RunPod/HF
upload is needed.

To inspect without launching:

```bash
./submit_eval.sh --yonsei-plan   # local resolution/transfer plan only; no SSH
./submit_eval.sh --yonsei-check  # also check SSH/environment/missing inputs; no writes/jobs
```

A dry-run option belonging to the underlying workflow still works remotely.
For example `STAGE1_EVAL_DRY_RUN=1 ./submit_eval.sh --yonsei` stages the recipe
and runs the native evaluator's submission dry run on Yonsei.

New `.sh` workflows should source `lerobot/skillVLA/remote.sh` at the beginning,
inside `if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then ...; fi`. The coverage check
in `tools/remote/tests/test_yonsei.py` catches omitted hooks.

Yonsei Desk, Slurm Desk and RunPod Desk share the same evaluation completion,
overall/task success bars, and training step/epoch progress renderer. Unknown
counters remain unknown. New training snapshots publish exact counters; jobs
already running use bounded reads of their private launch logs, with rounded
log counters marked approximate. The desk never loads model weights to monitor
progress. Run cards preserve their collapsed/expanded state when polling.
