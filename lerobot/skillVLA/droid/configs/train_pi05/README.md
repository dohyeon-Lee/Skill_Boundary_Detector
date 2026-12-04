# DROID ordinary pi05 PT / FT

These are ordinary pi05 policies: no SkillVLA bottlenecks, DP, FSQ, Predictor,
Terminator, or skill labels are required. PT starts from the official
LeRobot `models/pi05_droid` weights and inherits the active global dataset/group.
FT follows `train_skillVLA/FT/newtask_ft_common_config.yaml` for dataset/group,
episode selection and `warm_start.pi05_checkpoint` (currently play PT100k).
The existing LIBERO pi05 native trainer, processor saving, flow-matching loss,
AdamW and checkpoint format are reused.

```bash
cd lerobot/skillVLA/droid/configs/train_pi05/PT
./submit_train.sh --dry-run       # resolve settings; no files/jobs created
./submit_train.sh --yonsei-plan   # portable input/resource plan; no SSH
./submit_train.sh --yonsei-check  # read-only remote prerequisite inspection
./submit_train.sh --yonsei        # prepare portable inputs, transfer missing inputs, submit
# Local existing allocation: ./submit_train.sh --JOB_ID

cd ../FT
./submit_train.sh --yonsei
```

Each stage has exactly one editable YAML, `pi05_PT_config.yaml` or
`pi05_FT_config.yaml`. `--config PATH` and `TRAIN_PI05_CONFIG` can select another
configuration. With `newtask_ft_common` enabled, change the shared data selection
only in that common YAML; pi05 keeps its own batch/LR/schedule/camera/action settings.
Standalone legacy YAMLs without this flag still accept a local `dataset` override
or inherit the global dataset/group.

Set the common `dataset.episode_ids: [0, 1]` to select two demonstrations without
deleting, renumbering or rebuilding the corpus. Output names include a selection
hash. Standalone recipes without common inheritance can set `pretrained_model` to
`outputs_DROID/pi05_PT/<run>/checkpoints/100000/pretrained_model`; this loads only
the PT model weights, with a new FT optimizer, scheduler and W&B run.
Subset runs use a separate linked-video training view. Dataset-stat mode fits
state/action normalization only on the selected episodes; pretrained-stat mode
retains the warm-start checkpoint's statistics. Neither changes the source data.

## Interface and defaults

`action_space` in either PT/FT YAML selects `joint_velocity` (default) or
`joint_position` (recorded absolute target angles in radians, not measured
angles and not angle differences). Both use seven measured joint angles plus
gripper as proprioception, and keep the gripper action absolute. Position mode
requires `source.action.joint_position` in the converted data and dataset-fitted
normalization; official velocity normalizers cannot be reused. It creates a
separate `*_pi05_joint_position` view and `_joint_position` run suffix without
re-encoding video or changing the velocity dataset. The official pi05_droid
weights remain the warm start, with a fresh optimizer for a new run. Deploy a
position-trained policy using absolute joint targets and its saved normalizer,
rather than passing those outputs to the DROID velocity adapter.

The [official DROID adapter](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/droid_policy.py)
uses an exterior view plus wrist, 7 measured joint positions plus gripper state,
and 7 joint velocity commands plus an absolute gripper action. The
[released pi05 DROID configuration](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py)
has a 15-step prediction horizon. We preserve that interface and horizon:

- Select exterior_1 or exterior_2 explicitly; coffee has only exterior_1.
  Both camera names map to the official base/wrist slots. As in the project's
  LIBERO and SkillVLA workflows, only these two real images are encoded; the
  official adapter's masked third slot is omitted to avoid its image/token
  computation. The original pi05_droid weights remain unchanged at warm start.
  Full-state resume also supports removing the exact legacy masked right-wrist
  slot while keeping both real cameras, normalizers, optimizer, scheduler and
  W&B history. Other camera changes are rejected.
- Inputs are resized with padding to 224, preserving aspect ratio. Language
  comes from each episode's recorded task; normalized state is discretized by
  the existing pi05 state tokenizer. No EEF start-position grounding is applied
  to joint angles, and no relative-action subtraction is applied to velocities.
  Optional `language_prompt` overrides only the instruction, preserving source
  metadata and the appended normalized state. PT currently uses
  `Interact with objects`; null keeps recorded tasks. The override is saved in
  the policy/processor and reused at inference. Padding remains fixed at 200.
- Actions/proprio have 8 real dimensions, padded by pi05 to its 32D internal
  interface. `vla_chunk_size` and `vla_replan_steps` inherit global (15 / 8).
- PT defaults to target-dataset quantile normalization; FT defaults to
  `normalization_stats: pretrained`, preserving the selected play PT checkpoint's
  state/action quantiles. FT output names append `_ptstats` so dataset-stat runs
  and their saved training state remain separate.
  PT/FT preparation automatically computes exact action quantiles from the
  selected joint-velocity or absolute joint-position targets across all selected
  frames. `pi05_exact_statistics.json` caches the source fingerprint, action
  space and episode selection so matching launches reuse the statistics. The
  source dataset is unchanged; full-dataset state statistics are preserved.
  `normalization_stats: pretrained` requires actual saved state/action
  normalizer tensors; the bare official download has none and is rejected in
  that mode. Resume always retains its saved statistics.
- PT: batch16/workers12, LR2.5e-5, constant after warmup1000, 100k steps, 10k saves.
  FT: batch16/workers4, LR2.5e-5, warmup500, 50k steps, 1k saves. These defaults
  follow the project's LIBERO runs, not a claim to reproduce PI's pretraining.
- VLM, vision and Expert are all trainable; no LoRA. Gradient checkpointing is
  initially false, or can be set to true / `{expert: false, llm: true, vision: false}`.
  Spawned persistent workers, prefetch4 and pinned memory are enabled.

Global `idle_filter.PT_PI05` and `FT_PI05` independently select training starts.
Full trajectories and future action chunks stay intact. On public DROID this
uses the original H5 commands mapped through preserved frame indices. Coffee
uses its explicitly derived DROID command `(target_joint - measured_joint)/0.2`,
not measured angular speed. Before remote submission, the lab produces a small
SHA-checked mask cache and transfers that cache, not the original raw H5 tree.
`--yonsei-check` does not create this cache; actual submission does.

## Saves and safety

Outputs are `outputs_DROID/pi05_PT/<run>` / `outputs_DROID/pi05_FT/<run>`.
Latest1 plus PT50k/100k or FT3k/5k/10k/50k are retained, using LIBERO's pi05 retention
only after a complete native save. Model, processors, optimizer, scheduler and
RNG are saved together. Reinvoking the same run resumes the newest verified
full-state checkpoint and W&B history; warmup and optimizer are not restarted.
Incomplete output directories are preserved and cause an error, never deleted.

Contracts reject changed corpus, group/episode selection, camera mapping,
normalization mode, action horizon or idle rule under the same run name.
Use a new `run_name` for such changes. Frozen per-launch YAMLs prevent later
edits from altering pending runs. The common memory guard applies; there is no
automatic retry with a changed batch, checkpointing setup, or training stage.
Yonsei dispatch automatically transfers missing pi05/tokenizer checkpoints and
the completed converted dataset. No job is submitted by a dry-run or check.
