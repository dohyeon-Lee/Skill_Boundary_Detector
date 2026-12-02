# DROID data preparation and skill training

This workflow converts **existing local raw DROID** episodes and registered
realworld LeRobot recordings to our LeRobot v3 training format. Realworld
sources also support authenticated HF download and Yonsei CPU conversion.
The public DROID success subset and our coffee/play recordings remain separate
named datasets. LIBERO, ABC and MimicGen data/configurations stay separate.

```text
droid/
└── configs/
    ├── global_config.yaml
    ├── src/global_config_loader.py
    ├── train_skills/
    │   ├── DP/             # dp_config.yaml, submit_train_dp.sh, src/train_dp.sbatch
    │   ├── build_data/     # SBD using the shared single-GPU episode workers
    │   ├── FSQ/            # training + eval/ (checkpoint/video/codebook HTML)
    │   └── src/            # DROID resolver, frozen-config submission, shared trainers
    ├── train_skillVLA/
    │   ├── build_data/     # FSQ encode + calibrated UV/EEF targets, no video re-encode
    │   └── PT/             # common YAML + VSA / Predictor / Terminator launchers
    └── generate_training_dataset/
        ├── download_dataset/
        │   ├── dataset_config.yaml
        │   ├── prepare_dataset.sh
        │   └── src/          # converter, geometry, existing-allocation launcher
        ├── filtering/       # separate converted coffee pause-filtered dataset, CPU only
        └── visualized_dataset/
            ├── visualized_dataset_config.yaml
            ├── visualize_training_dataset.sh
            └── src/visualize_training_dataset.py
```

Optional converted-coffee pause removal is documented in
[`configs/generate_training_dataset/filtering/README.md`](configs/generate_training_dataset/filtering/README.md).
It creates a separate dataset and compresses time; it does not change the
active training source or the existing training-start-only idle filter.

Converted RGB defaults to **320×180**, with Pillow BICUBIC resizing, matching
OpenPI's DROID conversion example. A 16:9 source fills this canvas; other aspect
ratios keep centred padding and matching camera intrinsics. The pi05 loader
then pads/resizes to **224×224** at model input. H.264 CRF18 is our storage
quality setting; pause filtering keeps the stored resolution and uses CRF18.
Raw recordings remain unchanged. Existing conversions require a separate
validated rebuild before replacing them; editing the YAML alone does not
rewrite a dataset.

## Realworld play recordings

`play_data` uses `dataset_realworld/play_data/success/lerobot` in the private
HF dataset repository `Dohyeon-Lee-02/SkillVLA`. It stores converted output in
`dataset_DROID/play_data`, preserving both exterior/wrist cameras, original
joint targets, measured EEF poses and camera calibration. Its source selection
keeps whole play trajectories without requiring task-success labels. Other
sources keep the success-only default.

Realworld recordings with absolute joint targets can also produce a separate
`<dataset>_delta_pose` DP view. `configs/src/franka_target_pose.py` uses nominal
Franka base-to-link8 FK on the **recorded target joints**, leaving the measured
EEF, gripper, original joint targets and source videos intact. No TCP offset
is fitted or assumed beyond link8. Every measured joint/EEF pair is checked
against the same FK; `fk_validation.json` and `fk_residuals.npz` record the
results. The consistency gate is 1 mm / 0.1 degree (not a physical robot
accuracy claim). A different coordinate convention fails conversion; sparse
source outliers produce a review-required view and block training. They are
never silently removed or replaced with FK-derived observations. These FK
targets describe the nominal pose at the commanded joint angles, not a
recorded Cartesian command or a guaranteed future achieved pose.

```bash
cd lerobot/skillVLA/droid/configs/generate_training_dataset/download_dataset
./prepare_dataset.sh --dataset play_data --download --dry-run
./prepare_dataset.sh --dataset play_data --download --yonsei --workers 8
```

The Yonsei command first downloads on the login host, then submits CPU conversion
and returns verified converted data to the lab server. It uses the same 320×180
BICUBIC/CRF18 storage settings above. `--dataset` does not change the global
training selection; to use the converted play recordings later, select
`droid_dataset.name: play_data` and `group: all` in `global_config.yaml`.

## DP → SBD → FSQ

The initial controller contract follows the **released pi05_droid**:

| Item | Initial value |
| --- | --- |
| Control frequency | 15Hz |
| Action | Recorded joint velocity 7 + absolute gripper position 1 (0=open, 1=closed) |
| Proprioception | Measured joint position 7 + measured gripper state 1 |
| Future VLA action chunk | 15 steps (1 second) |
| Future VLA open-loop execution / replanning | 8 steps (~0.53 seconds) |
| Our state-only SBD DP history | 30 observations (2 seconds), transformer |
| Our SBD DP future prediction | 18 actions (1.2 seconds), small diffusion U-Net |
| FSQ | 333, normalized controller-action sequence, reconstruction only |

The 30-step DP history and FSQ architecture are our defaults, not OpenPI
training recipe claims. The released `pi05_droid` config has horizon 15;
OpenPI's separate approximate full-DROID retraining example has horizon 16
and joint-position targets. We follow the released velocity-action interface.
References: [model config](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py),
[robot control example](https://github.com/Physical-Intelligence/openpi/blob/main/examples/droid/main.py),
[policy inputs](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/droid_policy.py).

Controller defaults and the eight `idle_filter` switches live in
`configs/global_config.yaml`. DP and FSQ choices live in their own YAMLs.
FSQ chunk length inherits global `vla_chunk_size` unless explicitly overridden.
FSQ's single `fsq_action_space` switch independently selects:

| Value | FSQ input / reconstruction |
| --- | --- |
| `joint_velocity` | Recorded joint commands 7 + absolute commanded gripper (8D) |
| `delta_pose_target` | Commanded EEF translation / SO(3) rotation increments 6 + absolute commanded gripper (7D) |
| `delta_pose_actual` | Recorded measured EEF translation / SO(3) rotation increments 6 + absolute commanded gripper (7D) |

The live YAML defaults to `delta_pose_actual`, FSQ333, with `idle_filter.FSQ`
remaining false. Old `delta_pose` configs/contracts still mean **target** pose,
with unchanged output names and conventions. Explicit target and actual modes
have distinct run names, statistics and resume contracts.
Changing it preserves the SBD boundary selection in `skillset_seg_name`:
there is no need to repeat the DP or segmentation build. All modes validate
alignment against the original skill actions and preserve the original files.
Target mode uses recorded Cartesian targets (XYZ + Euler converted to rotvec),
or nominal Franka FK of absolute joint targets when Cartesian commands are
absent. FK requires the measured-joint/EEF consistency gate before submission;
unreviewed inconsistent sources are rejected, never repaired or silently used.
An explicitly reviewed source may preserve all mismatches via `fsq_fk_review`
in a private frozen launch config. That review pins every source parquet SHA,
the source conversion identity, FK model and mismatch count, and is saved in
the training contract for evaluation/encoding. It is not a global bypass;
changed data or a broad frame-convention mismatch still fails preflight.
The first target is relative to the current measured pose, followed by
consecutive target increments in the base frame using SO(3) composition.
Actual mode reads `observation.states.ee_state` directly: first delta is zero,
then consecutive measured-pose increments, with no future shift or command
substitution. No extra smoothing or frame filtering is applied. Boundary
augmentation re-anchors either mode after moving a boundary. Gripper axis is
7 for velocity and 6 for pose; all three modes preserve the same absolute
commanded gripper, while state anchors retain measured gripper state.
Pose models and normalization statistics have separate output paths; switching
representation cannot resume the other representation's checkpoint. Existing
joint configs/checkpoints keep their original names. FSQ requires the SBD
completion marker before submission and uses the selected global dataset group
and its FSQ idle-filter flag for all three action representations. FSQ eval
and SkillVLA encoding resolve the saved representation from the training
contract; editing the live YAML cannot switch a saved model's motion source.
VLA PT launchers inherit `vla_chunk_size` and `vla_replan_steps` directly.
Real-robot deployment and DROID VLA FT/evaluation are separate follow-up work.

## FSQ → SkillVLA data → PT

Select one saved FSQ in
`configs/train_skillVLA/build_data/train_skillVLA_config.yaml`. The current
selection is the pose-space 3332 epoch2000 model; the builder verifies its
immutable FSQ training contract, source dataset/group and completed SBD
manifest before submission. FSQ representation does not change the VLA's
joint-velocity8 action or joint-position8 proprio interface.

```bash
cd lerobot/skillVLA/droid/configs/train_skillVLA/build_data
./submit_build_all.sh --dry-run
./submit_build_all.sh --74999

# Put the verified build's reported folder name into PT/stage1_common_config.yaml.
cd ../PT/VSA
./submit_train.sh --dry-run
./submit_train.sh --74999
# PT/Predictor uses the same submit_train.sh interface; VSA predicts termination internally.
```

Each build publishes one `dataset_DROID/skillvla/<training_dataset>/<run>/`
folder containing `skill_latents.npz`, `FSQ.pt`, `skill_initial_state.npz`,
`skill_focus_uv.npz`, portable `nonidle_frames.npz`, the annotated `skillvla/`
view and `build_verified.json`. It retains complete episode/frame IDs, marks
unselected/skill-less episodes as excluded, and fits action/state statistics
on selected training episodes. Data and completion contracts prevent mixing
another FSQ or group into an existing output. Resume reuses the encoded tokens.

Both exterior views and wrist source videos/calibration remain available.
Training reads exterior_1 + wrist without re-encoding. New SkillVLA builds use
the verified collection offset `[0, 0, 0.150]` metres in the EEF-local frame for
current/end XYZ and rotation-vector pose6. Outputs default to `_tcp150`, keeping
old flange-target builds intact. The default fullskill target
is TCP pose6 + gripper state1, following the latest LIBERO
non-replacement approach. DROID records one gripper state, so this target is
7D; LIBERO's pose6 + two finger states is 8D. Gripper action remains the eighth controller
dimension and stays absolute [0,1]. In
`configs/train_skillVLA/PT/VSA/vsa_train_config.yaml`, choose one:

```yaml
bspline:
  tokens: 30
  weight: 1.0
  trajectory: eef_pose  # eef_pose | eef_pose_gripper_action | joint_proprio
```

`eef_pose` keeps measured EEF pose6 and linearly resamples the measured gripper
state from `observation.state[7]`. It never substitutes the gripper action.
`joint_proprio` resamples measured joint angles7 + gripper state1
over the complete selected skill into 30 spline samples. Joint axes use cubic
interpolation; only gripper state (axis7) uses linear interpolation. The
`eef_pose_gripper_action` option uses cubic pose6 and holds the gripper command until its next source
frame. These targets are whole-skill trajectories, not past observation windows
or spline control coefficients. All choices use the same existing build and
FSQ codes; each has a distinct training output name and saved normalization.
New spatial/UV supervision uses the same TCP pose6. Joint proprio is never used
as XYZ. With `vlm_termination.start_proprio: true`, both the current and previous
skill termination conditions read measured joint7 + gripper state at their own
causal, jittered start. That private Term input stays 8D for either spline
choice, is normalized with joint-state statistics, and is detached from the VSA
trunk. Empty/missing trajectory settings preserve historical checkpoint behavior.

UV uses resized/letterboxed camera intrinsics and per-episode exterior
calibration without mirroring DROID images. Both UV and patch targets include
the actual 224-square input letterbox. Wrist labels use the observation-frame
recorded camera-to-base matrix and current TCP; LIBERO camera constants are not
used by new builds. Built copies retain the source flange pose separately as
`source.observation.states.ee_state`; source datasets, controller actions and
joint proprio are unchanged. TCP pose statistics and ISS windows are recomputed.

Download/conversion stores poses and calibrated cameras (including the conversion
resize transform), **not skill-end UV**. SkillVLA build computes those UV values
after skill boundaries are known. Thus this target correction needs a SkillVLA
rebuild, without downloading or converting the raw recordings again.

Ordinary pi05 PT/FT (without SkillVLA or FSQ labels) is available in
[`configs/train_pi05`](configs/train_pi05/README.md), with `pi05_droid` warm-start,
global dataset/group selection and `--yonsei` submission.

PT initializes VSA VLM (SigLIP + Gemma) and Action Expert from the
[official LeRobot pi05_droid conversion](https://huggingface.co/lerobot/pi05_droid),
stored at `models/pi05_droid`; download provenance pins revision
`72824c0a93f00ce5bb8bedb7feb58953ba1da364` and verifies the published weight SHA256.
This VSA has no separate DINO encoder. Predictor uses the same pretrained VLM;
the standalone Term1 uses its registered DINO-S architecture.

The initial VSA matches the LIBERO 9+9 noproprio detached-termination model:
expert is trainable, fullskill uses the gripper action, oversampling is off,
and all gradient checkpointing flags are false. Common scalar-metric batching
and cached gradient-clipping groups apply through the shared trainer. Prefetch4,
pinned memory and persistent data workers avoid repeated worker startup.
DROID staging materializes the converted video links on node-local storage;
when that storage lacks room, training reads the verified shared dataset instead.
The global `PT_VSA/PT_PRED/PT_TERM` idle switches filter training starts only;
saved trajectories, action chunks and FSQ/SBD boundaries stay intact. Checkpoint
resume restores optimizer/scheduler/RNG through the standard shared launcher.

DP demonstration-boundary evaluation is available in
[`configs/train_skills/DP/eval`](configs/train_skills/DP/eval/README.md).
It uses the shared LIBERO SBD workflow with power2, covariance-gated cosine,
GMM5, SG7/4 and replan8, plus DROID's 8D joint-velocity/gripper contract.
NMS is 23 frames, rounding chunk15 × 1.5 upward.
It supports existing-allocation submission, episode workers, resumed caches,
one global threshold and video/skill-bar/curve HTML reports.

```bash
cd lerobot/skillVLA/droid/configs/train_skills/DP
./submit_train_dp.sh --dry-run
./submit_train_dp.sh --75000       # explicit existing allocation, or omit for server-default submission
./submit_train_dp.sh --yonsei-plan # inspect remote inputs/resources; no SSH or submission
./submit_train_dp.sh --yonsei      # stage inputs and submit on Yonsei

cd ../build_data
./submit_build_data.sh --dry-run
./submit_build_data.sh --75000

cd ../FSQ
./submit_train_fsq.sh --dry-run
./submit_train_fsq.sh --75000
```

Dry runs only print plans, including missing prerequisites; they never submit
jobs or create a training view. Actual submission fails before GPU scheduling
if conversion/skillset prerequisites are missing. Nothing chains automatically.
DROID DP's `--yonsei` sends the completed converted corpus under `dataset_DROID`
when it is absent remotely. It does not copy the external `yeonsumia` raw or
calibration roots. The action-specific training view is constructed on Yonsei.
Dataset groups select training episodes after transfer; they do not trim the
transferred corpus. Existing remote inputs are reused by the shared dispatcher.
Training uses shared server profiles, srun/tmux or the explicit existing job,
normal Slurm Desk records and the server's memory guard. Each submission freezes
the component YAML, global switches and server profiles. DP resumes its own
`checkpoints/last` model/optimizer/scheduler/RNG, and FSQ resumes its latest
periodic checkpoint with the shared trainer's resume semantics. Changed
data/model/filter contracts cannot silently reuse the same run.

DROID state-only DP caches its numeric state/action windows in CPU RAM and
keeps spawned DataLoader workers alive across dataset passes. The cache leaves
sample values, episode selection and padding unchanged; it never loads camera
frames. These runtime settings also apply when resuming an older checkpoint,
without replacing its optimizer, scheduler, RNG state or W&B run. Worker reuse
does not promise the same later random-number consumption as recreating workers.

DP creates `dataset_DROID/droid_success_5k_joint_velocity` from the completed
conversion on its worker. Only numeric parquet action/state columns and their
statistics are rewritten to 8D; videos are referenced, not re-encoded. All
three cameras, measured EEF XYZ/pose, source action fields and calibration stay
available. The source conversion remains untouched. Missing completion markers
or a changed frame rate fail rather than reading an in-progress conversion or
silently resampling it. This view is also the input to SBD and FSQ.

DP alone can select `dp_action_space` in `configs/train_skills/DP/dp_config.yaml`:

| Value | DP action | DP proprioception |
| --- | --- | --- |
| `joint_velocity` (default) | Recorded joint velocity 7 + absolute gripper (8D) | Measured joint positions 7 + gripper (8D) |
| `delta_pose` | EEF translation delta 3 + rotation delta 3 + absolute gripper (7D) | Measured EEF XYZ + rotation vector + gripper (7D) |

The velocity option uses recorded velocity commands, not joint-position
differences. New velocity-run names use the requested `delta_joint` label
(for example `droid_success_5k_delta_joint_future_only_obs30_future18_...`),
while their stored training view remains named `joint_velocity`. Old frozen
requests without `dp_action_space` retain their original run name for resume.
EEF deltas use the recorded Cartesian position targets: the first
target is relative to the current measured EEF pose, and subsequent targets
are relative to the preceding target. Translation is in the robot base frame;
rotation is the SO(3) rotation vector of `R_target * inverse(R_previous)`, not
Euler-angle subtraction. Gripper values remain absolute (0 open, 1 closed).

`delta_pose` automatically creates a separate `droid_success_5k_delta_pose`
view and run name. This view retains absolute XYZ/rotvec targets for runtime
conversion; selected-corpus, horizon-specific delta-action statistics are
stored alongside the run contract. It reuses the original videos. Existing
joint-velocity checkpoints and the global FSQ/VLA action convention stay
unchanged. Switching representation starts a separate DP run; it cannot resume
an incompatible checkpoint. To analyze that DP later, explicitly select its
EEF view and corresponding checkpoint in the SBD configuration.

Outputs default to `outputs_DROID/DP/<run>` and `outputs_DROID/FSQ/<run>`.
FSQ checkpoint evaluation is implemented in
[`configs/train_skills/FSQ/eval`](configs/train_skills/FSQ/eval/README.md).
Its compact YAML selects runs/epochs, gallery tasks and camera. Joint-velocity
and delta-pose checkpoints share the launcher and preserve their own training
contracts; quantizer levels are read automatically. GPU encoding and the shared
interactive codebook/skill-video report run in one selected allocation, with
resume support and results directly under that `eval/outputs` folder.
SBD uses `dataset_DROID/FSQ_dataset/<dataset>/FSQ_inputs/<seg>/skillset`.
`build_data_config.yaml` exposes the DP checkpoint, boundary controls and
worker/CPU budget. The current Joint recipe uses power1/SG13-order10,
replan8/NMS23/min-skill10, with both initial and terminal masks off.
Fixed Gaussian probe, PCA, GMM and storage settings use internal defaults in
`configs/src/build_data_defaults.py` and the shared Gaussian resolver.
Data and group follow the global dataset selection; threshold calibration
uses that whole group. Output names follow the resolved boundary controls
automatically. Older detailed snapshots and explicit output suffixes retain
their existing names and settings. Action mode is `dataset`, never
delta-joint; gripper snapping uses [0,1] with threshold 0.5. If selecting another DP
experiment or changing its horizon, update `dp_run_name` in build_data and
the corresponding `skillset_seg_name` in FSQ as with the other environments.

## Training-only idle filtering

`idle_filter` has only eight user switches: DP/FSQ default **false**, and
PT_VSA/PT_PRED/PT_TERM/FT_VSA/FT_PRED/FT_TERM default **true**.
The eight stages are independent. Missing switches in an old frozen config are
off. Non-booleans or misspelled stage names fail rather than silently enabling
or disabling a filter. A module YAML cannot override these global switches.

The common CPU implementation follows OpenPI's velocity-command *difference*
test: all seven differences <1e-3, runs >=7 removed from allowed starts,
remaining ranges >=16, trimming their last 10 starts. It does not test zero
speed and does not protect gripper-only motion automatically.
[Official rule](https://github.com/Physical-Intelligence/openpi/blob/main/examples/droid/compute_droid_nonidle_ranges.py).

DP filters only DataLoader start indices after episode-tail selection. Action
chunks/history still read the original converted timeline. FSQ opt-in selects
training **skill occurrences** with eligible starts; it never truncates their
trajectories, removes them from validation, or modifies the source skillset
used by subsequent full-data encoding. Both opt-ins append `_idle` to the
training output name. With false, their original sampling path is unchanged.
SBD segmentation and encoding never apply a training filter, even when the
training switches are true.

Raw commands are read per original episode, and masks are mapped through
`source.frame_index`, so removing inactive collection frames during conversion
does not alter the official range calculation. Exact filtering needs the
original H5 commands to remain accessible. TERM frame filtering requires
explicit boundary/positive protection, including tagged final-frame positives;
the common adapter protects start/end neighbours and configured post-end
supervision. Full skill targets, reference observations and labels stay intact.
PT/FT stage APIs are ready, but their DROID launchers still need to be built;
grouped/jittered observation sampling must filter the final observation choices,
and unsupported grouped paths explicitly fail rather than pretend to filter.

## Dataset families and episode groups

Select the dataset and its episode group in `configs/global_config.yaml`:

```yaml
droid_dataset:
  name: success_5k
  group: without_deformable  # all to keep the complete selected dataset
```

The same block's `sources` lists each family's **raw_root**, **calibration_root**, optional
**annotations_path**, **converted_dataset** folder and **training_dataset** folder.
Conversion, the gallery, DP, SBD builds/eval and FSQ inherit this family. Add a
new entry with different output folder names after obtaining another raw dataset,
then change `name`. Source paths may be under your own `dataset_DROID` or another
accessible directory; they are not tied to the current data owner's directory.
A raw root must have the supported DROID download
manifest/trajectory/camera structure; arbitrary RLDS folders are not inputs.
Explicit paths in a local YAML or an old resolved snapshot still take priority.
Checkpoint steps and model/horizon choices remain explicit in their stage YAMLs;
dataset placeholders in DP references follow the selected family.

The shipped default remains `group: all`. The
`without_deformable` manifest is an allowlist of **55,865 original episode UUIDs**
from the public 75,144-episode language annotation file. It excludes any episode
whose three descriptions mention fabric/clothing, paper/cardboard/foil,
bags/pouches, cords/cables/elastics, sponge/plush/foam and the related broad terms
recorded in the manifest. Episodes without a matching annotated UUID are excluded.
This is language screening, not visually verified rigid-object ground truth.
Of the current 4,760 converted episodes, **3,116** match this group.

The built-in UUID manifest chooses the list; its internal SHA256 verifies its
unchanged content. These implementation details are not user settings in the
global YAML. Only `name` and `group` normally need editing. For a different annotation release
or exclusion rule, create a new versioned manifest and update its internal SHA;
do not silently replace a running job's list. Selected UUIDs are mapped to each
dataset's numeric IDs without renumbering or shortening trajectories. New data
can therefore reuse the group when its UUIDs occur in the screened release;
otherwise extend/rebuild the screen before treating unknown episodes as eligible.

Conversion preserves the selected family's full trajectories/cameras. The
episode group is a **read-time corpus selection** for learning and subsequent
builds, independent of `idle_filter` (which only filters training starts).
DP receives the selected episode IDs. FSQ removes excluded episodes before
train/validation splitting. SBD worker shards partition only selected episodes;
all workers share PCA fitted on the full group and one global threshold after
all selected curves finish. Evaluation also limits PCA to the selected group.
No original data or existing skillset is deleted or rewritten.

Group outputs carry `_without_deformable`; selected DP references and FSQ's
skillset references follow that naming. Manually specifying another checkpoint
still explicitly overrides the reference. A private copy of the UUID manifest
is bundled into each selected job snapshot. Resume contracts reject changed
selection. Old snapshots without the selector retain their all-episode behavior.

Shared VSA/Predictor/Terminator **PT/FT config resolvers** also use this episode
selection API and separate their output names. The DROID-specific VLA dataset
builders/model contracts/launchers are still a separate implementation step;
this selection support alone does not make those robot workflows runnable.

## Run locally on CPU

From `configs/generate_training_dataset/download_dataset`:

```bash
./prepare_dataset.sh --dry-run             # inspect selection and calibration
./prepare_dataset.sh                       # convert/resume this exact request
./prepare_dataset.sh --verify              # verify a completed dataset, decode every video
./prepare_dataset.sh --config /path/to/dataset_config.yaml
./prepare_dataset.sh --workers 8           # local CPU worker override
```

To use CPUs inside an **existing RUNNING managed Slurm GPU allocation**:

```bash
./prepare_dataset.sh --75000 --16
./prepare_dataset.sh --75000 --32
./prepare_dataset.sh --75000 --64          # only if allocation 75000 has >=64 CPUs
./prepare_dataset.sh --75000 --16 --dry-run
# Equivalent explicit options:
./prepare_dataset.sh --job-id 75000 --workers 16
```

The first numeric option selects the existing job; the second overrides YAML
episode workers. Without a worker override, the YAML value is used. CPU budget
is `workers * encoder_threads` and may not exceed the selected allocation's
CPU count. All allocated CPUs may be selected; no hidden reserve is imposed for
other training. Those trainers can temporarily slow down while sharing CPUs.

This uses the shared original-allocation worker, **not** a new GPU allocation,
additional Slurm step, or compute-node SSH. The owner, RUNNING state and
allocation identity are checked. Missing/expired allocations fail rather than
falling back to local execution or requesting another GPU. Only the conversion
child hides CUDA and restricts its CPU affinity; peers are not reconfigured.
Conversion settings are frozen per launch. Logs and the frozen config are
printed under `.cache/droid_conversions/<id>/`; the normal shared Slurm status
records track the process. A dry run performs local allocation/selection checks
and **does not enqueue a conversion**.

Set `raw_root`, `calibration_root` and optionally `annotations_path` in the YAML.
`raw_root` must contain the existing `download_manifest.jsonl`, metadata JSONs,
`trajectory.h5` and three single-view left-stereo MP4s per episode. This adapter
does not read RLDS shards. Calibration requires `intrinsics.json` and, by
default, `cam2base_extrinsic_superset.json`.

`max_episodes` applies after selection and calibration filtering; `episode_ids`
can restrict conversion to original DROID UUIDs. `missing_calibration: skip`
records exclusions in `conversion_manifest.json`; `error` stops instead.
Missing/truncated source files are errors, not calibration exclusions.
Official language annotations are optional: otherwise the raw `current_task`
text is retained, which can be generic. Alternative annotations and their
source are preserved per episode.

The destination defaults to `dataset_DROID/droid_success_5k`. Work is resumable
by episode, with a lock and completion markers under the destination. The raw
source is never locked or modified. Changed selection, action conventions or
calibration require a new `output_name`; changing CPU worker count does not.
Completed caches with damaged files cause an error rather than deletion.

## Personal realworld coffee data from HF

The registered `coffee_making` source is
`Dohyeon-Lee-02/SkillVLA:dataset_realworld/coffee_making/success/lerobot`.
It contains 25 successful episodes / 20,030 frames at 15 Hz, with one external
camera and one wrist camera. It is independent of the raw public DROID source.

From `configs/generate_training_dataset/download_dataset`:

```bash
./prepare_dataset.sh --dataset coffee_making --download --dry-run
./prepare_dataset.sh --dataset coffee_making --download
# Optional existing allocation / 16 CPU episode workers:
./prepare_dataset.sh --JOB_ID --16 --dataset coffee_making --download
```

These commands select coffee only for that launch; the active global
`success_5k/without_deformable` selection stays unchanged. Existing HF login is
used over direct HTTPS, avoiding inherited localhost proxies. The download is
pinned to one repository commit, checks all original files against HF checksums,
and resumes partial files. Raw data is stored at the same relative path as HF;
the conversion defaults to `dataset_DROID/coffee_making`. No new GPU is requested.
Insufficient storage stops the download without automatic resubmission.

To run the selected coffee source on Yonsei instead:

```bash
./prepare_dataset.sh --download --yonsei-plan            # no SSH or submission
./prepare_dataset.sh --download --yonsei-check           # read-only SSH preflight
./prepare_dataset.sh --download --yonsei                 # YAML worker count
./prepare_dataset.sh --download --yonsei --workers 16    # override CPU workers
```

The shared remote launcher freezes current code and the resolved source/action
settings; a Git commit/push/pull is not required. It uploads no local raw,
partial, or converted dataset. Yonsei downloads HF directly using **Yonsei's own
HF login** on the login host, without a Slurm job. Only after all source files
pass size/checksum verification does conversion request one CPU-only `sbatch`
job using `cpu_partition`,
`cpu_qos` and `cpu_account` from `servers/yonsei.yaml`, with
`workers * encoder_threads` CPUs, at least 16 GiB RAM (2 GiB per worker), and an
8-hour limit. No GPU is requested. Lab `--JOB_ID` selectors are rejected for
remote preparation; use `--workers N` to choose parallelism.
Download failures (including ENOSPC) never submit a conversion job. Successful
files and partial downloads are retained for a later invocation to resume.

Original HF downloads and completed conversions persist in the main Yonsei
workspace, outside per-launch code snapshots. Locks and completed-episode caches
protect against duplicate writes and allow a later invocation to resume.
This command does not cancel or restart an existing lab conversion.

The Yonsei monitor waits for the actual CPU job to succeed, then automatically
collects the complete **converted** dataset (`data`, videos, camera/EEF metadata,
statistics and completion manifest) back to the lab. Raw HF files remain on
Yonsei. Collection is resumable and first verifies rsync checksums, then decodes
and validates the converted episodes before atomically publishing the folder.
The usual destination is `dataset_DROID/coffee_making`; existing local data is
preserved and a colliding result receives a unique `_yonsei` name. Paths stored
as provenance are retained unchanged. Collection continues after terminal/UI
closure; launch/job/collection state is under `.cache/yonsei_launches/<id>/`.
Failed jobs never trigger result publication or automatic job resubmission.

The confirmed original `action` is **seven absolute joint-position targets +
absolute gripper**, not a recorded velocity command. In `dataset_config.yaml`,
`realworld_action_mode` selects:

| Value | Converted primary action |
| --- | --- |
| `joint_velocity` (default for this source) | `(target joints - same-frame measured joints) / 0.2` + original gripper |
| `joint_position` | Original joint-position targets + original gripper |

The velocity option reproduces the official DROID
[`joint_delta_to_velocity`](https://github.com/droid-dataset/droid/blob/main/droid/robot_ik/robot_ik_solver.py)
conversion. This is a **normalized controller command, not rad/s**. It does not
differentiate consecutive targets, replace commands with measured velocities,
or clip values. Deployment must use the corresponding DROID position-increment
controller and the same observation/action timing. The derived command's
formula and origin are recorded in metadata; it is not labelled as a recorded
command. Changing the action convention requires a new `output_name` after a
conversion has already been created.

Both modes preserve `source.action.recorded`, original 24D state, seven joint
targets, measured joint velocities, EEF XYZ/Euler/rotation-vector poses, language,
and all numeric source fields. Camera intrinsics, dynamic camera-to-base
extrinsics, wrist camera-to-EEF transforms and timestamps are retained.
Video uses the same letterbox geometry as public DROID, with adjusted intrinsics;
the missing second external camera is never synthesized. Episode/frame mappings
to the packed source videos are kept. Calibration timestamps are recorded ROS
timestamps, not a claim of hardware synchronization. No frames are removed by
the training-only idle filter.

## Actions and measured poses

`action_mode` controls only the primary `action` and `observation.state`.
The six raw action fields listed below are also saved, independently of that choice.

| `action_mode` | Primary action | Primary observation state |
| --- | --- | --- |
| `cartesian_velocity` (default) | Recorded normalized EEF velocity 6 + gripper position | Measured EEF XYZ/rotation vector 6 + gripper position |
| `cartesian_position` | Absolute EEF XYZ/rotation vector 6 + gripper position | Measured EEF XYZ/rotation vector 6 + gripper position |
| `joint_velocity` | Recorded joint velocity 7 + gripper position | Joint positions 7 + gripper position |
| `joint_position` | Joint position targets 7 + gripper position | Joint positions 7 + gripper position |

The DROID gripper command is **absolute: 0=open, 1=closed**, not MimicGen's
signed gripper command. Recorded velocity actions are preserved numerically;
they are not relabelled as metres/radians per second or converted to OSC deltas.

Every frame additionally contains:

- `observation.states.ee_state`: **measured** XYZ in robot-base metres + rotation vector in radians.
- `observation.states.ee_state_euler`: measured original XYZ + Euler `xyz` radians.
- `observation.states.joint_state`: seven measured joint positions.
- `observation.states.gripper_state`: measured gripper position.
- `source.action.cartesian_velocity`, `source.action.cartesian_position`,
  `source.action.joint_velocity`, `source.action.joint_position`,
  `source.action.gripper_position`, `source.action.gripper_velocity`:
  original numeric commands, including original Euler pose commands.
- `source.frame_index`, `source.control_timestamp_ms`, `source.skip_action`,
  `source.movement_enabled`: mapping back to the original control stream.

Thus EEF positions needed for later UV projection are retained even when the
primary action is joint based. No artificial two-finger state is synthesized.

The official OpenPI `pi05_droid` robot interface uses **joint velocity 7 +
gripper position 1**, with joint-position/gripper state. Choose
`action_mode: joint_velocity` for that data convention. This converter is not a
DROID deployment adapter: checkpoint-specific image naming, normalization,
padding and robot execution still need to match that checkpoint.

## Cameras, time alignment and UV projection

`exterior_1` and `exterior_2` are two external cameras, **not necessarily top
views**. `wrist` is mounted on the gripper. This workflow uses one RGB image
from the left sensor of each stereo camera, matching the downloaded MP4s:

| Raw camera | Training image feature |
| --- | --- |
| `exterior_1` | `observation.images.image` |
| `wrist` | `observation.images.wrist_image` |
| `exterior_2` | `observation.images.image2` |

Images are RGB. The default `image_transform: letterbox` preserves aspect ratio
and adds centred black padding, without cropping or flipping. For example,
1280x720 becomes 256x144 with 56 black rows above and below. Original and output
intrinsics and the pixel transform (including padding offsets) are retained.
The same resize geometry drives both RGB encoding and camera calibration.
Legacy `stretch` is available explicitly; old frozen configs that omitted the
key retain their old stretch convention and cannot be mixed into a letterbox
conversion. The selected transform is fingerprinted and recorded per episode.
This calibration source packs
`cameraMatrix` as **[fx, cx, fy, cy]**. Nonzero distortion and mismatched
calibration/video resolution are rejected; this converter does not silently
undistort or split already single-view videos.

Per-episode calibration lives in:

```text
meta/droid/episodes/000000.json  # original UUID, metadata, language, serials, GT/Pred quality provenance
meta/droid/episodes/000000.npz   # synchronized camera geometry and timestamps
```

NPZ keys for each camera are `{camera}.intrinsics`, `.intrinsics_original`,
`.pixel_transform`, `.camera_to_base`, `.recorded_pose_xyz_euler` and available
raw camera timestamps. `source_frame_index` matches the parquet exactly.
`camera_to_base` is an `(N,4,4)` transform, including the moving wrist camera.
The wrist's recorded pose is already in the robot base frame and must **not**
be multiplied by the EEF pose again. External cameras use calibrated GT/Pred
poses by default, while original recorded poses remain available.

For EEF projection use measured `ee_state[:3]` in the robot base frame:
`p_camera = inverse(camera_to_base) @ [XYZ,1]`, then project with the resized
intrinsics. `src/camera_geometry.py` provides this operation and returns depth
as well as UV. Points behind the camera or outside the image are not clamped.
This converted-source point is the flange/link8 origin. To project the gripper
TCP, first rotate/add the local TCP offset with its pose, as the SkillVLA build
does; conversion itself does not generate skill-end UV or add that offset.
Calibration presence/projection mathematics do not establish visual alignment;
the manifest explicitly keeps `image_projection_alignment_verified: false`.

DROID control runs at **15 Hz**, while these raw MP4 headers can say 60 fps.
Conversion maps raw video frame *i* to control step *i*, then encodes selected
frames at 15 fps. The default removes paused/skipped steps across all
modalities together. Dense output timestamps are `frame_index / 15`; original
timestamps are retained to identify removed intervals. By default a single
missing final video frame drops the corresponding final control sample; larger
gaps or different camera lengths fail. Each episode records these counts.

## Inspect converted data

From `configs/generate_training_dataset/visualized_dataset`:

```bash
./visualize_training_dataset.sh --dry-run
./visualize_training_dataset.sh --list-tasks
./visualize_training_dataset.sh
```

The gallery reuses the existing LIBERO visualizer with DROID-local settings and
outputs. This stage implements dataset conversion and inspection only; DROID
FSQ/DP/SkillVLA training, robot control and a UV-overlay viewer are not provided
by this folder yet.

Reference conventions:
[DROID platform](https://droid-dataset.github.io/),
[DROID transforms](https://github.com/droid-dataset/droid/blob/main/droid/misc/transformations.py),
[OpenPI DROID conversion](https://github.com/Physical-Intelligence/openpi/blob/main/examples/droid/convert_droid_data_to_lerobot.py).
