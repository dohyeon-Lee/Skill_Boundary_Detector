# DROID FSQ evaluation

`eval_config.yaml` is the only public evaluation YAML. `models` names runs under
`outputs_DROID/FSQ`; `checkpoint` accepts `last`, one epoch, or a list of epochs.
Joint-velocity, target EEF delta-pose and measured EEF delta-pose FSQ, including 333 and 3332 codebooks, use
the same launcher. Training contracts and checkpoints determine dimensions,
normalization, source dataset, skill boundaries and quantizer levels. Editing
the current FSQ training YAML never changes a saved model's evaluation.

```bash
cd lerobot/skillVLA/droid/configs/train_skills/FSQ/eval
./submit_eval.sh --dry-run          # read-only prerequisite/plan check
./submit_eval.sh --74999            # selected existing allocation + memory guard
./submit_eval.sh                    # server-profile scheduler
./submit_eval.sh --yonsei-plan      # preview portable dependencies
./submit_eval.sh --yonsei           # standard Yonsei launcher
```

Use `--local` only inside an allocation (or a private YAML with `device: cpu`
for a small CPU check). Submission pins `last` to numeric epochs in an immutable
snapshot; queued workers do not switch to a checkpoint saved later.

The global dataset and group apply. Evaluation uses the intersection with the
model's saved training episode selection and never renumbers episodes or
applies training-only idle filtering. All selected source skills are encoded
for full-corpus code usage; `task_ids`, `max_tasks` and `episodes_per_task` limit
the video gallery. `episodes_per_task` is an upper bound: rare tasks with fewer
demos use every available selected episode rather than being excluded.
`max_tasks: 0` includes all eligible tasks. Explicit task IDs must have at least
one selected skill episode. All compared models must select identical episodes.
Camera aliases are `exterior_1`,
`wrist` and `exterior_2`; they map to the three preserved converted streams.

One GPU job sequentially encodes the requested models in batches, optionally
performs the shared deterministic boundary-jitter sweep, then creates the same
interactive codebook, skill-position filters, start/end images and looping skill
video gallery as the other environments. It uses recorded DROID videos; no
simulator, policy rollout or video re-encoding is involved. EEF targets are read
with the training adapter, including first-state anchoring, SO(3) increments and
absolute commanded gripper. The saved `fsq_action_space` distinguishes
`delta_pose_target` and `delta_pose_actual`; legacy `delta_pose` means target.
Actual mode starts with zero EEF delta and then measured-pose differences.
Training datasets/checkpoints are never modified.

Results stay under `eval/outputs/<output_name>/`:

The completed Play-data 333 comparison has these analysis entry points (all
three action spaces, the same 42 episodes / 2,039 skills):

- 2000 epochs: `outputs/play_data_noops_fsq333_3spaces_epoch2000_all42ep/analysis/index.html`
- 1000 epochs: `outputs/play_data_noops_fsq333_3spaces_epoch2000_all42ep/additional_epochs/epoch1000/analysis/index.html`
- 500 epochs: `outputs/play_data_noops_fsq333_3spaces_epoch2000_all42ep/additional_epochs/epoch0500/analysis/index.html`

Each analysis page includes links to all three epochs. The additional epochs
reuse the same original video streams without re-encoding.

The whole-population 3D FSQ view plots every bounded coordinate immediately
before rounding, using the fixed quantizer range (no PCA or point subsampling).
For 333, code centers are -1/0/1 and rounding boundaries are -0.5/+0.5;
the continuous range is [-1,1]. Rotating, orthogonal views and code highlighting
preserve all points. Center/threshold overlays and distance-based percentages
distinguish concentration near rounding boundaries from saturation at the range
ends. Higher-dimensional quantizers expose three-axis projection selectors.

```text
<run>/checkpoints/epochNNNN/
  artifacts/skill_latents.npz
  artifacts/skill_boundary_jitter_sweep.npz   # optional
  evaluation_contract.json
  metrics/manifest.json
  summary.json
  evaluation_complete.json
  images/  videos/  index.html
<run>/index.html                            # checkpoint comparison
compare/index.html                          # model comparison
analysis/index.html                         # sortable usage / cohesion / code profiles
analysis/report.json                        # numeric metrics and method
analysis/summary.csv                        # one row per model/checkpoint
analysis/code_profiles.csv                  # one row per code, including unused codes
analysis/analysis_complete.json
```

The visual analysis report is generated automatically for one or multiple models, with
no extra YAML switches. The comparison page links to it. It measures used and
entropy-effective codes, top-five concentration, each FSQ axis's occupancy,
and motion cohesion using the **same measured EEF** path/speed features for all
models. Ten nearest skills from different episodes are compared, with a
chance-agreement correction so a collapsed codebook does not win merely by
assigning everything to one code. Up to 4,000 deterministic query skills are
used; all source skills are eligible references. Shared paths balance XYZ and
SO(3) rotation and omit gripper, duration, images and learned latents. These are
source-corpus motion diagnostics, not downstream success or held-out accuracy.
If ordered skill/source populations differ, the report marks that comparison
as unmatched. No smoothing or filtering is applied to training/evaluation data;
only the diagnostic velocity descriptor uses two-frame Gaussian smoothing.

Each code's table includes frequency, episode coverage, median duration,
measured EEF path length/rotation, average net XYZ displacement, commanded
gripper value, within-code path scatter and up to nine centroid-distance-stratified video
links ranked by centroid distance (episodes may repeat). These describe motion, not inferred task names;
numeric code IDs are local to each model. Boundary-jitter retention is shown
when an existing sweep is available and can itself be inflated by code collapse.
The default view uses Korean model cards, usage/cohesion bar charts, axis
occupancy strips and a clickable code heatmap. Selecting a code shows measured
XYZ path plots (XZ, XY and an interactive 3D view shown together), quantitative motion profiles and up to nine representative
videos. Their metadata/first frames warm only when the representative section
approaches the viewport; clicking any player starts or pauses the whole set.
Initial playback waits until all available first frames are ready; each clip
loops within its own skill interval. Re-selecting the active code preserves
loaded players, and changing codes releases them. Exact tables/methods are folded below the visual
overview; the JSON/CSV exports remain available.
The three path views share a physical axis range and trace colours. Drag or use
arrow keys to rotate the 3D view; wheel/+/- zoom, and reset restores the default
view. All plots are inline SVG; no external plotting library or network is needed.

For fast video seeking use a byte-range-capable HTTP server, rather than a
plain `python -m http.server` or an HTML preview that downloads whole MP4s:

```bash
python src/serve_report.py --directory outputs/<output_name> --port 8777
```

Forward node100 port 8777 through VSCode and open
`http://127.0.0.1:8777/analysis/index.html`. The server binds to loopback and
serves only this report root. MP4 seeks return HTTP 206 byte ranges; originals
are neither re-encoded nor copied. The shared video gallery defers off-screen
MP4 loads until visible; explicit **Play all** still starts every selected clip
and can require substantial bandwidth/decoder resources for large codes.

Existing completed evaluations can receive this report without GPU encoding or
video rendering. Pass their **resolved evaluation plan JSON**, preserving the
saved checkpoint/dataset/output selection:

```bash
python src/comparison_metrics.py --plan /absolute/path/to/resolved_eval.json
```

Video assets use hard links to the converted MP4s on the same filesystem, or
byte-for-byte copies across filesystems; no frames are re-encoded. This also
keeps collected Yonsei reports playable after transfer. `resume: true` reuses sealed encodings,
sweeps and rendered frames. Changed checkpoint content, source provenance,
episode/group selection or camera refuses the old output instead of mixing it.
Missing/incomplete source skillsets or checkpoints fail before submitting a job.
No evaluation is submitted just by editing the YAML.

The motion analysis selects disjoint sets of up to three centroid-near, three
median-distance, and three farthest clips per code in the standardized measured
EEF translation/rotation space. Distance order takes priority over episode
diversity. Distance percentiles rank all members of the code; clip selection is
limited to the sealed gallery. Small codes show fewer clips without duplication.
The three sets appear as separate rows and share group playback and plot colours.

Each selected code now has two panels: shared measured EEF path distance and
model-local continuous FSQ distance. The latter uses the bounded coordinates
immediately before rounding (all axes, no population whitening); its reference
is the mean of those coordinates among skills assigned to that discrete code.
Both panels plot the actual EEF trajectories of their independently selected
clips. A separate latent scatter plot highlights the selected clips and centroid.
`artifacts/continuous_latents.npz` stores both raw encoder outputs and bounded
pre-round coordinates, with checkpoint/clean-encoding SHA provenance in its JSON
sidecar. Existing codes are reproduced exactly before this cache is accepted.
Old reports can backfill these coordinates on CPU without changing sealed
encodings, checkpoints, datasets, or original videos.
