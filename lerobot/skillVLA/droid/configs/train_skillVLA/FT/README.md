# DROID / realworld SkillVLA FT

VSA and Predictor share `newtask_ft_common_config.yaml`. Choose the converted
dataset name/group, PT checkpoints and training episode IDs there.
This does not change the global PT/play dataset. No GPU is submitted until all
inputs validate. VSA defaults to `adaptation.variant: skill_prefix`, matching
LIBERO prefix9: train Expert L1–9 and fullskill heads, freeze L10–18, final norm,
action I/O and shared time/skill/proprio inputs. VLM, vision and enabled auxiliary
heads retain their normal FT trainability. Existing PT checkpoints and outputs
are never modified.

## VSA variants

All variants retain the PT architecture, DROID two-camera geometry, calibrated
TCP targets, integrated termination head, trajectory representation, controller
joint-velocity8/state8 interface, normalizers and transition jitter. The VLM,
visual bottleneck/bridges and enabled auxiliary heads follow the shared LIBERO
FT contract. The following choices control the Expert/action side:

| `adaptation.variant` | Expert / action training |
| --- | --- |
| `frozen_expert` | Freeze all Expert layers, norm, action I/O and shared time/skill projections. |
| `action_suffix` | Train the action-side suffix layers; freeze fullskill prefix and action head. Requires `skill_flow_loss: false`. |
| `skill_route` | Train all Expert layers, fullskill heads and final norm/output head; keep action input/shared time/skill projections frozen. Requires `skill_flow_loss: true`. |
| `full_unfreeze` | Full FT without additional Expert/action-side freezing. |
| `frozen_skill_core` | Freeze fullskill core/heads; train action suffix, action I/O/norm and any vision-connected prefix layer. |
| `skill_prefix` | Train fullskill prefix layers/heads; freeze action suffix/head and shared time/skill/proprio inputs. |
| `bridge_head` | Train exactly the Expert layers with visual connections and the action output head; freeze other Expert layers, final norm and shared inputs. |

Compatibility remains exactly the shared LIBERO contract. In particular,
`frozen_skill_core` currently accepts the original `uv_bspline_skill_*` planner
family, not the current Dual bottleneck checkpoint; unsupported combinations
are rejected before submission. The other six recipes support the current
pi05 Dual independent planner, subject to their stated loss settings.

`skill_flow_loss` selects the inherited fullskill loss (B-spline for the current
PT), `visual_aux_loss` selects calibrated visual targets, and `termination_loss`
controls integrated termination supervision. They do not replace the model
architecture. A legacy wovis planner may disable an ineffective skill loss in
the shared resolver; its effective setting and output suffix are reported.

FT inherits the PT checkpoint's crop, gripper-state/action trajectory choice,
termination design and start-proprio option. Those historical LIBERO model
variants are selected by their PT checkpoint, not by editing the FT architecture.

## Prepare data

Set `dataset.pca_source` and `mean_source` independently to `pt` or `ft`; both
default to `pt`. Original FSQ weights, DP checkpoint, SBD recipe, PCA and mean
are derived from the selected PT VSA or Predictor, with hashes checked against
the original PT build/training contracts. No manual `build:` paths are needed.
The PT source selectors use only `{run: ..., checkpoint: "100000"}` and global roots.

```bash
cd lerobot/skillVLA/droid/configs/train_skillVLA/FT
./prepare_dataset.sh --dry-run
./prepare_dataset.sh --JOB_ID
```

This builds all episodes of the selected dataset/group once: episode workers
collect curves, reuse the PT threshold or reduce one FT global mean, segment,
then encode with the unchanged PT FSQ. PCA `pt` reuses the PT artifact without a
target fit; `ft` fits on this full FT build corpus. The output name and reference
hashes are automatic. Changing `n_episodes` or `episode_ids` affects training only,
so 1-, 2- and all-demonstration FT reuse exactly the same completed build. Changing
PCA/mean choices creates a separate output. Videos remain linked without re-encoding;
TCP150 external/wrist UV, patch and XYZ targets are reused. The original explicit
`build.fsq_checkpoint`/`build.skillset` interface still accepts old frozen recipes.

## Submit training

```bash
cd lerobot/skillVLA/droid/configs/train_skillVLA/FT/VSA
./submit_train.sh --dry-run
./submit_train.sh --JOB_ID       # existing allocation, memory guard
./submit_train.sh --yonsei-plan  # remote input/resource plan only
./submit_train.sh --yonsei       # same shared remote dispatch
# Predictor uses FT/Predictor/submit_train.sh with the same options.
```

VSA defaults to batch16/workers8, LR2.5e-5, warmup500, 50k steps; Predictor
defaults to 20k steps and inherits its PT batch size, reader/mode and codebook.
Gradient checkpointing is false and can be changed in each component YAML.
Global `idle_filter.FT_VSA` / `FT_PRED` select training starts only. DROID video
links are dereferenced onto job-local storage. FT uses new optimizer/scheduler,
fresh W&B runs in `DROID_SkillVLA_FT`, and `outputs_DROID/skillVLA_FT`.
Re-submitting an existing valid FT run restores its own full training state.
No automatic GPU submission, evaluation, HF publication or allocation release
is part of preparing these files.

## Submit components together

`train_pi05/FT/pi05_FT_config.yaml` also follows this common YAML's dataset/group,
episode IDs and `warm_start.pi05_checkpoint`. Direct pi05 FT and Predictor FT
therefore use the same selected demonstrations. Each component retains its own
training schedule; pi05 uses raw commands/states and needs no FSQ labels.

Set `parallel_training` here, then run `./run_parallel.sh --plan` to freeze and
validate every enabled recipe, or `./run_parallel.sh` to submit them through the
existing native wrappers. `target` accepts `slurm`, `yonsei` or an existing lab
GPU allocation ID. Optional per-component `slurm` and `gradient_checkpointing`
overrides work like LIBERO. Disabled components require no checkpoint or recipe
selection. VSA currently stays disabled in parallel submissions; set its
`enabled: true` to include the default `skill_prefix` recipe.

Preflight checks that all enabled models use identical episode/frame IDs and
joint-command/state values before submitting any job. Frozen recipes, global
profiles and the common YAML are saved under `.parallel_runs/`; individual pi05
submissions also snapshot the common. Later edits cannot change a queued job.

## Inspect saved FT targets

After preparation, run `./visualize_sbd.sh` from this FT directory (CPU only).
It creates a source-video + FSQ skill-bar + saved SBD-curve gallery for every
episode, and an annotated external/wrist movie for `visualize_config.yaml`'s
`episode_id`. `--target` limits the SBD gallery to the selected training episodes;
`--episode-id N` changes the movie episode. Both read the same common YAML.

The movie displays the current saved TCP, saved skill-end UV/XYZ, and actual
external/wrist patch targets, with a light flash at skill transitions. It uses
the existing calibrated target visualizer: no policy/FSQ/DP inference, TCP
correction, or training submission. Source videos remain unchanged; only the
annotated inspection movie is encoded. The gallery links to that movie and its
per-frame target JSON.

To suggest a group with similar saved code order and segmentation, run
`.venv/bin/python lerobot/skillVLA/droid/configs/train_skillVLA/FT/src/select_similar.py
--report PATH_TO_SBD_GALLERY --count 10` from the project root. It adds
`similar_10.html` and `src/similar_10.json`, preserving source video URLs and
transition flashes. The overview compares normalized timelines; the JSON records
the exact episode IDs, distance recipe and source hash. This is a deterministic
candidate selection, not a semantic classification or a change to FT training IDs.
