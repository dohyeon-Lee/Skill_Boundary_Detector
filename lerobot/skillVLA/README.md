# SkillVLA workflows

The project-specific pipelines live here, alongside the upstream `examples/` directory:

```text
lerobot/
├── examples/            # Upstream LeRobot examples
└── skillVLA/
    ├── servers/        # Shared machine, storage and scheduler profiles
    ├── abc/configs/    # ABC datasets, simulator, training, and evaluation
    ├── libero/configs/ # LIBERO datasets, training, and evaluation; shared helpers
    ├── mimicgen/configs/ # MimicGen datasets, training, and evaluation
    ├── droid/configs/  # Local raw DROID conversion and dataset inspection
    └── analysis/       # ABC/LIBERO analysis reports and media
```

Each environment keeps its own `configs/global_config.yaml` for dataset/model
defaults. All workflows share the machine overlays in [`servers/`](servers/):
edit a server profile once to apply it to ABC, LIBERO and other folders here.
Submitted jobs use a private profile copy in their config snapshot; changing the
live profile does not change queued or running jobs.
Run the existing `submit_*.sh` commands from their folders here.
`setup_env.sh` and `hf_sync.sh` at the repository root use this layout too.

For an NHN GPU Hub container without Slurm, use [`servers/nhn.yaml`](servers/nhn.yaml).
The checkout at `/NHNHOME/dohyeon/Skill_Boundary_Detector` selects it automatically;
for a different path, run `export SBD_SERVER=nhn` in the NHN terminal first.
Run `bash setup_env.sh` if the environment is not installed, then use the usual
`./submit_train.sh` or `./submit_eval.sh` from the workflow folder, without
`--yonsei`, `--runpod`, or a Slurm job ID. Jobs run detached on the NHN machine
through the existing local runner. Data, models and checkpoints must be available
under that checkout, using the same relative paths as on the other servers.
From the repository root, list or stop these jobs with:

```bash
bash lerobot/skillVLA/libero/configs/src/submit_job.sh list
bash lerobot/skillVLA/libero/configs/src/submit_job.sh stop JOB_ID
```

To prepare missing inputs from Hugging Face before training, use the repository's
`submit.sh` wrapper **inside NHN** (after installing the environment). For example:

```bash
# Run from the repository root. Native PT/FT configs and --config are unchanged.
./submit.sh lerobot/skillVLA/libero/configs/train_skillVLA/PT/VSA/submit_train.sh
./submit.sh --prepare-only lerobot/skillVLA/libero/configs/train_skillVLA/FT/VSA/submit_train.sh
./submit.sh --check lerobot/skillVLA/libero/configs/train_pi05/FT/submit_train.sh
./submit.sh lerobot/skillVLA/droid/configs/train_skillVLA/PT/Predictor/submit_train.sh
```

The wrapper supports the existing SkillVLA VSA/Predictor and pi05 PT/FT training
launchers. It reads their common/component YAMLs, reuses complete local inputs,
downloads the required dataset/build folders, checkpoints and model/tokenizer
files from `hf_dataset_repo` / `hf_checkpoint_repo`, and then runs the original
configuration validator before submitting. Known base models can also come from
the same upstream HF repositories used by `hf_sync.sh pull --models`.
DROID keeps its own dataset/group selection and data/output roots; if it omits
the HF repository names, only those names inherit the shared defaults. Its
`pi05_droid` model also has the pinned official HF download fallback.
Downloads use pinned revisions, content hashes and atomic file publication.
Metadata-only datasets and missing weight shards do not count as ready inputs.
Selected-episode FT downloads existing selected datasets/builds; it does not
silently build a different selection or submit a build to Slurm.

If an input is absent on HF, an HF repository is inaccessible, disk space is
insufficient, or validation fails, no training is submitted. The terminal lists
the required project-relative paths and writes `.cache/hf_inputs/<id>.json`.
Upload missing inputs from the lab with those same relative paths and retry;
the wrapper never uploads files. Private/gated repositories require
`hf auth login` and access to the relevant repository. `--prepare-only` downloads
and validates without submitting; `--check` inspects without downloading or
submitting. Native `./submit_train.sh` remains available without this preparation.

Dataset and checkpoint roots (`dataset_*`, `outputs_*`, `models/`) stay at the
repository root or their configured storage volumes. Relative video links keep
the same directory depth. FSQ checkpoint module names are unchanged.

The DROID PT Predictor recipe also enables automatic checkpoint backup:

Its top-level `change_language: "Interact with objects"` replaces the task
instruction at preprocessing time. Set `change_language: ""` to use recorded
tasks. Proprio/state tokenization and source dataset files stay unchanged. The
override is saved in the policy and processor for resume and inference.

```yaml
training:
  keep_checkpoints: 1
  protect_checkpoints: [50000, 100000]
  hf_checkpoint_sync:
    enabled: true
    repo: Dohyeon-Lee-02/SkillVLA-checkpoints
```

Every completed save updates the HF backup under the same project-relative run
path. HF keeps the newest checkpoint plus protected steps; local storage keeps
only the newest after uploads are verified by file size and content hash at the
uploaded commit. Protected checkpoints also trigger saves at those exact steps.
During a failed/pending transfer, extra local recovery copies remain and the
background worker retries. Partial saves and downloaded/linked checkpoints are
preserved. HF login with write access is checked before model startup. Training
completion waits for the final backup; NHN itself is never stopped.
Backup status and transfer logs live in the run's `.hf_checkpoint_sync/` folder
(`status.json`, `sync.log`). `enabled: false` disables HF transfer; explicit local
retention without an archive keeps its existing validation rules.

Previously published HF datasets and checkpoints retain their existing remote
paths. Evaluation manifests and report downloads accept the old
`lerobot/examples/{abc,libero,analysis}` prefixes and resolve them locally under
`lerobot/skillVLA/`.
