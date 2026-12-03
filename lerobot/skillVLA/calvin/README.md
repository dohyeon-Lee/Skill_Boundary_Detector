# CALVIN: language-free play PT, then language-conditioned D FT

Current scope: selectively download original ABC play on Yonsei, convert and
verify it there, and return only compact LeRobot v3 data to the lab server.
No model training or D fine-tuning data is submitted by dataset preparation.

## Dataset preparation

```bash
cd lerobot/skillVLA/calvin/configs/generate_training_dataset/download_dataset
./prepare_dataset.sh --yonsei --dry-run
./prepare_dataset.sh --yonsei
./prepare_dataset.sh --verify  # after the return transfer completes
```

The default is one third **of the frames within each A/B/C environment**, with
whole original play recordings and their native 30 Hz sequence intact. A seeded
subset-sum selects recording lengths closest to each environment's target.
Selection never consults task labels or language annotations. Both pi05 and
SkillVLA must use the resulting identical selection manifest.

Verified source metadata: ABC has 1,795,045 frames in 147 original recordings.
The default seed 42 selects 598,348 frames in 41 recordings (5.540 hours):
A 201,235 / B 199,637 / C 197,476. These are recorded counts, not estimates
from the paper's rounded hours. The one-third subset is approximately 1.05 times
our filtered LIBERO-90's 569,249 frames, but less wall-clock behavior duration.

### Selective transfer, rather than a 517 GiB raw download

The official ZIP supports HTTP byte ranges. Its ZIP64 central directory is
indexed on disk (~230 MB directory, ~231 MB SQLite index), and only selected
frames are requested. Within each deflated NPZ, actions/state/RGB are before
the depth/tactile suffix. The converter reads the compressed prefix until all
six requested NPY fields are complete, verifying each field's CRC. It does not
download the trailing sensors in that case. Source ordering changes can require
more of a frame to be read. It never falls back to downloading the whole ZIP.

The original archive is HTTP-only; identity is pinned by URL, size, ETag and
Last-Modified. Metadata/full-member reads check outer ZIP CRC; selective prefix
reads check individual inner NPY CRCs. The latter deliberately cannot validate
the CRC of the outer member without reading the skipped suffix.

### Stored contract

* RGB: `observation.images.image` (200x200) and `wrist_image` (84x84), H.264,
  CRF 18, no resizing/flipping/cropping, 30 Hz. Video is lossy; source arrays
  used during conversion are exact, while stored videos use this explicit codec.
* Action: original `rel_actions`, 7D XYZ/Euler relative **world-frame** command
  with CALVIN scale 50/20, gripper -1 close / +1 open. No action shifting or
  temporal aggregation. Original absolute `actions` is retained separately.
* State: 7D measured XYZ/Euler/gripper opening width. Original 15D `robot_obs`,
  including all seven joints, and 24D `scene_obs` are retained. No fabricated
  two-finger proprio values and no replacement with commanded gripper action.
* Original frame index and environment index retained on every row. An episode
  is an entire original play recording, never a language-annotation clip.
* Language task is the constant `Interact with objects` for every PT row.
* Camera: exact collection YAML, fixed-camera K/world-to-camera/projection,
  wrist K retained under `meta/calvin/`. Wrist extrinsics are dynamic and must
  later be recovered using same-frame joints and the recorded gripper_cam link.
  Projection visual verification is not claimed by the conversion step.

Completed output: `dataset_CALVIN/calvin_ABC_play_third_seed42/`.
It includes `meta/calvin/selection_manifest.json`, original recording ranges,
`conversion_manifest.json`, `verification.json`, `checksums.json`, `preview.png`.

### Execution and recovery

`--yonsei` creates a private code/YAML snapshot and a **CPU-only** dell_cpu /
cpu_qos / ys_ms job. Eight recording workers each use four network reader threads
(32 concurrent HTTP requests);
video encoders use one thread each. It reserves 2 CPU cores, 64 GiB and 24 hours,
and requests no GPU. The launcher prints a local `.cache/calvin_prepare/.../receipt.json`.
A detached local receiver waits for the remote verified output, rsyncs to a
hidden `.receiving` tree, verifies file hashes, and atomically publishes it.
No raw ZIP, central-directory cache, or temporary episode cache is returned.

Completed recording caches are verified by SHA256 and reused when resuming an
identical request. Recording worker count and CPU allocation are execution settings
and do not change the data request hash. A changed source/data config/converter requires a new output name
or explicit inspection/removal of the old unfinished request. On ENOSPC the
job stops and is **never automatically resubmitted**. Existing other experiments,
allocations and model outputs are untouched. Remote caches are retained for
recovery; they are not automatically deleted by a return transfer.

## Subsequent stages

Folders/configs mirror DROID: `train_skills/DP`, `train_skills/build_data`,
`train_skills/FSQ`, `train_skillVLA/build_data`, `train_skillVLA/PT/{VSA,Predictor}`,
`train_pi05/PT`. Current work prepares the dataset and candidate recipes only.
DP/FSQ use the shared implementations; CALVIN-specific spatial target generation,
the 7D measured full-skill representation, and pi05 rollout/controller validation
must be connected/validated before VSA/predictor training is submitted. Do not
point LIBERO camera restoration or DROID joint-velocity adapters at this dataset.
Training budgets and physical-time horizons in these recipes are starting points,
not a submitted or finalized experiment protocol.

Sources: [CALVIN dataset](https://github.com/mees/calvin/blob/main/dataset/README.md),
[camera projection](https://github.com/mees/calvin_env/blob/main/calvin_env/camera/camera.py),
[GR-1 10% language-data experiment](https://gr1-manipulation.github.io/static/paper.pdf).
The GR-1 subset concerns annotated demonstrations; our subset concerns full
continuous play and is a different experimental setting.
