# LIBERO FSQ evaluation

The layout matches ABC, DROID and MimicGen: `FSQ/eval/eval_config.yaml`,
`FSQ/eval/submit_eval.sh`, `FSQ/eval/src/` and `FSQ/eval/outputs/`.
Replay, codebook/decoder inspection and motion-analysis code all live here.
Existing evaluation settings are preserved; moving the directory does not queue
another evaluation or change checkpoints or scientific settings.

```bash
cd lerobot/skillVLA/libero/configs/train_skills/FSQ/eval
./submit_eval.sh --dry-run       # read-only plan; no snapshot or Slurm submission
./submit_eval.sh --75750         # selected existing allocation
./submit_eval.sh                 # server-profile scheduler
./submit_eval.sh --yonsei-plan   # portable dependency preview
./submit_eval.sh --yonsei        # Yonsei scheduler
```

Completed LIBERO checkpoint replays automatically add an **EEF / continuous FSQ
motion atlas** link to their checkpoint and collection pages. This is a single
model analysis; it does not require a comparison model or another YAML option.

For the actual FSQ used by the main LIBERO PT dataset:

```bash
python src/motion_analysis.py --standard
```

The main PT `stage1_common_config.yaml` dataset selection and its `fsq_source.json`
resolve the checkpoint. Its SHA must match the FSQ copied into the PT dataset.
The archived PT skill intervals determine row order and boundaries, even if the
segmentation folder has since been rebuilt. Inputs are recovered from recorded
dataset actions/states and must reproduce every archived code before publishing.
The default output is `outputs/libero_main_standard_epoch2000/analysis/index.html`.
To backfill an existing replay, use `--manifest <checkpoint>/metrics/manifest.json`.

For another checkpoint, analyze its complete training skillset without replaying
the simulator (run inside a GPU allocation):

```bash
python src/motion_analysis.py --model-path /path/to/FSQ_epoch2000.pt \
  --output outputs/libero_power1_epoch2000 --device cuda --display-name 'LIBERO power1 FSQ'
```

The adjacent `fsq_meta.json` selects the original dataset and segmentation.
Encoding and continuous-coordinate extraction use the selected device; motion
metrics use CPU. Reports retain every source skill and validate that continuous
extraction reproduces the saved discrete codes.

Both panels show XZ, XY and interactive XYZ motion plots. One selects examples
by standardized measured EEF translation/rotation distance; the other by the
bounded FSQ coordinates immediately before rounding. Each selects up to three
near-centroid, three median-distance and three farthest distinct skills. The
FSQ panel also plots the continuous-coordinate distribution. Video availability
is stated explicitly; the standalone main-PT report covers every source skill.
The whole-population 3D cube uses the same fixed bounded FSQ range, code-center
and rounding-boundary overlays as DROID. It displays every skill without point
subsampling, with rotation, orthogonal views and code highlighting.

The same metric/renderer implementation is shared with the DROID atlas. Original
videos are linked without re-encoding. The adapter saves separate, source-pinned
continuous latents and preserves source encodings, checkpoints and dataset rows.
Existing-replay analysis runs on CPU and resumes unchanged sources from its private cache.
