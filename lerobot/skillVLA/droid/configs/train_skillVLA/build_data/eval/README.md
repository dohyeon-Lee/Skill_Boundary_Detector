# DROID SkillVLA target video

Run `./run_visualize.sh` here; it uses CPU only. `episode_id` chooses one
converted episode, while the global dataset and PT `dataset.run` select the
existing build. `dataset_run` optionally selects another existing build.
No policy inference, dataset rebuild or training changes are performed.

`visualize_config.yaml` selects the display:

- `target_mode: calibrated_tcp` previews the corrected targets. It applies the
  user-supplied EEF-local `tcp_offset_m: [0, 0, 0.150]` to **both** current and
  boundary poses, using converted rotation vectors (source Euler xyz). This is
  a nominal collection setting, not a measured TCP. Both cameras use recorded
  rectified intrinsics and camera-to-base matrices, with the wrist matrix at
  the **observation** frame. Source conversion and training letterboxing are
  each applied exactly once. No LIBERO camera geometry or joint-as-pose is used.
- `target_mode: recorded_training` (default) shows the selected build's saved
  TCP/XYZ/UV. For calibrated builds, wrist labels use the training helper and
  stored per-frame geometry; no TCP offset or corrected UV is recomputed.
  Selecting an old build still reproduces its original training-label audit.

Corrected reports use the suffix `_calibrated_tcp150`; the original report and
MP4 remain in their existing directory. Each report has `index.html`, an H.264
`episode.mp4`, a poster, `frames.json`, `episode_targets.json`, and verification
JSON files. The whole MP4 is decoded to verify frame count, FPS and resolution.
All source data/calibration selected for this episode are SHA-checked.

The corrected preview shows green current TCP, orange skill-end TCP, and purple
patch targets in both views. Out-of-camera targets are masked; wrist targets in
the current TCP's patch are also masked, preserving the self-patch exclusion
rule. The rectangle marks the center cell of the Gaussian target. UV uses
image-edge normalization `(pixel + 0.5) / size * 2 - 1`, so the displayed pixel
and `floor((uv+1)/2*grid)` select exactly the same patch after letterboxing.

The video preserves all episode frames at native FPS. A skill owns
`[frame_start, frame_end)` and its goal uses `min(frame_end, length - 1)`, matching
the endpoint store. Six frames of light tint mark each transition; timeline and
chapter buttons help inspect them. Random training jitter/image augmentation
are excluded from this canonical-boundary check.

`geometry_convention.json` records the user-supplied convention. The corrected
XYZ is displayed in base-frame metres; old flange quantiles are deliberately
not used to normalize it. `summary.json` includes independent comparison of
converted rotvec TCP against source Euler TCP and of converted projection
against source K/extrinsic plus the conversion pixel transform. This verifies
coordinate implementation, not physical calibration accuracy. Applying this
correction to a production dataset requires a separate rebuild. The build and
new training-label path now share `lerobot.policies.skillVLA.calibrated_targets`
with this preview. New builds record `skill_patch_geometry: droid_rectified_tcp_v2`
and already contain TCP poses; the evaluator avoids adding the offset again.
Existing reports and datasets retain their original target convention.
