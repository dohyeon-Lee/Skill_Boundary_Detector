# Converted realworld pause filtering

CPU-only filtering of the **completed converted dataset**, independent of download
and conversion. Edit one `filter_config.yaml`, then run:

```bash
./filter_dataset.sh --dry-run  # count removals, no output dataset
./filter_dataset.sh            # create/resume the separate filtered dataset
./filter_dataset.sh --verify   # decode every output video and validate alignment
```

The current YAML reads `dataset_DROID/coffee_making_v3` and creates the conservative
`dataset_DROID/coffee_making_v3_noops`, using the same weak preset as
`coffee_making_noops` and `coffee_making_v2_noops`. Existing data, global training selection and
running jobs stay untouched. A changed rule requires a different `output_name`;
partial episode caches resume only under the same request. Storage errors stop
the run without automatic resubmission.

A pause requires small changes in **all four** of measured joint angles,
derived DROID joint commands, measured gripper position and gripper commands.
Both neighboring transitions are checked. Only interiors of sustained pauses
are removed; the ends of a pause and episode endpoints are retained. The
derived command `(target - measured)/0.2` can remain nonzero while holding a
pose, so its zero magnitude alone is not a useful coffee pause detector.
This is our realworld pause heuristic, not LIBERO's exact no-op predicate or
OpenPI's training-start-only non-idle rule. Inspect the resulting videos before
training; deliberately stationary contact/wait behavior can also be removed.

The new 15-Hz timeline **compresses original time**. Numeric fields, video frames
and per-frame camera calibration use exactly the same selection. Original
`source.frame_index`, `source.timestamp`, camera timestamps, action values and
episode IDs remain preserved; `filtering.input_frame_index` maps to the parent.
Statistics, frame indices, video intervals and metadata are rebuilt.
`filtering_report.json` records counts and removed frame ranges per episode.
Derived SBD/FSQ labels must be rebuilt, not copied from the original timeline.

Preview the current play result without changing the global selection:

```bash
cd ../visualized_dataset
./visualize_training_dataset.sh --dataset play_data_noops
```

Preview without changing global training data:

```bash
cd ../visualized_dataset
./visualize_training_dataset.sh --dataset coffee_making_noops
```

Its HTML is `visualized_dataset/outputs/coffee_making_noops/index.html`.

For all 25 original/filtered episodes side by side:

```bash
cd ../visualized_dataset
./compare_filtering.sh
```

This writes `outputs/coffee_making_noop_comparison/index.html`, using the
existing external/wrist MP4s through local media links without re-encoding.
Choose independent 15-Hz playback to see time saved, or original-frame
alignment to inspect removed intervals (the filtered panel holds the preceding
retained frame during a removed interval). The timeline marks removed ranges,
and the table lists per-episode frame counts and time saved. `--source`,
`--filtered`, and `--output` can select another comparison without editing
global training settings.
For later training, change only `droid_dataset.name` in DROID global config to
`coffee_making_noops`. Its short `filtered_from: coffee_making` registration
inherits raw/camera metadata, and resolves the converted folder and training
view as `coffee_making_noops` / `coffee_making_noops_joint_velocity`. No YAML
anchors or copied HF settings are needed. The original selection stays active
until you change `name`. pi05's additional non-idle mask is computed on the
original timeline and then mapped to surviving frames; remote pi05 launchers
transfer the resulting portable mask, not the original source tree.

Compare the original, conservative and moderately stronger versions together:

```bash
cd ../visualized_dataset
./compare_filtering.sh --filtered coffee_making_noops coffee_making_noops_2 \
  --output outputs/coffee_making_noop_comparison_3way/index.html
```

The viewer supports multiple filtered versions, each with its own deletion
timeline and original-frame mapping. This command references existing MP4s;
it does not re-encode or copy them. The two-way report remains available.

Current conservative thresholds: measured joint change `0.002`, command change
`0.02`, gripper change `0.005`, minimum pause `8` frames, preserve `2` edge frames.
The moderately stronger `_noops_2` preset uses `0.003 / 0.035 / 0.005 / 6 / 1`.
Further versions can use names `coffee_making_noops_3`, `_4`, etc.; create only
the requested version and always filter the original `coffee_making`, never
an already filtered dataset. Register a future name with
`filtered_from: coffee_making` before selecting it for training.
