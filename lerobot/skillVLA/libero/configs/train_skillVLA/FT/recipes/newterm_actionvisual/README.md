# Partial Expert FT with action and visual losses

These recipes start fresh FT from the original LIBERO SkillVLA PT100K
checkpoint, retaining its normalization statistics. Each mode has independent
recipes and outputs for combinations 1, 6, and 16.

| Mode | Expert layers trained | Expert layers frozen | Fullskill heads | Action I/O and head |
| --- | --- | --- | --- | --- |
| prefix9 | 1–9 | 10–18 | Trainable | Frozen |
| suffix9 | 10–18 | 1–9 | Frozen | Trainable |

The objective is **action flow loss plus the original visual auxiliary losses**.
Both visual bottlenecks retain their visual supervision. Fullskill/skill flow
supervision and termination supervision are disabled; the model architecture
and integrated termination head are retained. A trainable head with no path
to an active objective receives no optimizer update.

The selected FT data, batch size 16, learning rate 2.5e-5, 500-step warmup,
and 10,000-step duration match the corresponding previous partial freeze FT.
Only checkpoints 5,000 and 10,000 are saved and protected.

All four gradient checkpointing streams are enabled, except for prefix9
combination 1, where they are disabled as requested for the initial B200 run.
The allocation plan and runtime objective checks are recorded under
`.cache/maintenance/libero_partial_actionvisual_20261204`.
