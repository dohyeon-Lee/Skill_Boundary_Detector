# SkillVLA backbone selection

Set `skillvla_backbone` in `PT/stage1_common_config.yaml` or
`FT/newtask_ft_common_config.yaml` to `pi05`, `groot_integrate`, or
`groot_seperate` (the selector spelling is intentional). pi0.5 retains its
existing implementation. Both GR00T variants initialize the VLM and action
expert from `models/groot_n1_7_base`, with strict pretrained weight validation.
The usual PT/FT VSA and Predictor scripts select `.venv_groot_lerobot`.

## Agreed GR00T VSA contract

New PT configurations save `groot_training_revision: pi05_aligned_v1` and add
`_aligned1` to the output name. This versions the complete data, architecture,
precision and FT contract. Historical checkpoints without this metadata migrate
to `legacy_v0` and reconstruct their original implementation. Loading or resuming
with a conflicting revision fails. Changing code does not restart running jobs.

1. Action FM pads targets to native **132 dimensions before sampling noise**.
   Training and inference diffuse the entire padded vector. Only actual action
   dimensions (LIBERO: 7) and valid steps contribute to loss; inference returns
   the actual 7 dimensions. Default action loss divides the batch-wide squared
   error sum by the total valid-step count times actual action dimension.
   `reduction="none"` retains per-sample means for diagnostics.
2. Skill injection uses a normally initialized single Linear, matching pi0.5
   SkillVLA. It broadcasts only to action/full-skill tokens in early self blocks;
   the native proprio token is excluded from this broadcast.
3. `groot_training.uv_conditioning: attention_ffn` conditions both attention
   normalization and FFN normalization in the early half, **including proprio**.
   UV-to-time projection retains its pi0.5 MLP/zero-final initialization; extra
   FFN affine heads start at zero. Late blocks retain native conditioning.
   Native ordinary residuals remain; no conditional residual gate is added.
   Historical `attention` mode remains loadable. FT inherits its source mode.
4. Two independent recurrent banks contain 100 tokens each, width 256, 4 heads.
   Readers keep their query and memory norms. Bank output uses a plain Linear
   256→2048, without an extra output LayerNorm. Full-skill readout remains
   LayerNorm→Linear→LayerNorm→Linear (`groot_bottleneck_readout_revision: pi05_v1`).
5. Both readers receive the last VLM tap **after the native final RMSNorm**;
   intermediate layer taps retain their original locations. Termination applies
   its private memory norm after detach. The action banks share their own norm.
6. Skill/UV prompt text matches pi0.5 formatting (`.6g`, 256 UV bins and its
   punctuation) with the State field removed. Native Qwen tokenization/chat
   templates and causal attention remain. No proprio enters the VLM prompt.
7. Images follow the base checkpoint's `processor_config.json`, including
   float→uint8 conversion and cv2 `INTER_AREA`. Current assets specify shortest
   edge 256, crop fraction .95 (243 pixels for a square 256 input), then resize
   back to 256. Train uses random crop; eval uses center crop. A sample shares
   one relative crop position across cameras/time. The old independent230crop /
   224-bilinear path is legacy only. Predictor's separate1.1zoom is not added;
   the extra pi0.5 VSA Top zoom is rejected for this native contract.
8. Pixel-center affine geometry drives UV inputs, clean patch labels and inverse
   video overlays. Finite offscreen targets retain nearest-border supervision.
   Native crop transforms run before clipping; the same clipped UV feeds VLM
   text and Expert conditioning. Invalid projection checks and exclusion of the
   wrist gripper's own visible patch remain. XYZ labels stay in their raw frame.
9. During training, endpoint XYZ receives independent Uniform[-.01,.01] metre
   noise on each axis, then projects through calibrated Top camera geometry and
   the native crop. Both VLM and Expert receive that one noisy UV. Aux/full-skill
   targets remain clean; evaluation adds no noise. Training requires calibrated
   camera matrices and valid endpoints.
10. Parameters remain FP32. With `groot_training.use_bf16: true`, native VLM,
    DiT and VL frontend compute under BF16 autocast. Added SkillVLA readers,
    projections, full-skill I/O, visual auxiliary heads and termination compute
    in FP32. Casts occur at native-module boundaries; targets/losses remain FP32.
11. With `freeze_expert: true`, FT freezes native DiT, state/action encoders,
    action decoder, position/output modules, skill/UV projections and plan I/O.
    **Native `vlln` and all four VL self-attention layers remain trainable**.
    Motion modules stay in eval mode; frontend follows train/eval mode. New
    bottlenecks/output projections/visual heads/termination remain trainable.
12. The readable `groot_training.bottleneck` settings select the custom bank
    geometry. `groot_training.native` documents pretrained constants; conflicting
    values fail before training. Resolved/saved `groot_native_settings` records
    actual depths, padded dimensions, timestep/noise convention and image assets.
    Native inference uses 4 updates and 1000 timestep buckets, rather than the
    shared pi0.5 inference setting. Native layer counts are 32 (early16), VLM16,
    VL frontend4; pi0.5's last-n9 field does not determine GR00T depth.

## Preserved native and shared behavior

`groot_integrate` cross-attention reads the complete100-token bank.
`groot_seperate` uses50visual/50condition tokens with shared mixing and native
text/image alternation over the corresponding half. Aux queries remain in the
visual half. Native `vlln` and VL self-attention process each bank separately.
There is no raw VLM→Expert bypass. The default saved bridge contract is `native`.

`groot_training.bridge: {mode: gated, heads: 8, gate_init: 0.01}` selects the
gated-reader experiment for integrate or separate. Only the 16 native Cross slots are replaced;
the 16 Self blocks, native AdaLN/FFN and proprio route remain. Each expert half
shares one fresh general97 attention and one fresh aux3 attention, with separate
per-Cross-slot `tanh` gates initialized at0.01. The old Cross modules are removed,
not run in parallel. New readers/gates compute inFP32 and remain trainable inFT.
No extra query normalization is inserted after native AdaLN. Gate means are
logged under `bottleneck_bridge/{lower,upper}/{general,aux}_gate_mean`.
The saved bridge fields reconstruct checkpoint architecture and reject mismatched
resume/load overrides. Output names include `gatedbridge`, head count and gate
initializer. `bspline.gripper_action: false` uses the existing8D proprio targets
(pose6 + two finger qpos), identified by `proprio8` in gated-run names.
Separate keeps its native condition/visual alternation: condition Cross slots
read the50 condition tokens through the general reader, with no aux update;
visual Cross slots read47 general visual tokens plus3 aux tokens. Empty aux
reads are skipped to avoid all-masked attention. Recurrent token mixing and the
native VL frontend remain the same as the existing separate implementation.

Native expert proprio, learned action/full-skill positions, causal VLM masks,
vision patch merging, cross/self blocks and noise-at-zero timing remain.
Full-skill FM shares the early half, with separate I/O and clean B-spline
targets/quantile statistics: proprio8 by default, or pose6+gripper-action7D
when `bspline.gripper_action` is enabled. Optional historical
proprio AdaLN termination is still loadable; default termination has no proprio.
Termination gradients never enter the VLM/Expert, and its clipping is separate.
Transition randomization and current/past/post-end supervision remain shared.

Predictor keeps existing mode2 readers, losses and crop/UV transforms, replacing
only its pretrained VLM. An external pi0.5 Predictor can be used if FSQ codebook
and targets match. Predictor backbone is selected independently by its checkpoint.

## Optimizer and FT configuration

Both GR00T selectors use the completed general N1.7 lab recipe: AdamW LR1.6e-5,
betas(.9,.999), epsilon1e-8, weight decay1e-5 and clip1.0. Bias/norm parameters
have no weight decay. Warmup is1000 PT updates /500 FT updates, then constant LR.
GR00T LR does not multiply by GPU count. The common `groot_training` block
supersedes the component YAML's pi0.5 optimizer/schedule only for GR00T.

FT auto-selects the matching100k PT run and inherits architecture/statistics,
crop/UV revision, B-spline representation and transition randomization. Override
`warm_start.backend_sources.<backend>.vsa_checkpoint: {run: NAME, checkpoint: "100000"}`
to select another run. Source revisions remain inherited, including legacy ones.
A changed training/optimizer contract requires a fresh output; resume refuses
conflicting settings instead of silently restoring old values.

## Evaluation, assets and verification

Use the existing PT/FT eval YAMLs and `submit_eval.sh`. Saved VSA metadata selects
the runtime and matching implementation. LIBERO simulation versions remain the
same. Full-skill overlays sample the trained auxiliary flow with isolated RNG.
W&B exposes action, B-spline, patch, XYZ, termination and per-bank diagnostics.

The external pi0.5 Predictor retains its PaliGemma image/text embedding scales
inside the newer GR00T Transformers environment through `pi_gemma.py` runtime
compatibility. This does not change its checkpoint weights or GR00T GT training.

Install with `bash setup_env.sh --groot-only`. Model weights and native processor
configuration are required. Cosmos tokenizer/image sidecars are prepared by:

```bash
.venv_groot_lerobot/bin/python lerobot/skillVLA/libero/configs/train_skillVLA/PT/src/groot/prepare_assets.py
```

Inspect a resolved configuration without launching:

```bash
.venv_groot_lerobot/bin/python lerobot/skillVLA/libero/configs/train_skillVLA/PT/src/groot/train.py \
  --config lerobot/skillVLA/libero/configs/train_skillVLA/PT/VSA/vsa_train_config.yaml \
  --phase pt --component VSA --print-only
```

CPU tests use real small native Qwen/DiT modules and the pinned processor's pixel
transform. They verify causal taps/final RMSNorm, native image pixels and UV,
padded action diffusion, FP32 adapters, gradient separation, FT module modes,
strict checkpoint reconstruction, legacy compatibility and PT/FT inheritance:

```bash
PYTHONPATH=lerobot/src OMP_NUM_THREADS=4 .venv_groot_lerobot/bin/python -m pytest -q lerobot/tests/policies/skill_groot
```
