"""Two read-only recurrent bottlenecks over pretrained GR00T N1.7.

The native causal VLM, state/action encoders, DiT blocks and action decoder
retain their weights. Only the DiT conditioning memory and early skill/UV
conditioning change. There is no raw VLM -> DiT bypass.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .backbone import GrootVLM
from .native import load_native, native_modules
from .contracts import aligned, fp32_region, native_compute, custom_compute
from lerobot.utils.gradient_checkpointing import checkpoint_indices


def apply_suffix_ft_freeze(model):
    """Keep the shared skill half fixed and adapt the native action suffix.

    GR00T N1.7 has 32 DiT blocks: the full-skill route exits after 16.
    Bottlenecks and gated visual bridges remain trainable, including inputs
    to frozen blocks. Native state/time/position and full-skill I/O stay fixed.
    """
    expert = model.expert
    expert.requires_grad_(False)
    for layer in expert.model.transformer_blocks[model.split:]:
        layer.requires_grad_(True)
    for module in (expert.action_encoder, expert.action_decoder,
                   expert.model.norm_out, expert.model.proj_out_1,
                   expert.model.proj_out_2, expert.vlln, expert.vl_self_attention):
        module.requires_grad_(True)
    for module in (model.skill_projection, model.uv_projection,
                   model.uv_ffn_modulators, model.plan_input, model.plan_head):
        if module is not None:
            module.requires_grad_(False)


class Reader(nn.Module):
    def __init__(self, width, memory_width, heads=8):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, kdim=memory_width, vdim=memory_width, batch_first=True)
        self.self_norm = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 4), nn.SiLU(), nn.Linear(width * 4, width))

    @staticmethod
    def modulate(value, condition, index):
        if condition is None:
            return value
        scale, shift = condition[:, 2 * index:2 * index + 2].unbind(1)
        return value * (1 + scale[:, None]) + shift[:, None]

    def read(self, query, memory, keep, condition=None):
        if not bool(keep.any(-1).all()):
            raise ValueError("Bottleneck memory mask must keep at least one token per row")
        query_norm = self.modulate(self.norm(query), condition, 0)
        value, _ = self.cross(query_norm, memory, memory, key_padding_mask=~keep, need_weights=False)
        return query + value

    def mix(self, latent, condition=None):
        norm = self.modulate(self.self_norm(latent), condition, 1)
        value, _ = self.self_attn(norm, norm, norm, need_weights=False)
        latent = latent + value
        if condition is None:
            return latent + self.mlp(latent)
        norm = self.modulate(self.mlp[0](latent), condition, 2)
        return latent + self.mlp[3](self.mlp[2](self.mlp[1](norm)))


class Bottleneck(nn.Module):
    def __init__(self, depth, memory_width, width=512, separate=False, heads=4, output_norm=True):
        super().__init__()
        self.separate = separate
        self.queries = nn.Parameter(torch.randn(100, width) * .02)
        self.readers = nn.ModuleList([Reader(width, memory_width, heads=heads) for _ in range(depth)])
        self.output = (nn.Sequential(nn.LayerNorm(width), nn.Linear(width, memory_width))
                       if output_norm else nn.Linear(width, memory_width))

    def forward(self, layers, valid, image, cameras):
        z = self.queries[None].expand(layers[0].shape[0], -1, -1)
        for reader, memory in zip(self.readers, layers, strict=True):
            memory = memory.float()
            # Dedicated aux queries read Top / Wrist / all images directly.
            pieces = [reader.read(z[:, i:i + 1], memory, mask) for i, mask in
                      enumerate((cameras[0], cameras[1], image))]
            if self.separate:
                pieces += [reader.read(z[:, 3:50], memory, image),
                           reader.read(z[:, 50:], memory, valid & ~image)]
            else:
                pieces.append(reader.read(z[:, 3:], memory, valid))
            # Both representations exchange information, including auxiliary queries.
            z = reader.mix(torch.cat(pieces, dim=1))
        return z, self.output(z)


class DetachedTermination(nn.Module):
    def __init__(self, depth, width, *, normalize_memory=True, proprio_conditioning="none", state_width=8, start_proprio=False):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(8, 256) * .02)
        self.memory_norm = nn.LayerNorm(width) if normalize_memory else nn.Identity()
        self.readers = nn.ModuleList([Reader(256, width) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 1))
        self.start_encoder = None
        if start_proprio:
            with torch.random.fork_rng(devices=[]):
                self.start_encoder = nn.Sequential(nn.Linear(8, 256), nn.SiLU(), nn.Linear(256, 256))
        self.proprio_encoder = self.proprio_modulators = None
        self.state_width = state_width
        if proprio_conditioning == "adaln":
            # Preserve every shared/baseline initialization and RNG stream.
            # Zero affine heads initially reproduce the no-proprio reader.
            with torch.random.fork_rng(devices=[]):
                self.proprio_encoder = nn.Sequential(
                    nn.Linear(state_width, 256), nn.SiLU(), nn.Linear(256, 256),
                )
                self.proprio_modulators = nn.ModuleList([nn.Linear(256, 6 * 256) for _ in range(depth)])
                for affine in self.proprio_modulators:
                    nn.init.zeros_(affine.weight)
                    nn.init.zeros_(affine.bias)
        elif proprio_conditioning != "none":
            raise ValueError("Termination proprio conditioning must be none|adaln")

    def forward(self, layers, valid, state=None, *, start_state=None):
        latent = self.queries[None].expand(layers[0].shape[0], -1, -1)
        if self.start_encoder is not None:
            if start_state is None or start_state.shape != (latent.shape[0], 8):
                raise ValueError("Termination requires normalized skill-start proprio [B,8]")
            if not bool(torch.isfinite(start_state).all()):
                raise ValueError("Termination skill-start proprio must be finite")
            latent = latent + self.start_encoder(start_state.detach().to(device=latent.device, dtype=latent.dtype))[:, None]
        proprio = None
        if self.proprio_encoder is not None:
            if state is None or state.shape != (latent.shape[0], self.state_width):
                raise ValueError(f"Termination AdaLN requires current normalized proprio [B,{self.state_width}]")
            proprio = self.proprio_encoder(state.detach().float())
        for index, (reader, memory) in enumerate(zip(self.readers, layers, strict=True)):
            memory = self.memory_norm(memory.detach().float())
            condition = (self.proprio_modulators[index](proprio).reshape(-1, 6, 256)
                         if proprio is not None else None)
            latent = reader.mix(reader.read(latent, memory, valid, condition), condition)
        return self.head(latent.mean(1)).squeeze(-1)


@dataclass
class CameraMemory:
    images: list
    offsets: list
    scales: list | None = None
    biases: list | None = None
    source_sizes: list | None = None

    def __getitem__(self, rows):
        return CameraMemory([x[rows] for x in self.images], [x[rows] for x in self.offsets],
                            [x[rows] for x in self.scales] if self.scales is not None else None,
                            [x[rows] for x in self.biases] if self.biases is not None else None,
                            self.source_sizes)

    def uv(self, uv, camera=0):
        if self.scales is not None:
            shape = (uv.shape[0], *([1] * (uv.ndim - 2)), 2)
            return uv.float() * self.scales[camera].reshape(shape) + self.biases[camera].reshape(shape)
        # Historical custom camera geometry, preserved for saved checkpoints.
        return 2 * (((uv.float() + 1) * .5 * 256 - self.offsets[camera]) / 230) - 1

    def inverse_uv(self, uv, camera=0):
        """Map native crop coordinates back to the original camera for video."""
        if self.scales is not None:
            shape = (uv.shape[0], *([1] * (uv.ndim - 2)), 2)
            return (uv.float() - self.biases[camera].reshape(shape)) / self.scales[camera].reshape(shape)
        offset = self.offsets[camera].reshape(uv.shape[0], *([1] * (uv.ndim - 2)), 2)
        return 2 * (((uv.float() + 1) * .5 * 230 + offset) / 256) - 1


def crop_cameras(images, training):
    cropped, offsets = [], []
    for image in images:
        image = F.interpolate(image.float(), size=(256, 256), mode="bilinear", align_corners=False)
        batch = image.shape[0]
        xy = (torch.randint(27, (batch, 2), device=image.device) if training
              else torch.full((batch, 2), 13, device=image.device))
        cropped.append(torch.stack([image[row, :, y:y + 230, x:x + 230] for row, (x, y) in enumerate(xy.tolist())]))
        offsets.append(xy.float())
    return CameraMemory(cropped, offsets)


def zero_last(module):
    nn.init.zeros_(module[-1].weight)
    if module[-1].bias is not None:
        nn.init.zeros_(module[-1].bias)
    return module


class GrootSkillModel(nn.Module):
    def __init__(self, config, *, native=None):
        super().__init__()
        self.config = config
        loaded = load_native(config.groot_base_path) if native is None else native
        self.vlm = GrootVLM(loaded.backbone, loaded.config.model_name, getattr(config, "groot_base_path", None))
        self.expert = loaded.action_head
        self.native_config = loaded.config
        self.aligned = aligned(config)
        self.vlm.native_final_norm = self.aligned
        self.vlm.native_image_size = self.aligned
        if self.aligned:
            from .images import DEFAULT_PROCESSING, processor_settings
            self.image_processing = (processor_settings(config.groot_base_path)
                                     if getattr(config, "groot_base_path", "") else dict(DEFAULT_PROCESSING))
            saved = getattr(config, "groot_native_settings", {})
            if saved and saved.get("image_processing") != self.image_processing:
                raise ValueError("GR00T checkpoint image processor differs from its saved training contract")
        self.depth = len(self.expert.model.transformer_blocks)
        if self.depth % 4:
            raise ValueError("GR00T Expert must split into two equal cross+self groups")
        self.split = self.depth // 2
        depth = len(self.vlm.language_model.layers)
        if self.aligned:
            actual = dict(expert_layers=self.depth, early_expert_layers=self.split, vlm_layers=depth,
                          max_action_dim=loaded.config.max_action_dim, max_state_dim=loaded.config.max_state_dim,
                          inference_steps=loaded.config.num_inference_timesteps,
                          timestep_buckets=loaded.config.num_timestep_buckets,
                          vl_frontend_layers=loaded.config.vl_self_attention_cfg.get("num_layers", 0),
                          noise_beta_alpha=loaded.config.noise_beta_alpha,
                          noise_beta_beta=loaded.config.noise_beta_beta, noise_s=loaded.config.noise_s,
                          flow_convention="noise_at_zero", image_processing=self.image_processing)
            if getattr(config, "groot_native_settings", {}):
                for key, value in actual.items():
                    if config.groot_native_settings.get(key) != value:
                        raise ValueError(f"GR00T native {key} differs from saved/resolved configuration")
            else:
                config.groot_native_settings = actual
            config.num_inference_steps = actual["inference_steps"]
        memory_width = int(loaded.config.backbone_embedding_dim)
        latent_width = int(config.visual_bottleneck_width)
        inner = self.expert.model.transformer_blocks[0].dim
        separate = config.skillvla_backbone == "groot_seperate"
        self.normalized_memories = getattr(config, "groot_vsa_adapter_revision", "memorynorm_crop_uv256_v2") != "legacy_v0"
        # pi0.5 shares one VLM-memory norm between its two action banks. The
        # termination reader has a separate norm after detach.
        self.bottleneck_memory_norm = nn.LayerNorm(memory_width) if self.normalized_memories else nn.Identity()
        aligned_readout = getattr(config, "groot_bottleneck_readout_revision", "pi05_v1") == "pi05_v1"
        heads = int(getattr(config, "visual_bottleneck_heads", 4)) if aligned_readout else 8
        self.bottlenecks = nn.ModuleList([
            Bottleneck(depth, memory_width, latent_width, separate, heads=heads,
                       output_norm=not self.aligned) for _ in range(2)
        ])
        self.skill_projection = (nn.Linear(len(config.skill_fsq_levels), inner) if self.aligned else
                                zero_last(nn.Sequential(nn.Linear(len(config.skill_fsq_levels), inner), nn.SiLU(), nn.Linear(inner, inner))))
        self.uv_projection = zero_last(nn.Sequential(nn.Linear(2, inner), nn.SiLU(), nn.Linear(inner, inner)))
        self.uv_ffn_modulators = None
        if getattr(config, "groot_uv_conditioning", "attention") == "attention_ffn":
            # UV-only residual conditioning around the pretrained FFN norm.
            # Zero affine heads preserve the native forward at initialization;
            # preserve the RNG stream and every shared baseline initialization.
            with torch.random.fork_rng(devices=[]):
                self.uv_ffn_modulators = nn.ModuleList([
                    zero_last(nn.Sequential(nn.Linear(inner, 2 * inner)))
                    for _ in range(self.split)
                ])
        plan_dim = config.skill_plan_state_dim
        self.plan_input = nn.Linear(plan_dim, inner)
        # Match pi0.5's custom plan readout, independently of the native DiT.
        # Historical checkpoints reconstruct their original SiLU head exactly.
        self.plan_head = nn.Sequential(
            nn.LayerNorm(inner), nn.Linear(inner, latent_width),
            nn.LayerNorm(latent_width) if aligned_readout else nn.SiLU(),
            nn.Linear(latent_width, plan_dim),
        )
        if getattr(config, "groot_fullskill_position_encoding", "native_v1") == "native_v1":
            if not loaded.config.add_pos_embed:
                raise ValueError("Full-skill native_v1 requires GR00T's native position embedding")
            if getattr(config, "bspline_tokens", 30) > self.expert.position_embedding.num_embeddings:
                raise ValueError("Full-skill length exceeds GR00T's native position embedding capacity")
        from lerobot.policies.skill_expert.wrist_patch_alignment import WristPatchAlignmentHead
        self.patch_heads = nn.ModuleList([nn.ModuleList([WristPatchAlignmentHead(latent_width, memory_width) for _ in range(2)]) for _ in range(2)])
        self.xyz_heads = nn.ModuleList([nn.Sequential(nn.LayerNorm(latent_width), nn.Linear(latent_width, 3)) for _ in range(2)])
        self.vlm_termination_bottleneck = DetachedTermination(
            depth, memory_width, normalize_memory=self.normalized_memories,
            proprio_conditioning=getattr(config, "vlm_termination_proprio_conditioning", "none"),
            start_proprio=getattr(config, "vlm_termination_start_proprio", False),
            state_width=getattr(config, "chunk_end_state_dim", 8),
        ) if config.vlm_termination_enabled else None
        self._termination_start_state = None
        levels = torch.tensor(config.skill_fsq_levels)
        self.register_buffer("levels", levels, persistent=False)
        self.register_buffer("strides", torch.cat((torch.ones(1, dtype=torch.long), levels.cumprod(0)[:-1])), persistent=False)
        self._term_logits = self._camera_memory = None
        self._aux = None
        # An external predictor may use a different VLM while sharing FSQ codes.
        self.skill_predictor = None
        self._step = 0
        self.bottleneck_bridges = None
        if getattr(config, "groot_bottleneck_bridge", "native") == "gated":
            from .bridge import GatedBottleneckBridge
            self.bottleneck_bridges = nn.ModuleList([
                GatedBottleneckBridge(inner, memory_width,
                    heads=config.groot_bridge_heads, slots=self.split // 2,
                    gate_init=config.groot_bridge_gate_init,
                    allow_missing_aux=separate) for _ in range(2)
            ])
            # No parallel pretrained reader, unused parameters, or raw VLM
            # bypass. Odd self-attention blocks retain their original modules.
            for block in self.expert.model.transformer_blocks[::2]:
                block.attn1 = nn.Identity()
        if config.newtask_ft_enabled and getattr(config, "newtask_ft_freeze_skill_core", False):
            apply_suffix_ft_freeze(self)
        elif config.newtask_ft_enabled and config.newtask_ft_freeze_expert:
            # Freeze motion parameters, retaining input gradients to adapters.
            for module in (self.expert, self.skill_projection, self.uv_projection,
                           self.uv_ffn_modulators, self.plan_input, self.plan_head):
                if module is not None:
                    module.requires_grad_(False)
            if self.aligned:
                self.expert.vlln.requires_grad_(True)
                self.expert.vl_self_attention.requires_grad_(True)
            self.expert.eval()
            if self.aligned:
                self.expert.vlln.train(self.training)
                self.expert.vl_self_attention.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.config.newtask_ft_enabled and self.config.newtask_ft_freeze_expert:
            # Keep fixed motion blocks in eval, but train the native VL
            # frontend in the aligned FT contract (including its dropout).
            self.expert.eval()
            if self.aligned:
                self.expert.vlln.train(mode)
                self.expert.vl_self_attention.train(mode)
        elif self.config.newtask_ft_enabled and getattr(self.config, "newtask_ft_freeze_skill_core", False):
            # Fixed motion blocks retain their PT inference behavior; gradients
            # still propagate through them to the trainable visual inputs.
            self.expert.eval()
            for layer in self.expert.model.transformer_blocks[self.split:]:
                layer.train(mode)
            for module in (self.expert.action_encoder, self.expert.action_decoder,
                           self.expert.model.norm_out, self.expert.model.proj_out_1,
                           self.expert.model.proj_out_2, self.expert.vlln,
                           self.expert.vl_self_attention):
                module.train(mode)
        return self

    def coordinates(self, code):
        digits = (code.reshape(-1, 1).long() // self.strides) % self.levels
        return (digits.float() - (self.levels - 1) / 2) / ((self.levels - 1) / 2).clamp_min(1)

    def prompts(self, code, uv):
        # Deliberately NO proprio in the GR00T VLM prefix.
        coordinates = self.coordinates(code).detach().cpu().tolist()
        if self.aligned:
            if not bool(torch.isfinite(uv).all()):
                raise ValueError("GR00T VLM UV conditions must be finite")
            goals = ((uv.detach().float() + 1) * (255 / 2)).round().long().cpu().tolist()
            return [f"Task: Skill: {' '.join(format(float(x), '.6g') for x in z)}; "
                    f"Gripper goal in top-view image: {u} {v}, ;\nAction: "
                    for z, (u, v) in zip(coordinates, goals, strict=True)]
        if getattr(self.config, "groot_vsa_adapter_revision", "memorynorm_crop_uv256_v2") == "memorynorm_crop_uv256_v2":
            if not bool(torch.isfinite(uv).all()):
                raise ValueError("GR00T VLM UV conditions must be finite")
            # Match pi0.5's exact text quantization, after the same camera crop
            # used by this observation. Expert AdaLN still receives float UV.
            goals = ((uv.detach().float().clamp(-1, 1) + 1) * (255 / 2)).round().long().cpu().tolist()
            return [f"Skill: {' '.join(f'{x:.6f}' for x in z)}; Gripper goal in top-view image: {u} {v};"
                    for z, (u, v) in zip(coordinates, goals, strict=True)]
        # Historical checkpoints must retain the text they were trained on.
        return [f"Skill: {' '.join(f'{x:.6f}' for x in z)}; Gripper goal in top-view image: {u:.6f} {v:.6f};"
                for z, (u, v) in zip(coordinates, uv.detach().cpu().tolist(), strict=True)]

    def _observation_features(self, images, code, uv):
        if self.aligned:
            from .images import native_crop_cameras
            cropped, scales, biases = native_crop_cameras(images, self.training, self.image_processing)
            cache = CameraMemory(cropped, [torch.zeros_like(x) for x in scales], scales, biases,
                                 [tuple(x.shape[-2:]) for x in images])
        else:
            cache = crop_cameras(images, self.training)
        uv = cache.uv(uv)
        if self.aligned:
            uv = uv.clamp(-1, 1)
        layers, valid, image, cameras = self.encode_native(cache.images, self.prompts(code, uv))
        return cache, uv, layers, valid, image, cameras

    def _termination_readout(self, layers, valid, state):
        if self.vlm_termination_bottleneck is None:
            return None
        start_kwargs = ({"start_state": self._termination_start_state}
                        if getattr(self.config, "vlm_termination_start_proprio", False) else {})
        return self.vlm_termination_bottleneck(layers, valid, state, **start_kwargs)

    @custom_compute
    def observe_termination(self, images, code, uv, state):
        """Read the same VLM/termination head without unused action or aux branches."""
        _, _, layers, valid, _, _ = self._observation_features(images, code, uv)
        logits = self._termination_readout(layers, valid, state)
        self._aux = self._camera_memory = self._term_logits = None
        return logits

    @custom_compute
    def observe(self, images, code, uv, state=None):
        cache, uv, layers, valid, image, cameras = self._observation_features(images, code, uv)
        action_layers = [self.bottleneck_memory_norm(layer.float()) for layer in layers]
        banks, queries = [], []
        for bottle in self.bottlenecks:
            query, memory = bottle(action_layers, valid, image, cameras)
            queries.append(query)
            # Retain GR00T's learned VL norm and VL self-attention frontend.
            from transformers.feature_extraction_utils import BatchFeature
            banks.append(self.process_native_memory(BatchFeature({"backbone_features": memory.to(layers[-1].dtype)})))
        patch_features = [layers[-1][mask].reshape(layers[-1].shape[0], -1, layers[-1].shape[-1]).float() for mask in cameras]
        self._aux = [(self.patch_heads[i][0](query[:, :1], patch_features[0]),
                      self.patch_heads[i][1](query[:, 1:2], patch_features[1]), self.xyz_heads[i](query[:, 2]))
                     for i, query in enumerate(queries)]
        self._camera_memory = cache
        capture = getattr(self, "_video_aux_capture", None)
        if capture is not None and not self.training:
            # Export the actual action forward's heads. The shared pi0.5
            # capture hooks have different names and never observe these heads.
            from lerobot.policies.skill_expert.bottleneck_video import _patch_box
            for name, (top, wrist, xyz) in zip(("lower", "upper"), self._aux, strict=True):
                values = {"xyz_normalized": xyz.detach().float().cpu().numpy()}
                for camera, logits in enumerate((top, wrist)):
                    box = _patch_box(logits.detach().float())
                    if box is not None:
                        points = torch.as_tensor(box, device=cache.offsets[camera].device).reshape(len(box), 2, 2)
                        field = "top_patch_box_uv" if camera == 0 else "wrist_patch_box_uv"
                        values[field] = cache.inverse_uv(points, camera).cpu().numpy().reshape(box.shape)
                capture["outputs"][name] = values
        if self.vlm_termination_bottleneck is not None:
            self._term_logits = self._termination_readout(layers, valid, state)
        return banks, uv

    @native_compute
    def encode_native(self, images, prompts):
        return self.vlm.encode(images, prompts)

    @native_compute
    def process_native_memory(self, memory):
        return self.expert.process_backbone_output(memory).backbone_features

    @native_compute
    def _run(self, hidden, time, code, uv, banks, *, planner=False):
        dit = self.expert.model
        temb = dit.timestep_encoder(time)
        with fp32_region(self, uv.device):
            uv_condition = self.uv_projection(uv.float()).to(temb.dtype)
            skill = self.skill_projection(self.coordinates(code)).to(hidden.dtype)
        early = temb + uv_condition
        limit = self.split if planner else self.depth
        selection = getattr(self.config,
                            "skill_planner_checkpointing" if planner else "action_expert_checkpointing", None)
        selected = checkpoint_indices(self.config.gradient_checkpointing if selection is None else selection, limit)
        for index, block in enumerate(dit.transformer_blocks[:limit]):
            first, cross = index < self.split, index % 2 == 0
            memory = banks[0 if first else 1]
            mask = torch.ones(memory.shape[:2], device=memory.device, dtype=torch.bool)
            if cross and self.config.skillvla_backbone == "groot_seperate":
                # Keep native text / image alternation: non-image first.
                mask[:, :50 if index % 4 == 0 else 0] = False
                if index % 4 != 0:
                    mask[:, 50:] = False
            condition = early if first else temb
            ffn_uv = self.uv_ffn_modulators[index] if first and self.uv_ffn_modulators is not None else None
            bridge = self.bottleneck_bridges[0 if first else 1] if cross and self.bottleneck_bridges is not None else None
            bridge_slot = (index % self.split) // 2
            def run(x, c, s, m, keep, u, *, layer=block, use_cross=cross,
                    inject=first and not cross, uv_affine=ffn_uv,
                    gated_bridge=bridge, slot=bridge_slot):
                norm = layer.norm1(x, c)
                if layer.pos_embed is not None:
                    norm = layer.pos_embed(norm)
                if inject:
                    # State token stays native; only action/fullskill tokens receive skill broadcast.
                    norm = torch.cat((norm[:, :1], norm[:, 1:] + s[:, None]), dim=1)
                update = (gated_bridge(norm, m, keep, slot) if gated_bridge is not None else
                          layer.attn1(norm, encoder_hidden_states=m if use_cross else None,
                                      attention_mask=keep if use_cross else None))
                if layer.final_dropout is not None:
                    update = layer.final_dropout(update)
                x = x + update
                normalized = layer.norm3(x)
                if uv_affine is not None:
                    with fp32_region(self, u.device):
                        scale, shift = uv_affine(F.silu(u.float())).to(normalized.dtype).chunk(2, dim=-1)
                    if self.aligned:
                        normalized = normalized * (1 + scale[:, None]) + shift[:, None]
                    else:
                        actions = normalized[:, 1:] * (1 + scale[:, None]) + shift[:, None]
                        normalized = torch.cat((normalized[:, :1], actions), dim=1)
                return x + layer.ff(normalized)
            args = (hidden, condition, skill, memory, mask, uv_condition)
            hidden = checkpoint(run, *args, use_reentrant=False, preserve_rng_state=True) if index in selected and self.training else run(*args)
        if planner:
            with fp32_region(self, hidden.device):
                return self.plan_head(hidden[:, 1:].float())
        shift, scale = dit.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        return dit.proj_out_2(dit.norm_out(hidden) * (1 + scale[:, None]) + shift[:, None])

    @native_compute
    def state_token(self, state):
        batch = state.shape[0]
        state = F.pad(state, (0, self.native_config.max_state_dim - state.shape[-1]))
        ids = torch.full((batch,), 2, dtype=torch.long, device=state.device)  # native libero_sim
        encoded = self.expert.state_encoder(state[:, None].to(next(self.expert.parameters()).dtype), ids)
        if self.training and self.expert.state_dropout_prob > 0:
            encoded = encoded * (torch.rand(batch, 1, 1, device=encoded.device) >= self.expert.state_dropout_prob)
        return encoded, ids

    @native_compute
    def velocity(self, actions, state_token, ids, time, code, uv, banks):
        if self.aligned and actions.shape[-1] != self.native_config.max_action_dim:
            raise ValueError("GR00T action diffusion requires the complete native padded action space")
        padded = F.pad(actions, (0, self.native_config.max_action_dim - actions.shape[-1]))
        tokens = self.expert.action_encoder(padded.to(state_token.dtype), time, ids)
        if self.native_config.add_pos_embed:
            tokens = tokens + self.expert.position_embedding(torch.arange(tokens.shape[1], device=tokens.device))[None]
        output = self._run(torch.cat((state_token, tokens), 1), time, code, uv, banks)
        return self.expert.action_decoder(output, ids)[:, 1:, :actions.shape[-1]].float()

    @native_compute
    def plan_velocity(self, plan, state_token, time, code, uv, banks):
        """One trajectory flow used by both training and diagnostic sampling.

        Native DiT blocks have no temporal positions of their own. As for
        action tokens, add the pretrained slot embedding before the blocks so
        the first and last B-spline controls are distinguishable. The native
        proprio token stays untouched, and FT freezes these embeddings with
        the rest of the expert.
        """
        with fp32_region(self, plan.device):
            tokens = self.plan_input(plan.float()).to(state_token.dtype)
        if getattr(self.config, "groot_fullskill_position_encoding", "native_v1") == "native_v1":
            positions = torch.arange(tokens.shape[1], device=tokens.device)
            tokens = tokens + self.expert.position_embedding(positions)[None]
        return self._run(torch.cat((state_token, tokens), 1), time, code, uv, banks, planner=True)

    def flow_loss(self, target, state_token, ids, code, uv, banks, *, planner=False, return_time=False):
        _, flow = native_modules()
        actual_dim = target.shape[-1]
        if self.aligned and not planner:
            target = F.pad(target.float(), (0, self.native_config.max_action_dim - actual_dim))
        noise = torch.randn_like(target)
        time = self.expert.sample_time(target.shape[0], device=target.device, dtype=target.dtype)
        noisy, velocity, model_time = flow.make_flow_matching_inputs(target, noise, time, convention=flow.FlowConvention.NOISE_AT_ZERO)
        buckets = (model_time * self.native_config.num_timestep_buckets).long()
        if planner:
            pred = self.plan_velocity(noisy, state_token, buckets, code, uv, banks)
        else:
            pred = self.velocity(noisy, state_token, ids, buckets, code, uv, banks)
        error = (pred.float() - velocity.float()).square()[..., :actual_dim]
        return (error, model_time.detach()) if return_time else error

    def take_vlm_termination_outputs(self):
        result = self._term_logits, self._camera_memory
        self._term_logits = None
        return result

    @custom_compute
    def vlm_termination_from_image_tokens(self, memory, state, code, goal, *, start_state=None):
        uv = memory.uv(goal[:, :2])
        if self.aligned:
            uv = uv.clamp(-1, 1)
        with torch.no_grad():
            layers, valid, _, _ = self.encode_native(memory.images, self.prompts(code, uv))
        start_kwargs = {"start_state": start_state} if getattr(self.config, "vlm_termination_start_proprio", False) else {}
        return self.vlm_termination_bottleneck(layers, valid, state, **start_kwargs)

    def set_training_step(self, step):
        self._step = step
