# models/drought_mamba.py

"""
DroughtMamba — spatiotemporal drought forecasting backbone.

Information flow (full design):
  Step 1+2  [DONE]
    feat_proj  : 31→32 at full (129,135), 3×3 DW-sep + GroupNorm + GELU + SE
    temporal   : (B×H×W, T=6, 32) per-pixel Mamba — zero spatial mixing
    → temporal_out: (B, 32, H, W)

  Step 3  [DONE]
    local_refine: 32→32, 3×3 DW-sep + residual
    → spatial_local: (B, 32, H, W)

  Step 4  [DONE]
    patch_transformer: max+mean pool 3×3 → (B, 1935, 64) → 1-layer Transformer
                       → bilinear upsample 3× → (B, 64, H, W)
    → h_patch: (B, 64, H, W)

  Step 5  [THIS COMMIT]
    pixel_proj  : spatial_local 32→64 (1×1 conv) = h_pixel
    fusion      : h = h_pixel + h_patch           (B, 64, H, W)
    persistence : x[:,13:17,-1] (4ch: one-hot+SMP) → 1×1+GN+GELU → 32ch
    fuse_conv   : cat(h, persist) 96→32, 3×3 + GN + GELU
    head        : 32→3 (1×1, raw logits)
    → logits: (B, 3, H, W)

Key design decisions vs v1 (mamba_drought_net.py):
  - NO stride-2 encoder downsampling before temporal
    Reason: downsampling before temporal dilutes SEV hotspots (1 SEV pixel in
    a 2×2 neighbourhood gets averaged with 3 ND pixels → weakened signal).
    Full-res temporal: each of 17,415 pixels processes its own T=6 sequence.

  - dw_kernel=3 hardcoded (not from cfg.feat_dw_kernel which is 1)
    Reason: Stage 1 ablation confirmed 3×3 > 1×1 for recall_sev (0.277 vs
    0.266). cfg.feat_dw_kernel was set to 1 for the ablation run and
    never reverted. v2 explicitly uses 3.

  - expand=1 for temporal Mamba
    Reason: T=6 is short. d_inner = 32×1 = 32 is sufficient. expand=2 would
    double memory (64 inner dim for 6-step sequences) with no quality gain.

  - TemporalMambaBlock reused unchanged
    Reason: it already handles arbitrary H,W (uses input shape, not hardcoded).
    At full res: (B×129×135, T=6, 32) = 139,320×B sequences vs 4,420×B before.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from models.encoder import DepthwiseSeparableBlock
from models.dw_temporal import DepthwiseTemporalStem
from models.mamba_block import (TemporalMambaBlock, BiTemporalMambaBlock,
                                SpatialMambaLayer,
                                AxialSpatialMamba, _MAMBA_AVAILABLE)
from config import CRISPConfig


class PatchTransformer(nn.Module):
    """
    Patch-based spatial Transformer.

    Input : (B, 32, H=129, W=135)
    Output: (B, 64, H=129, W=135)

    Pipeline:
      1. max_pool(3×3, stride=3) → (B, 32, 43, 45)  — preserves SEV hotspot
         avg_pool(3×3, stride=3) → (B, 32, 43, 45)  — preserves neighbourhood
         cat → (B, 64, 43, 45)
      2. flatten → tokens (B, 1935, 64)
      3. 1-layer Transformer (pre-norm, 2 heads, FFN 64→128→64)
      4. reshape (B, 64, 43, 45) → bilinear upsample 3× → (B, 64, 129, 135)

    Design notes:
      - No positional encoding: lat/lon sinusoidal channels (ch 27-30) have
        been processed through feat_proj → temporal → local_refine, so
        spatial_local already encodes position implicitly. Learned PE
        (1935×64=123K params) would overfit on 342 training samples.
      - pre-norm (norm_first=True): more stable than post-norm for small
        models and small datasets (Xiong et al. 2020).
      - Patch size 3×3: exact divisor of (129,135) — no padding artefacts.
        max+mean pooling: max captures the 1 SEV pixel in a 9-cell patch
        that mean-only would dilute by 9×.
    """

    def __init__(self, d_in: int = 32, d_model: int = 64,
                 nhead: int = 2, dropout: float = 0.1):
        super().__init__()
        # d_in × 2 (max+mean cat) must equal d_model
        assert d_in * 2 == d_model, \
            f"d_in×2 ({d_in*2}) must equal d_model ({d_model})"

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,   # 64→128→64
                dropout=dropout,
                batch_first=True,
                norm_first=True,               # pre-norm: stable for small datasets
            ),
            num_layers=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 32, H, W) → (B, 64, H, W)"""
        B, C, H, W = x.shape

        # 3×3 pooling with stride=3 — exact for H=129, W=135
        x_max  = F.max_pool2d(x, kernel_size=3, stride=3)    # (B, 32, 43, 45)
        x_mean = F.avg_pool2d(x, kernel_size=3, stride=3)    # (B, 32, 43, 45)

        Hp, Wp = x_max.shape[2], x_max.shape[3]              # 43, 45

        # Concatenate channels → token sequence
        tokens = torch.cat([x_max, x_mean], dim=1)           # (B, 64, 43, 45)
        tokens = tokens.flatten(2).transpose(1, 2)            # (B, 1935, 64)

        # Transformer
        tokens = self.transformer(tokens)                     # (B, 1935, 64)

        # Reshape and upsample back to original resolution
        out = tokens.transpose(1, 2).reshape(B, -1, Hp, Wp)  # (B, 64, 43, 45)
        out = F.interpolate(out, scale_factor=3,
                            mode="bilinear", align_corners=False)  # (B, 64, 129, 135)

        assert out.shape == (B, tokens.shape[2], H, W), \
            f"Upsample shape error: {out.shape}"
        return out


class DroughtMamba(nn.Module):
    """
    DroughtMamba — complete architecture (Steps 1-5).

    forward(x) → {"logits": (B, 3, H, W)}
    """

    def __init__(self, cfg: CRISPConfig):
        super().__init__()
        self.cfg = cfg

        # ── Step 1: per-timestep feature extraction at full resolution ────────
        # Reuses DepthwiseSeparableBlock (DW-sep + GroupNorm + GELU + SE).
        # stride=1: full resolution preserved — NO downsampling.
        # dw_kernel=3: hardcoded; Stage 1 confirmed 3×3 > 1×1 for recall_sev.
        self.feat_proj = DepthwiseSeparableBlock(
            in_ch=cfg.in_channels,   # 31
            out_ch=cfg.feat_channels,     # 32
            stride=1,
            groups_norm=cfg.norm_groups,    # 8  (GroupNorm(8, 32) = 4ch/group)
            dropout=0.1,
            se_reduction=4,
            dw_kernel=cfg.feat_dw_kernel,  # EXP-04: 3 (default) vs 1 ablation
        )

        # Per-feature temporal stem (dw_temporal lever): processes each raw
        # feature's own velocity BEFORE feat_proj mixes channels. Default off.
        self.dw_temporal = (DepthwiseTemporalStem(cfg.in_channels)
                            if getattr(cfg, "dw_temporal", False) else None)

        self.persist_branch = cfg.persist_branch  # EXP-01 ablation flag

        # ── Step 2: per-pixel temporal Mamba at full resolution ───────────────
        # expand=1: d_inner = 32×1 = 32. T=6 is short; no benefit from expand=2.
        # dropout=0.15: MambaTS recommendation for ~300 training samples.
        # BiTemporalMambaBlock used when mamba_layers>1 or bidirectional_temporal=True.
        _use_bidir = getattr(cfg, "bidirectional_temporal", False)
        _n_layers  = getattr(cfg, "mamba_layers", 1)
        _temporal_block_cls = BiTemporalMambaBlock if (_use_bidir or _n_layers > 1) else TemporalMambaBlock
        _bidir_kwargs = dict(n_layers=_n_layers, bidirectional=_use_bidir) if _temporal_block_cls is BiTemporalMambaBlock else {}

        self.temporal_mamba = _temporal_block_cls(
            d_model=cfg.feat_channels,    # 32
            d_state=cfg.mamba_d_state,     # 16
            d_conv=cfg.mamba_d_conv,       # 4
            expand=1,
            dropout=0.15,
            **_bidir_kwargs,
        )

        # ── v3: two-stream temporal Mamba ────────────────────────────────────
        self.dual_stream = cfg.dual_stream
        if cfg.dual_stream:
            self.temporal_mamba_recent = _temporal_block_cls(
                d_model=cfg.feat_channels,
                d_state=cfg.mamba_d_state,
                d_conv=cfg.mamba_d_conv,
                expand=1,
                dropout=0.15,
                **_bidir_kwargs,
            )
            # Kalman fusion weight: eps = exp(log_eps), init=1.0 (equal streams)
            self.log_eps = nn.Parameter(torch.zeros(1))

        # ── v3: bidirectional Hilbert spatial Mamba ───────────────────────────
        self.spatial_mamba = cfg.spatial_mamba
        if cfg.spatial_mamba:
            if not _MAMBA_AVAILABLE:
                raise ImportError("mamba_ssm is required for spatial_mamba=True")
            self.spatial_mamba = SpatialMambaLayer(
                d_model=cfg.feat_channels,  # 32
                Hp=cfg.spatial_h,            # 129
                Wp=cfg.spatial_w,            # 135
                d_state=cfg.mamba_d_state,   # 16
                d_conv=cfg.mamba_d_conv,     # 4
                expand=2,
                dropout=0.1,
            )

        # ── Step 4: patch spatial Transformer (optional — ablation flag) ─────
        self.patch_spatial = cfg.patch_spatial
        if cfg.patch_spatial:
            self.patch_transformer = PatchTransformer(
                d_in=cfg.feat_channels,   # 32
                d_model=cfg.fuse_channels,# 64 (= 32×2)
                nhead=2,
                dropout=0.1,
            )

        # ── Step 3: local spatial refinement AFTER temporal ───────────────────
        # 3×3 DW-sep extracts local spatial patterns from the temporal summary.
        # Applied AFTER each pixel has integrated its T=6 history — correct order.
        # in_ch=out_ch=32 enables residual: spatial_local = temporal_out + refine(temporal_out)
        # Residual ensures random-init weights cannot corrupt the temporal signal
        # early in training.
        self.local_refine = DepthwiseSeparableBlock(
            in_ch=cfg.feat_channels,      # 32
            out_ch=cfg.feat_channels,     # 32
            stride=1,
            groups_norm=cfg.norm_groups,    # 8
            dropout=0.1,
            se_reduction=4,
            dw_kernel=3,
        )

        # ── Step 5: hierarchical fusion + output head ─────────────────────────
        # pixel_proj: 1×1 conv lifts spatial_local 32→64 to match h_patch dims.
        # No bias: GroupNorm downstream absorbs any constant offset.
        self.pixel_proj = nn.Conv2d(
            cfg.feat_channels, cfg.fuse_channels, kernel_size=1, bias=False
        )

        # persist_proj: last-timestep drought state (ch 13-16: one-hot×3 + SMP)
        # → 32ch. 4 channels hard-wired; not augmented at train time.
        # GroupNorm(8, 32) = 4 ch/group — matches rest of network.
        self.persist_proj = nn.Sequential(
            nn.Conv2d(4, cfg.feat_channels, kernel_size=1, bias=False),
            nn.GroupNorm(cfg.norm_groups, cfg.feat_channels),
            nn.GELU(),
        )

        # fuse_conv: merges h (64ch) + persist (32ch) → 32ch.
        # 3×3 conv gathers local context across the concatenated feature map.
        # Dropout2d(0.1): drops entire feature maps (spatial regularisation for
        # small dataset). Applied before head to prevent over-reliance on any
        # single fused channel.
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(
                cfg.fuse_channels + cfg.feat_channels,   # 64 + 32 = 96
                cfg.feat_channels,                         # 32
                kernel_size=3, padding=1, bias=False,
            ),
            nn.GroupNorm(cfg.norm_groups, cfg.feat_channels),
            nn.GELU(),
            nn.Dropout2d(0.1),
        )

        # head: 1×1 projection to raw logits (no activation).
        # Softmax / temperature scaling applied externally.
        self.head = nn.Conv2d(cfg.feat_channels, cfg.n_classes, kernel_size=1)

        # cascade_head: used when cascade_input (previous lead's softmax) is provided.
        # Concatenates h_fused (32ch) + cascade_input (3ch) → 35ch → 3 logits.
        # Randomly initialised; backbone is warm-started from previous lead's checkpoint.
        self.cascade_head = nn.Conv2d(
            cfg.feat_channels + cfg.n_classes,  # 32 + 3 = 35
            cfg.n_classes,                       # 3
            kernel_size=1,
        )

        # ── STX Fix 1: pre-temporal spatial context ───────────────────────────
        # Applied at each timestep BEFORE temporal Mamba. Encodes each pixel's
        # neighbourhood so the Mamba can learn cross-pixel temporal patterns
        # (e.g. drought propagating from A to B over months).
        # pw.weight zero-initialised → block is a no-op at training start;
        # residual preserves existing pathway while the block learns.
        if getattr(cfg, "pre_temporal_spatial", False):
            self._pre_spatial = DepthwiseSeparableBlock(
                in_ch=cfg.feat_channels, out_ch=cfg.feat_channels,
                stride=1, groups_norm=cfg.norm_groups,
                dropout=0.05, se_reduction=4, dw_kernel=3,
            )
            nn.init.zeros_(self._pre_spatial.pw.weight)
        else:
            self._pre_spatial = None

        # ── Pre-Spatial Mamba: full spatial scan at each timestep before temporal ──
        # The temporal Mamba flattens H×W into the batch dim → pixels process their
        # time-series in isolation. Applying a bidirectional Hilbert spatial Mamba
        # at each timestep gives each pixel global spatial context BEFORE temporal
        # processing — so the Mamba learns "given this global spatial pattern at t,
        # what temporal evolution follows?" rather than per-pixel trends in isolation.
        # SpatialMambaLayer has internal residual so it starts near-identity.
        if getattr(cfg, "pre_spatial_mamba", False):
            if not _MAMBA_AVAILABLE:
                raise ImportError("mamba_ssm is required for pre_spatial_mamba=True")
            self._pre_spatial_mamba = SpatialMambaLayer(
                d_model=cfg.feat_channels,
                Hp=cfg.spatial_h,
                Wp=cfg.spatial_w,
                d_state=cfg.mamba_d_state,
                d_conv=cfg.mamba_d_conv,
                expand=2,
                dropout=0.1,
            )
        else:
            self._pre_spatial_mamba = None

        # ── STS Mamba: Spatial-Temporal-Spatial full pipeline ────────────────
        # AxialSpatialMamba pre-temporal: 4-direction axial scan (row fwd/bwd +
        # col fwd/bwd) applied to each timestep's features BEFORE temporal Mamba.
        # Each pixel gets context from its entire row AND column → temporal Mamba
        # processes spatially-aware features and can learn cross-pixel evolution.
        #
        # AxialSpatialMamba post-temporal: same scan applied AFTER temporal Mamba
        # to refine the temporal summary with spatial correlations.
        #
        # Both are zero-initialized (init_zero=True) → exact no-op at training
        # start; spatial context is learned progressively.
        if getattr(cfg, "sts_mamba", False):
            if not _MAMBA_AVAILABLE:
                raise ImportError("mamba_ssm is required for sts_mamba=True")
            self._sts_pre = AxialSpatialMamba(
                d_model=cfg.feat_channels,
                d_state=cfg.mamba_d_state,
                d_conv=cfg.mamba_d_conv,
                expand=2, dropout=0.1, init_zero=True,
            )
            self._sts_post = AxialSpatialMamba(
                d_model=cfg.feat_channels,
                d_state=cfg.mamba_d_state,
                d_conv=cfg.mamba_d_conv,
                expand=2, dropout=0.1, init_zero=True,
            )
        else:
            self._sts_pre  = None
            self._sts_post = None

        # ── STX Fix 2: learned persist scale ─────────────────────────────────
        # Single scalar gates persist_proj contribution to fuse_conv.
        # Init=1.0 (full persistence). L1 models converge toward 1.0; L2/L3
        # models learn a lower value, forcing meteorological pathway to engage.
        if getattr(cfg, "learned_persist_scale", False):
            self.persist_scale = nn.Parameter(torch.ones(1))
        else:
            self.persist_scale = None

    def _shared_forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Shared backbone: feature extraction → temporal Mamba → spatial
        refinement → fusion.  Returns h_fused (B, 32, H, W).

        Called by forward() and by V4MultiTaskNet to share weights across
        the 3 lead-conditioned heads.
        """
        B, C, T, H, W = x.shape
        assert C == self.cfg.in_channels, \
            f"Expected {self.cfg.in_channels} channels, got {C}"
        assert (H, W) == (self.cfg.spatial_h, self.cfg.spatial_w), \
            f"Expected ({self.cfg.spatial_h},{self.cfg.spatial_w}), got ({H},{W})"

        # dw_temporal lever: per-feature temporal enrichment before channel mixing.
        if self.dw_temporal is not None:
            x = self.dw_temporal(x)                 # (B, C, T, H, W), shape preserved

        # Step 1: shared feature extraction per timestep (full resolution)
        encoded = []
        for t in range(T):
            encoded.append(self.feat_proj(x[:, :, t, :, :]))   # (B, 32, H, W)

        # Pre-temporal spatial exchange — at most ONE of these runs (elif chain).
        # All three give each pixel spatial context before temporal Mamba, but at
        # different scales: STX-1 = 3×3 local, PSM = Hilbert global, STS = axial 2D.
        if self._sts_pre is not None:
            # STS: 4-direction axial scan (full row + column), best 2D coverage.
            encoded = [self._sts_pre(h) for h in encoded]
        elif self._pre_spatial_mamba is not None:
            # Hilbert bidirectional global scan.
            encoded = [self._pre_spatial_mamba(h) for h in encoded]
        elif self._pre_spatial is not None:
            # STX Fix 1: 3×3 DW-sep local neighbourhood.
            encoded = [h + self._pre_spatial(h) for h in encoded]

        # Step 2: per-pixel temporal Mamba (single-stream or two-stream)
        if self.dual_stream:
            z_long,   _ = self.temporal_mamba(encoded)          # all T=6 → H_l
            z_recent, _ = self.temporal_mamba_recent(encoded[-3:])  # last 3 → H_r
            eps = torch.exp(self.log_eps)
            z_attn = (z_recent + eps * z_long) / (1 + eps)     # Kalman fusion
        else:
            z_attn, _ = self.temporal_mamba(encoded)            # (B, 32, H, W)

        # Step 3: local spatial refinement with residual
        spatial_local = z_attn + self.local_refine(z_attn)     # (B, 32, H, W)

        # STS post: 4-direction axial scan on temporal summary (refines spatial patterns).
        if self._sts_post is not None:
            spatial_local = self._sts_post(spatial_local)       # (B, 32, H, W)

        # v3 optional: bidirectional Hilbert spatial Mamba (applied after local_refine)
        if self.spatial_mamba:
            spatial_local = self.spatial_mamba(spatial_local)   # (B, 32, H, W)

        # Step 4: patch spatial Transformer (skipped when patch_spatial=False)
        h_pixel = self.pixel_proj(spatial_local)               # (B, 64, H, W)
        if self.patch_spatial:
            h_patch = self.patch_transformer(spatial_local)    # (B, 64, H, W)
            h = h_pixel + h_patch                              # (B, 64, H, W)
        else:
            h = h_pixel                                        # (B, 64, H, W)

        # Persistence: last-timestep ch 13-16 (one-hot×3 + SMP)
        # EXP-01: zeroing persist tests whether the encoder has real predictive signal
        #   or just memorises the persist branch for lead=1.
        if self.persist_branch:
            persist = self.persist_proj(x[:, 13:17, -1, :, :])  # (B, 32, H, W)
            # STX Fix 2: learned gate — each per-lead model finds its own optimal
            # weighting. L1→scale≈1.0; L2/L3→lower, forcing meteorological pathway.
            if self.persist_scale is not None:
                persist = persist * torch.clamp(self.persist_scale, min=0.0)
        else:
            persist = torch.zeros(x.shape[0], 32, x.shape[-2], x.shape[-1],
                                  device=x.device, dtype=x.dtype)

        # Fuse: cat h (64) + persist (32) → 96ch → 32ch via 3×3 conv
        h_fused = self.fuse_conv(torch.cat([h, persist], dim=1))  # (B, 32, H, W)
        return h_fused

    def forward(
        self,
        x: torch.Tensor,
        cascade_input: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """
        x             : (B, 31, T=6, H=129, W=135)
        cascade_input : (B, 3, H, W) raw softmax from previous lead, or None (lead=1)

        Returns:
          "logits": (B, 3, H, W) — raw class logits (no activation)
        """
        h_fused = self._shared_forward(x)                     # (B, 32, H, W)
        if cascade_input is not None:
            h = torch.cat([h_fused, cascade_input], dim=1)    # (B, 35, H, W)
            logits = self.cascade_head(h)
        else:
            logits = self.head(h_fused)
        return {"logits": logits}


# ── Physics-fusion variant ──────────────────────────────────────────────────────

class DroughtMambaPhysicsFusion(DroughtMamba):
    """
    DroughtMamba + physics-feature injection at the post-Mamba fusion point.

    The dataset (PhysicsDroughtDataset) returns x with shape
    (B, 49, T, H, W) where channels 0:31 are the standard spatial/TC channels
    and channels 31:49 are 18 physics-engineered scalars (constant across
    all spatial positions and all timesteps).

    This model:
      1. Passes only x[:, :31] through the standard DroughtMamba backbone
         to produce h_fused (B, 32, H, W)
      2. Extracts x_phys = x[:, 31:, 0, 0, 0]  (B, 18) — any spatial position works
      3. Projects: phys_emb = phys_proj(x_phys)  (B, 32)
      4. Adds as a broadcast residual: h_fused += phys_emb[:, :, None, None]
      5. Runs the standard head

    Rationale: injecting at the fusion point avoids contaminating the temporal
    Mamba's per-timestep spatial features with constant-valued channels,
    which caused the broadcast-channel approach (train_physics.py) to fail.
    """

    N_PHYS = 18   # must match PhysicsDroughtDataset.N_PHYSICS

    def __init__(self, cfg: "CRISPConfig"):
        # Build backbone with only the 31 base channels
        import copy
        base_cfg = copy.copy(cfg)
        base_cfg.in_channels = 31
        super().__init__(base_cfg)

        d = cfg.feat_channels   # 32
        self.phys_proj = nn.Sequential(
            nn.Linear(self.N_PHYS, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x : (B, 49, T, H, W) — first 31 spatial, last 18 physics scalars
        """
        x_spatial = x[:, :31]                              # (B, 31, T, H, W)
        x_phys    = x[:, 31:, 0, 0, 0]                    # (B, 18) constant channels

        h_fused  = self._shared_forward(x_spatial)         # (B, 32, H, W)
        phys_emb = self.phys_proj(x_phys)                  # (B, 32)
        h_fused  = h_fused + phys_emb[:, :, None, None]   # broadcast residual

        return {"logits": self.head(h_fused)}


# ── Smoke test ─────────────────────────────────────────────────────────────────

def _smoke_test():
    """
    Verify Steps 1+2+3+4+5:
      1. logits shape: (B, 3, H, W)
      2. Gradients flow from logits back through head → fuse_conv → Transformer → feat_proj
      3. persist_proj receives ch 13-16 of last timestep correctly
      4. VRAM at B=2 and B=8
    """
    import gc

    cfg = CRISPConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = DroughtMamba(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters (Steps 1-5): {n_params:,}")

    for B in [2, 8]:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()

        x = torch.randn(B, cfg.in_channels, cfg.seq_len,
                        cfg.spatial_h, cfg.spatial_w, device=device)
        # ch 13-16 should be in [0,1] range (one-hot + SMP); use realistic values
        x[:, 13:17, :, :, :] = torch.rand_like(x[:, 13:17, :, :, :])

        out = model(x)
        logits = out["logits"]

        # Shape check
        assert logits.shape == (B, cfg.n_classes, cfg.spatial_h, cfg.spatial_w), \
            f"logits shape error: {logits.shape}"

        # Gradient check — must flow from head back to feat_proj and Transformer
        loss = logits.mean()
        loss.backward()
        assert model.feat_proj.pw.weight.grad is not None, \
            "Gradient did not reach feat_proj"
        assert model.head.weight.grad is not None, \
            "Gradient did not reach head"
        assert model.persist_proj[0].weight.grad is not None, \
            "Gradient did not reach persist_proj"
        transformer_grad = next(
            model.patch_transformer.transformer.parameters()
        ).grad
        assert transformer_grad is not None, \
            "Gradient did not reach patch_transformer"

        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2
            print(f"B={B}  logits={tuple(logits.shape)}"
                  f"  grads_ok=True  peak_VRAM={peak_mb:.0f} MB")
        else:
            print(f"B={B}  logits={tuple(logits.shape)}  grads_ok=True  (CPU)")

        model.zero_grad()
        del x, out, logits, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    print("Steps 1-5 smoke test PASSED")


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _smoke_test()
