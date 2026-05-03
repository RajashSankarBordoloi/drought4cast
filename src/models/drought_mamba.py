"""
drought_mamba.py
DroughtMamba: Factorized Spatiotemporal Mamba for drought severity forecasting.

Architecture (temporal-first, per MAMBA_DESIGN.md §4.2 — resolved):
  Stage 1  Input Embedding
             · Feature projection: (C_s + C_tc) → d_model per pixel per timestep
             · Pixel identity embedding: compact (N × d_embed) + Linear → d_model
             · Geographic embedding: lat/lon → Linear(2, d_model) (fixed, no grad)
             · Calendar month embedding: Embedding(12, d_model) — learnable seasonal token
             · LayerNorm after sum (training stability)
  Stage 2  Two-stream Temporal Mamba (pixel-parallel, shared architecture)
             · Recent stream  S_r: last recent_steps months → TemporalMamba_r → last state
             · Long-term stream S_l: full seq_len months  → TemporalMamba_l → last state
             · Kalman precision-weighted fusion: H = (H_r + ε·H_l) / (1+ε),
               ε = exp(log_ε) — learnable, initialised to 1.0 (equal streams)
  Stage 3  Bidirectional Spatial Mamba (Hilbert-curve ordered)
             · Pre-computed Hilbert curve ordering of N=4949 valid pixels (buffer)
             · H_fwd = SpatialMamba_fwd(H_ordered)
             · H_bwd = SpatialMamba_bwd(flip(H_ordered)), then un-flipped
             · H_spatial = H_fwd + H_bwd
  Stage 4  Classification Head
             · LayerNorm → Dropout → Linear(d_spatial, 3)
             · Skip connection: pixel identity E_pix → Linear → class logits

Design references
-----------------
  · Temporal-first: S-Mamba (ICLR 2024) validates intra-series temporal then
    inter-series spatial ordering for multivariate spatial time series
  · Two-stream Kalman fusion: STG-Mamba (Li et al. 2024, arXiv:2403.12054)
  · Hilbert curve spatial ordering: VMamba (Liu et al. 2024) + original motivation
    that Hilbert curve preserves 2D locality better than raster for irregular domains
  · Pixel identity embedding: STAEformer (Liu et al. 2023, arXiv:2311.10460)
  · Compact embedding (N × d_embed + Linear) avoids overfitting at 348 training samples
  · Combined focal + ordinal loss recommended via config (Yang et al. 2023, Atmos. Res.)
  · Month-wise loss weighting (IceNet, Andersson et al. 2021, Nature Comms)

Uncertainty estimation
----------------------
  Call model.mc_predict(x_spat, x_tele, n_samples=50) for Monte Carlo Dropout UQ.
  Returns: mean probs, std probs, predictive entropy, aleatoric entropy, epistemic entropy
  (BALD criterion decomposition: I[y;θ|x] = H[ȳ] − E_θ[H[y|θ,x]])

Model signature: model(x_spat, x_tele) -> logits (B, N_pix, 3)
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

try:
    from mamba_ssm import Mamba
    _MAMBA_AVAILABLE = True
except ImportError:
    _MAMBA_AVAILABLE = False


def _check_mamba():
    if not _MAMBA_AVAILABLE:
        raise ImportError(
            "mamba-ssm is not installed or not importable.\n"
            "Install: pip install mamba-ssm  (requires Linux + CUDA >= 11.6)"
        )


# ── HILBERT CURVE ─────────────────────────────────────────────────────────────

def _xy2d(n: int, x: int, y: int) -> int:
    """
    Convert 2D grid position (x=row, y=col) to Hilbert curve index d in an n×n grid.
    n must be a power of 2. Classic recursive algorithm (Wikipedia).

    For our 129×135 India grid, use n=256 (next power of 2 ≥ 135).
    """
    d = 0
    s = n >> 1
    while s > 0:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        s >>= 1
    return d


def _compute_hilbert_order(
    rows: np.ndarray,
    cols: np.ndarray,
    n: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Hilbert curve ordering for N pixels given their (row, col) positions.

    Parameters
    ----------
    rows, cols : (N,) int arrays — pixel positions in the raster grid
    n          : Hilbert grid size; must be power of 2 and ≥ max(rows, cols)+1

    Returns
    -------
    order     : (N,) — indices into original pixel array, sorted by Hilbert d
    inv_order : (N,) — inverse permutation (restores original pixel order)
    """
    hilbert_d = np.array([_xy2d(n, int(r), int(c)) for r, c in zip(rows, cols)],
                         dtype=np.int64)
    order     = np.argsort(hilbert_d)
    inv_order = np.argsort(order)
    return order, inv_order


# ── MAMBA BLOCK ───────────────────────────────────────────────────────────────

class _MambaBlock(nn.Module):
    """
    Pre-norm residual Mamba block: out = x + Dropout(Mamba(LayerNorm(x))).
    Identical interface to pixel_mamba._MambaBlock — reused here.
    Input/output shape: (B, L, d_model) where L is sequence length.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int   = 16,
        d_conv:  int   = 4,
        expand:  int   = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        _check_mamba()
        self.norm  = nn.LayerNorm(d_model)
        self.mamba = Mamba(d_model=d_model, d_state=d_state,
                           d_conv=d_conv, expand=expand)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.mamba(self.norm(x)))


# ── DROUGHT MAMBA ─────────────────────────────────────────────────────────────

class DroughtMamba(nn.Module):
    """
    Factorized Spatiotemporal Mamba for 3-class drought severity forecasting.

    Parameters
    ----------
    n_spatial_ch : int   Spatial input channels (default 16 = 13 + 3 one-hot)
    n_telecon_ch : int   Teleconnection channels (default 10)
    n_classes    : int   Output classes (default 3: SEV/MOD/ND)
    d_model      : int   Temporal Mamba model dimension [HP to sweep]
    d_state      : int   Mamba SSM state size (default 16)
    d_conv       : int   Mamba depthwise conv kernel (default 4, standard)
    expand       : int   Mamba inner expansion factor (default 2, standard)
    d_spatial    : int   Spatial Mamba dimension [HP to sweep]
    d_embed      : int   Pixel identity embedding dimension (compact)
    dropout      : float Dropout probability [HP to sweep]
    recent_steps : int   Number of recent timesteps for short-term stream (default 3)
    mask_path    : str   Path to .npz file containing 'mask_refined' key (required)
    """

    def __init__(
        self,
        n_spatial_ch: int   = 16,
        n_telecon_ch: int   = 10,
        n_classes:    int   = 3,
        d_model:      int   = 128,
        d_state:      int   = 16,
        d_conv:       int   = 4,
        expand:       int   = 2,
        d_spatial:    int   = 64,
        d_embed:      int   = 16,
        dropout:      float = 0.2,
        recent_steps: int   = 3,
        mask_path:    str | None = None,
    ):
        super().__init__()
        _check_mamba()

        self.d_model      = d_model
        self.d_spatial    = d_spatial
        self.d_embed      = d_embed
        self.n_classes    = n_classes
        self.recent_steps = recent_steps
        self.d_in         = n_spatial_ch + n_telecon_ch  # = 26 by default

        # ── Load mask, derive pixel geometry ──────────────────────────────────
        if mask_path is None:
            raise ValueError(
                "mask_path is required for DroughtMamba "
                "(needed for Hilbert ordering and lat/lon embeddings)."
            )
        N, rows, cols, lats_px, lons_px = self._load_mask_and_geometry(mask_path)
        self.N_pix = N

        # Hilbert curve ordering — registered as buffers (persisted in state_dict)
        order, inv_order = _compute_hilbert_order(rows, cols, n=256)
        self.register_buffer("hilbert_order",
                             torch.from_numpy(order.astype(np.int64)))
        self.register_buffer("inv_hilbert_order",
                             torch.from_numpy(inv_order.astype(np.int64)))

        # Normalised lat/lon: shape (N, 2), range ≈ [-1, 1] — fixed buffer
        lat_norm = (lats_px - lats_px.mean()) / (lats_px.std() + 1e-6)
        lon_norm = (lons_px - lons_px.mean()) / (lons_px.std() + 1e-6)
        latlon   = np.stack([lat_norm, lon_norm], axis=-1).astype(np.float32)
        self.register_buffer("latlon", torch.from_numpy(latlon))  # (N, 2)

        # ── Stage 1: Input Embedding ──────────────────────────────────────────

        # Feature projection: concatenated spatial + telecon → d_model
        self.input_proj = nn.Linear(self.d_in, d_model)

        # Compact pixel identity: (N, d_embed) + Linear(d_embed, d_model)
        # Compact form avoids N × d_model = 633K params; instead N × d_embed = 79K
        self.E_pix_raw  = nn.Parameter(torch.zeros(N, d_embed))
        self.E_pix_proj = nn.Linear(d_embed, d_model, bias=False)
        nn.init.trunc_normal_(self.E_pix_raw, std=0.02)

        # Geographic embedding: lat/lon (N, 2) → d_model (learned projection)
        # Fixed latlon buffer, but the projection weights are learned
        self.latlon_proj = nn.Linear(2, d_model, bias=False)

        # Calendar month embedding: 12 learnable tokens of size d_model
        # Provides finer seasonal conditioning beyond the sin/cos in x_tele
        self.E_cal = nn.Embedding(12, d_model)
        nn.init.trunc_normal_(self.E_cal.weight, std=0.02)

        # LayerNorm after embedding combination
        self.emb_norm = nn.LayerNorm(d_model)

        # ── Stage 2: Two-stream Temporal Mamba ───────────────────────────────
        # Separate parameter sets: different stream lengths learn different dynamics
        self.temp_mamba_r = _MambaBlock(d_model, d_state, d_conv, expand, dropout)
        self.temp_mamba_l = _MambaBlock(d_model, d_state, d_conv, expand, dropout)

        # Kalman fusion weight ε: stored as log(ε) for positivity guarantee
        # exp(0) = 1.0 → equal initial weighting of both streams
        self.log_epsilon = nn.Parameter(torch.zeros(1))

        # ── Stage 3: Bidirectional Spatial Mamba ─────────────────────────────
        if d_spatial != d_model:
            self.to_spatial = nn.Linear(d_model, d_spatial)
        else:
            self.to_spatial = nn.Identity()

        self.spatial_mamba_fwd = _MambaBlock(d_spatial, d_state, d_conv, expand, dropout)
        self.spatial_mamba_bwd = _MambaBlock(d_spatial, d_state, d_conv, expand, dropout)

        # ── Stage 4: Classification Head ──────────────────────────────────────
        self.out_norm = nn.LayerNorm(d_spatial)
        self.out_drop = nn.Dropout(dropout)
        self.head     = nn.Linear(d_spatial, n_classes)

        # Skip connection: pixel identity → class logits
        # Gradient highway for the rare SEV class; each pixel carries a learned bias
        self.skip_proj = nn.Linear(d_embed, n_classes, bias=False)
        nn.init.zeros_(self.skip_proj.weight)  # start from zero (additive correction)

    # ── Mask & geometry loading ───────────────────────────────────────────────

    @staticmethod
    def _load_mask_and_geometry(
        mask_path: str,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load mask and extract pixel positions and lat/lon coordinates.

        Returns (N, rows, cols, lats_px, lons_px) where:
          N          : number of valid land pixels
          rows, cols : (N,) grid positions in the (H, W) raster
          lats_px    : (N,) actual latitudes in degrees
          lons_px    : (N,) actual longitudes in degrees
        """
        data     = np.load(mask_path)
        mask     = data["mask_refined"].astype(bool)   # (H, W)
        H, W     = mask.shape
        flat_idx = np.where(mask.flatten())[0]          # valid flat indices
        N        = len(flat_idx)
        rows     = flat_idx // W
        cols     = flat_idx % W

        # Actual coordinates — available in the preprocessed npz
        lats     = data["lats"]   # (H,) latitude array
        lons     = data["lons"]   # (W,) longitude array
        lats_px  = lats[rows].astype(np.float32)
        lons_px  = lons[cols].astype(np.float32)

        return N, rows, cols, lats_px, lons_px

    # ── Month index extraction ────────────────────────────────────────────────

    @staticmethod
    def _get_month_idx(x_tele: torch.Tensor) -> torch.Tensor:
        """
        Recover 0-indexed forecast month [0, 11] from x_tele sin/cos encoding.
        x_tele channels 6-7: sin(2π·m/12), cos(2π·m/12) for forecast month m.
        Returns: (B,) LongTensor with values in [0, 11].
        """
        sin_m = x_tele[:, 0, 6]
        cos_m = x_tele[:, 0, 7]
        angle = torch.atan2(sin_m, cos_m) % (2.0 * math.pi)
        month_float = angle * 12.0 / (2.0 * math.pi)
        month_idx   = (torch.round(month_float).long() - 1) % 12
        return month_idx

    # ── Forward pass ─────────────────────────────────────────────────────────

    def forward(
        self,
        x_spat: torch.Tensor,
        x_tele: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x_spat : (B, T, C_s, N)   spatial features for N valid land pixels
        x_tele : (B, T, C_tc)     teleconnection + cyclic month features

        Returns
        -------
        logits : (B, N, n_classes)
        """
        B, T, C_s, N = x_spat.shape
        assert N == self.N_pix, (
            f"DroughtMamba expects {self.N_pix} pixels, got {N}. "
            "Ensure mask_path matches the data."
        )

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 1: Input Embedding
        # ══════════════════════════════════════════════════════════════════════

        # Broadcast telecon across pixels and concat with spatial
        x_tc = x_tele.unsqueeze(-1).expand(-1, -1, -1, N)    # (B, T, C_tc, N)
        x_cat = torch.cat([x_spat, x_tc], dim=2)              # (B, T, d_in, N)

        # Reshape for pixel-parallel linear: (B*N, T, d_in)
        x_flat = (x_cat.permute(0, 3, 1, 2)                   # (B, N, T, d_in)
                       .reshape(B * N, T, self.d_in))

        # Feature projection
        X_proj = self.input_proj(x_flat)                       # (B*N, T, d_model)
        X_proj = (X_proj.reshape(B, N, T, self.d_model)        # (B, N, T, d_model)
                        .permute(0, 2, 1, 3))                  # (B, T, N, d_model)

        # Pixel identity embedding: (N, d_embed) → (N, d_model) → broadcast
        E_p = self.E_pix_proj(self.E_pix_raw)                 # (N, d_model)
        X_proj = X_proj + E_p.unsqueeze(0).unsqueeze(0)       # broadcast B, T

        # Geographic embedding: latlon (N, 2) → (N, d_model) → broadcast
        E_ll = self.latlon_proj(self.latlon)                   # (N, d_model)
        X_proj = X_proj + E_ll.unsqueeze(0).unsqueeze(0)

        # Calendar month embedding: (B,) → (B, d_model) → broadcast T, N
        month_idx = self._get_month_idx(x_tele)               # (B,)
        E_c = self.E_cal(month_idx)                           # (B, d_model)
        X_proj = X_proj + E_c.unsqueeze(1).unsqueeze(1)       # (B,1,1,d_model)→BC

        # LayerNorm and reshape for temporal processing
        X_emb = self.emb_norm(X_proj)                         # (B, T, N, d_model)

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 2: Two-stream Temporal Mamba (pixel-parallel)
        # ══════════════════════════════════════════════════════════════════════

        # Flatten to (B*N, T, d_model) for pixel-parallel Mamba
        X_seq = (X_emb.permute(0, 2, 1, 3)                    # (B, N, T, d_model)
                      .reshape(B * N, T, self.d_model))

        # Recent stream: last min(recent_steps, T) timesteps
        T_r = min(self.recent_steps, T)
        X_r = X_seq[:, -T_r:, :]                              # (B*N, T_r, d_model)
        H_r = self.temp_mamba_r(X_r)[:, -1, :]               # (B*N, d_model) — last state

        # Long-term stream: full T timesteps
        H_l = self.temp_mamba_l(X_seq)[:, -1, :]             # (B*N, d_model)

        # Kalman precision-weighted fusion
        # ε = exp(log_ε) > 0 always; init ε=1 → equal weighting
        eps     = self.log_epsilon.exp()                       # scalar
        H_fused = (H_r + eps * H_l) / (1.0 + eps)            # (B*N, d_model)
        H_fused = H_fused.reshape(B, N, self.d_model)         # (B, N, d_model)

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 3: Bidirectional Spatial Mamba (Hilbert-curve ordered)
        # ══════════════════════════════════════════════════════════════════════

        # Project to spatial dimension
        H_sp = self.to_spatial(H_fused)                       # (B, N, d_spatial)

        # Reorder pixels along Hilbert curve
        H_ord = H_sp[:, self.hilbert_order, :]                # (B, N, d_spatial)

        # Forward scan
        H_fwd = self.spatial_mamba_fwd(H_ord)                 # (B, N, d_spatial)

        # Backward scan: flip → Mamba → flip back
        H_bwd = torch.flip(
            self.spatial_mamba_bwd(torch.flip(H_ord, dims=[1])),
            dims=[1],
        )                                                      # (B, N, d_spatial)

        H_spatial = H_fwd + H_bwd                             # (B, N, d_spatial)

        # Restore original pixel ordering
        H_out = H_spatial[:, self.inv_hilbert_order, :]       # (B, N, d_spatial)

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 4: Classification Head + skip connection
        # ══════════════════════════════════════════════════════════════════════

        logits = self.head(self.out_drop(self.out_norm(H_out)))  # (B, N, n_classes)

        # Skip: pixel identity → class logits (gradient highway for rare SEV)
        skip   = self.skip_proj(self.E_pix_raw)                 # (N, n_classes)
        logits = logits + skip.unsqueeze(0)                     # broadcast B

        return logits

    # ── Monte Carlo Dropout uncertainty ──────────────────────────────────────

    @torch.no_grad()
    def mc_predict(
        self,
        x_spat:    torch.Tensor,
        x_tele:    torch.Tensor,
        n_samples: int = 50,
    ) -> dict:
        """
        Monte Carlo Dropout uncertainty estimation (Gal & Ghahramani 2016).

        Keeps dropout ACTIVE (model in train mode) for n_samples forward passes.
        Decomposes total uncertainty into epistemic and aleatoric components
        via BALD criterion: I[y;θ|x] = H[ȳ] − E_θ[H[y|θ,x]].

        Parameters
        ----------
        x_spat    : (B, T, C_s, N)
        x_tele    : (B, T, C_tc)
        n_samples : int — number of stochastic forward passes (default 50)

        Returns
        -------
        dict with keys:
          'mean_probs'     : (B, N, C)  mean softmax probs across samples
          'std_probs'      : (B, N, C)  std of softmax probs (epistemic proxy)
          'mean_logits'    : (B, N, C)  mean logits (use for calibration)
          'predictive_ent' : (B, N)     H[E_θ[p]] — total predictive uncertainty
          'aleatoric_ent'  : (B, N)     E_θ[H[p]] — expected data uncertainty
          'epistemic_ent'  : (B, N)     BALD = predictive − aleatoric (≥ 0)
        """
        was_training = self.training
        self.train()  # activate dropout for stochastic sampling

        all_probs  = []
        all_logits = []

        for _ in range(n_samples):
            logits = self.forward(x_spat, x_tele)     # (B, N, C)
            probs  = F.softmax(logits, dim=-1)         # (B, N, C)
            all_probs.append(probs.cpu())
            all_logits.append(logits.cpu())

        if not was_training:
            self.eval()

        all_probs  = torch.stack(all_probs,  dim=0)   # (S, B, N, C)
        all_logits = torch.stack(all_logits, dim=0)   # (S, B, N, C)

        mean_probs = all_probs.mean(dim=0)             # (B, N, C)
        std_probs  = all_probs.std(dim=0)              # (B, N, C)

        # Predictive entropy: H[ȳ] = −Σ_c ȳ_c log ȳ_c
        pred_ent  = -(mean_probs * (mean_probs.clamp(min=1e-8)).log()).sum(dim=-1)

        # Aleatoric entropy: E_θ[H[p]] = mean of per-sample entropies
        per_ent   = -(all_probs * (all_probs.clamp(min=1e-8)).log()).sum(dim=-1)
        aleat_ent = per_ent.mean(dim=0)                # (B, N)

        # Epistemic = BALD = predictive − aleatoric (clamp to ≥ 0)
        epist_ent = (pred_ent - aleat_ent).clamp(min=0.0)

        return {
            "mean_probs":     mean_probs,
            "std_probs":      std_probs,
            "mean_logits":    all_logits.mean(dim=0),
            "predictive_ent": pred_ent,
            "aleatoric_ent":  aleat_ent,
            "epistemic_ent":  epist_ent,
        }

    # ── Convenience: pixel geometry (for visualization scripts) ──────────────

    def get_pixel_geometry(self, mask_path: str) -> dict:
        """
        Return pixel geometry dict for use in visualization scripts.

        Returns
        -------
        dict with 'lats', 'lons', 'rows', 'cols', 'hilbert_order', 'N'
        """
        N, rows, cols, lats_px, lons_px = self._load_mask_and_geometry(mask_path)
        return {
            "N":    N,
            "rows": rows,
            "cols": cols,
            "lats": lats_px,
            "lons": lons_px,
        }


# ── SELF-TEST ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os, sys
    from pathlib import Path

    _ROOT    = Path(__file__).resolve().parents[2]
    NPZ_PATH = _ROOT / "data" / "processed" / "preprocessed_data_seq_len_6.npz"

    if not NPZ_PATH.exists():
        print(f"NPZ not found: {NPZ_PATH} — skipping self-test")
        sys.exit(0)

    print("DroughtMamba self-test")
    print("=" * 55)

    torch.manual_seed(42)
    B, T, C_s, C_tc = 2, 6, 16, 10

    model = DroughtMamba(
        n_spatial_ch = C_s,
        n_telecon_ch = C_tc,
        d_model      = 64,
        d_spatial    = 32,
        d_embed      = 16,
        dropout      = 0.2,
        recent_steps = 3,
        mask_path    = str(NPZ_PATH),
    )
    N = model.N_pix
    n_params = sum(p.numel() for p in model.parameters())
    print(f"1. N_pix = {N}")
    print(f"   Params: {n_params:,}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device)

    x_spat = torch.randn(B, T, C_s, N).to(device)
    x_tele = torch.randn(B, T, C_tc).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(x_spat, x_tele)
    assert logits.shape == (B, N, 3), f"wrong shape: {logits.shape}"
    print(f"2. Forward pass: {tuple(logits.shape)}  OK")

    model.train()
    logits = model(x_spat, x_tele)
    loss   = logits.reshape(-1, 3).mean()
    loss.backward()
    no_grad = [nm for nm, p in model.named_parameters() if p.grad is None]
    if no_grad:
        print(f"   WARNING: no gradient for: {no_grad[:5]}")
    else:
        print("3. Gradient flow: OK (all params have grad)")

    model.eval()
    unc = model.mc_predict(x_spat, x_tele, n_samples=5)
    assert unc["mean_probs"].shape == (B, N, 3)
    assert unc["epistemic_ent"].shape == (B, N)
    print(f"4. MC-Dropout ({5} samples): mean_probs {tuple(unc['mean_probs'].shape)}  OK")
    print(f"   ε (Kalman weight): {model.log_epsilon.exp().item():.4f}")

    # Variable seq_len
    x_spat12 = torch.randn(B, 12, C_s, N).to(device)
    x_tele12 = torch.randn(B, 12, C_tc).to(device)
    with torch.no_grad():
        out12 = model(x_spat12, x_tele12)
    assert out12.shape == (B, N, 3)
    print("5. Variable seq_len (12): OK")

    print(f"\nAll DroughtMamba checks passed. ({n_params:,} params)")
