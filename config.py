# config.py

"""
Central Configuration for drought4cast.
All hyperparameters in one place — no magic numbers elsewhere.

Task: 3-class drought severity classification (SEV / MOD / ND)
Input: (B, 31, seq_len, 129, 135)   Output: (B, 3, 129, 135) logits
"""
from dataclasses import dataclass
import torch


@dataclass
class CRISPConfig:
    # -- Data ---------------------------------------------------------------
    # Path to the leakage-audited drought4cast preprocessed NPZ.
    npz_path: str = "data/processed/preprocessed_data_seq_len_6.npz"
    lead: int = 1                # forecast horizon in months (1, 2, or 3)
    seq_len: int = 6

    # Channel layout (31 total):
    #   ch 0-8   : z-scored spatial (soilmoisture, rainfall, MaxTemp, MinTemp,
    #              PET, VPD, ndvi, WS10m, WS2m)  — varies per timestep & pixel
    #   ch 9-12  : sin/cos wind direction (WD10m, WD2m) — raw [-1,1], not z-scored
    #   ch 13-15 : one-hot drought history (SEV, MOD, ND) — binary per timestep
    #   ch 16    : continuous SMP percentile [0,1] — per timestep, land pixels only
    #   ch 17-22 : z-scored teleconnection indices (El-Niño, IOD, PDO, MJO×3)
    #   ch 23-24 : sin/cos forecast month (t + lead) — broadcast, constant across seq
    #   ch 25-26 : sin/cos input month (varies per timestep) — broadcast
    #   ch 27-30 : sin/cos lat, sin/cos lon — static coordinate channels
    #
    # Augmentation applies ONLY to ch 0-12 (z-scored spatial).
    # ch 13-16 (one-hot + SMP) and ch 17-30 (broadcast + coords) are never augmented.
    in_channels: int = 31         # total input channels fed to model (27 dynamic + 4 coord)

    spatial_h: int = 129
    spatial_w: int = 135
    lat_min: float = 6.5
    lat_max: float = 38.5
    lon_min: float = 66.5
    lon_max: float = 100.0

    # -- Encoder ------------------------------------------------------------
    feat_channels: int = 32
    fuse_channels: int = 64
    norm_groups: int = 8
    # 3 = default (confirmed better than 1×1 in v2 ablation)
    # 1 = EXP-04: re-test whether 3×3 smears SEV hotspots at feat_proj stage
    feat_dw_kernel: int = 3
    # Ablation: set False to skip PatchTransformer (temporal Mamba only)
    patch_spatial: bool = True
    # EXP-01: set False to zero persist_proj output (tests if encoder has real signal)
    persist_branch: bool = True
    # EXP-02: set False to zero drought-history channels 13-16 (meteorology-only test)
    drought_history: bool = True
    # A2: set False to zero teleconnection channels 17-22 (TC indices ablation)
    tc_channels: bool = True
    # A3: set False to zero cyclic month encoding channels 23-26 (month enc ablation)
    month_encoding: bool = True
    # Locality experiment: append per-pixel train-period SEV frequency as a 32nd
    # static channel. Diagnostic showed model over-differentiates in quiet pixels
    # and under-differentiates in drought-prone ones. This gives an explicit
    # pixel-level prior. When True, set cfg.in_channels = 32.
    use_climatology: bool = False
    # Drought-state decay: multiplies channels 13-16 (one-hot SEV/MOD/ND + SMP)
    # by this factor at BOTH train and test time. 1.0 = unchanged (default).
    # 0.0 = fully removed. Forces model to forecast from meteorology rather than
    # echoing the current drought state — fixes spatial flatness at leads 2/3.
    persist_decay: float = 1.0
    # v3 flags
    dual_stream: bool = False      # two-stream temporal Mamba with Kalman fusion
    spatial_mamba: bool = False    # bidirectional Hilbert spatial Mamba
    # EXP-03: TC stream lookback length (months before t, inclusive)
    tc_stream_len: int = 12

    # -- ConvGRU ------------------------------------------------------------
    convgru_hidden: int = 64
    convgru_kernel: int = 3
    convgru_layers: int = 2
    convgru_dropout: float = 0.1

    # -- Mamba (pure-PyTorch S6 SSM, replaces ConvGRU + TemporalAttention) --
    mamba_d_state:  int   = 16    # SSM hidden state dimension N
    mamba_d_conv:   int   = 4     # depthwise conv kernel size over time
    mamba_expand:   int   = 2     # d_inner = fuse_channels × mamba_expand
    mamba_layers:   int   = 1     # number of stacked temporal MambaBlocks (1=default)
    mamba_dropout:  float = 0.1   # dropout within MambaBlock
    # Bidirectional temporal Mamba: scan the T=6 input window in both forward and
    # reverse directions, summing outputs. The full window is always available at
    # inference, so there is no causal constraint. Never tried before 2026-05-31.
    bidirectional_temporal: bool = False

    # -- Global Hydrological State (conditioning only, no physics loss) -----
    global_gru_input: int = 64
    global_gru_hidden: int = 32

    # -- Decoder ------------------------------------------------------------
    dec_mid: int = 32
    decoder_dropout: float = 0.15

    # -- Loss ---------------------------------------------------------------
    n_classes: int = 3           # SEV=0, MOD=1, ND=2
    ordinal_lambda: float = 1.5  # ordinal loss weight

    # Asymmetric class-balanced focal loss.
    # gamma: per-class focusing exponent.  Low for SEV (preserve gradient even
    #   when correct); high for ND (near-zero gradient for easy well-classified ND).
    #   Symmetric gamma=3.0 was tested and hurt (HSS -0.017, f1_sev -0.073) —
    #   asymmetric avoids that by keeping SEV gradient strong.
    # weight: inverse-frequency based. SEV=7%, MOD=21%, ND=72% in train.
    focal_gamma_sev:  float = 0.5
    focal_gamma_mod:  float = 2.0
    focal_gamma_nd:   float = 2.5
    focal_weight_sev: float = 2.0
    focal_weight_mod: float = 1.0
    focal_weight_nd:  float = 0.3
    # Extra loss multiplier on onset pixels (current=notSEV, target=SEV).
    # 0.0 = disabled.  Try 5.0 for leads 2/3 to break the loss-HSS disconnect.
    onset_boost_weight: float = 0.0

    # -- Augmentation -------------------------------------------------------
    aug_noise_std: float = 0.03         # Gaussian noise on z-scored spatial (ch 0-12)
    aug_channel_drop_prob: float = 0.1  # prob of zeroing a spatial channel
    oversample_drought: bool = True     # WeightedRandomSampler for drought months
    drought_oversample_factor: float = 3.0
    # EXP-05: horizontal flip augmentation (flip W axis, train only)
    hflip_aug: bool = False

    # -- Training -----------------------------------------------------------
    batch_size: int = 8
    max_epochs: int = 200
    lr: float = 3e-4
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    patience: int = 20
    warmup_epochs: int = 5       # linear LR warmup before cosine annealing
    cosine_T0: int = 15          # first cosine restart period (after warmup)
    cosine_T_mult: int = 2       # period multiplier after each restart
    cosine_eta_min: float = 1e-6
    num_workers: int = 2
    pin_memory: bool = True

    # -- Reproducibility ----------------------------------------------------
    seed: int = 42

    # -- System -------------------------------------------------------------
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    # EXP-06: composite checkpoint metric (0.5*hss + 0.5*f1_sev instead of hss only)
    composite_ckpt: bool = False
    # Backlog 1.1: checkpoint/early-stop selection metric.
    #   "hss" (default) | "crpss" (raw val CRPSS) | "cal_crpss" (fit T on the
    #   epoch's val logits via NLL grid search, then score calibrated val CRPSS)
    ckpt_metric: str = "hss"
    # Backlog 1.3: train+val retraining protocol variant.
    #   train_plus_val=True — training split = train+val (targets may fall in val);
    #   fixed_epochs>0     — train exactly N epochs, checkpoint the FINAL epoch
    #                        (no val-based selection or early stopping; required
    #                        with train_plus_val since val is in-sample).
    train_plus_val: bool = False
    fixed_epochs: int = 0

    # -- Spatial improvement experiments ------------------------------------
    # Fix A: regional context — add pooled neighbourhood drought state as input channels.
    # Adds 12 channels (7×7, 15×15, 31×31 pooled SEV/MOD/ND + N-S/E-W gradients + ΔSMP).
    # Set in_channels = 43 when enabled.
    regional_context: bool = False

    # Fix C: Tversky spatial loss — penalises spatial SEV pattern mismatch.
    # total_loss += tversky_lambda * (1 − Tversky(α=0.7, β=0.3))
    # 0.0 = disabled (default, backward-compatible).
    tversky_lambda: float = 0.0

    # Fix D: input-level cascade — previous lead's P(SEV/MOD/ND) as extra input channels.
    # Path to an NPZ with keys train_probs/val_probs/test_probs, shape (N, 3, H, W).
    # During training, channels are zeroed with probability cascade_drop_prob for robustness.
    # Set in_channels += 3 when enabled.
    cascade_input_file: str | None = None
    cascade_drop_prob: float = 0.3

    # Physics-informed prior channel: pre-computed per-pixel P(SEV) from logistic
    # regression of ENSO/IOD/PDO indices (training data only, no leakage).
    # Path to NPZ with keys prior_lead{1,2,3}, shape (T_full=492, H=129, W=135).
    # Generated by: python scripts/compute_physics_prior.py
    # When set, adds 1 broadcast channel → set in_channels += 1 (31 → 32).
    physics_prior_file: str | None = None

    # Backlog 2.1(b): per-pixel linear-trend extrapolation of SMP to the target
    # month (IceNet-style trend-forecast channel; causal per-calendar-month OLS
    # over prior years). Path to NPZ with key smp_trend, shape (T_full, H, W).
    # Generated by: python scripts/precompute_smp_trend.py
    # When set, adds 1 broadcast channel → set in_channels += 1 (31 → 32).
    smp_trend_file: str | None = None

    # Backlog 2.3: multi-timescale SPI/SPEI accumulation channels (3/6/12-month
    # precip + water-balance, z-scored on train). Path to NPZ with key
    # 'multiscale', shape (6, T_full, H, W). Generated by:
    # python scripts/precompute_multiscale.py
    # When set, adds 6 time-varying channels → set in_channels += 6 (31 → 37).
    multiscale_file: str | None = None

    # Spatiotemporal evolution fixes (Fix STX):
    #
    # pre_temporal_spatial: add a 3×3 DW-sep conv at each timestep BEFORE the temporal
    #   Mamba. Each pixel-timestep encodes its spatial neighbourhood. The Mamba can then
    #   learn cross-pixel temporal patterns (drought propagating from A to B over months).
    #   ~1,888 extra params. Zero-init output ensures no disruption at training start.
    pre_temporal_spatial: bool = False
    #
    # learned_persist_scale: single learnable scalar that gates persist_proj contribution
    #   to fuse_conv. Each per-lead model learns its own optimal weight — L1 converges
    #   toward 1.0 (persistence is useful), L2/L3 converge lower (forces meteorological
    #   pathway). Breaks the persistence echo while preserving crispness where drought
    #   actually persists. Only 1 extra parameter.
    learned_persist_scale: bool = False
    #
    # motion_features: append SMP velocity (Δ over 3 steps) + N-S gradient + E-W gradient
    #   of SMP as 3 extra input channels. Directly encodes WHERE drought is expanding or
    #   contracting — actionable signal for lead=2/3 new-onset prediction.
    #   Set in_channels += 3 when enabled.
    motion_features: bool = False
    #
    # per_timestep_context: append 10 channels that VARY across all T=6 timesteps.
    #   At each timestep k, computes:
    #     ch 0-2  : 7×7  neighborhood pool of SEV, MOD, ND one-hot
    #     ch 3-5  : 15×15 same
    #     ch 6-8  : 31×31 same
    #     ch 9    : SMP velocity at k = SMP[k] - SMP[max(0,k-1)]
    #   Unlike Fix B (last-timestep broadcast) and motion_features (static snapshot),
    #   these vary through the sequence so the Mamba can learn HOW drought spreads
    #   across pixels OVER TIME — the key signal for evolution tracking.
    #   Set in_channels += 10 when enabled.
    per_timestep_context: bool = False
    #
    # pre_spatial_mamba: apply a full bidirectional Hilbert-curve spatial Mamba scan
    #   to each timestep's encoded features BEFORE temporal Mamba. This gives the
    #   temporal Mamba spatially-aware features: pixel A "knows" the global drought
    #   pattern at each timestep before processing its time series. Without this,
    #   temporal Mamba processes 17,415 pixels as independent sequences with zero
    #   cross-pixel communication — it cannot learn "drought spreads from A to B."
    #   Uses SpatialMambaLayer(d_model=feat_channels=32, d_state=16) — ~10K params.
    #   Applied as: encoded[t] = spatial_mamba(encoded[t])  (already has residual).
    pre_spatial_mamba: bool = False
    #
    # sts_mamba: Full Spatial-Temporal-Spatial pipeline using AxialSpatialMamba.
    #   Applies 4-direction axial spatial Mamba (row + col scans, fwd + bwd)
    #   BOTH before temporal Mamba (at each of T=6 timesteps) AND after temporal
    #   Mamba. This gives the temporal Mamba globally spatially-aware features at
    #   every timestep AND refines the temporal output with spatial patterns.
    #
    #   Pipeline: feat_proj → [axial_pre × T] → temporal_Mamba → [axial_post]
    #             → local_refine → fuse → head
    #
    #   Each pixel sees its entire row AND column before temporal processing.
    #   Both AxialSpatialMamba modules are zero-initialized → exact no-op at
    #   training start; spatial learning accumulates during training.
    #   ~40K extra params (2 × AxialSpatialMamba at d_model=32).
    sts_mamba: bool = False
