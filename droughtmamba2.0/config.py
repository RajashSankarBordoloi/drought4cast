# config.py

"""
Central Configuration for droughtmamba2.0.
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
    npz_path: str = "../data/processed/preprocessed_data_seq_len_6.npz"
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
    in_channels: int = 27        # dynamic channels (0-26)
    coord_channels: int = 4      # static coordinate channels (27-30)
    total_in_channels: int = 31  # in_channels + coord_channels

    spatial_h: int = 129
    spatial_w: int = 135
    lat_min: float = 6.5
    lat_max: float = 38.5
    lon_min: float = 66.5
    lon_max: float = 100.0

    # -- Encoder ------------------------------------------------------------
    enc_block1_out: int = 32
    enc_block2_out: int = 64
    enc_groups: int = 8
    # 3 = default (confirmed better than 1×1 in v2 ablation)
    # 1 = EXP-04: re-test whether 3×3 smears SEV hotspots at feat_proj stage
    enc_block1_dw_kernel: int = 3
    # Ablation: set False to skip PatchSpatialTransformer (temporal Mamba only)
    use_patch_transformer: bool = True
    # EXP-01: set False to zero persist_proj output (tests if encoder has real signal)
    use_persist_proj: bool = True
    # EXP-02: set False to zero drought-history channels 13-16 (meteorology-only test)
    use_drought_hist: bool = True
    # v3 flags
    use_two_stream: bool = False      # two-stream temporal Mamba with Kalman fusion
    use_hilbert_spatial: bool = False # bidirectional Hilbert spatial Mamba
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
    mamba_expand:   int   = 2     # d_inner = enc_block2_out × mamba_expand
    mamba_layers:   int   = 1     # number of MambaBlocks
    mamba_dropout:  float = 0.1   # dropout within MambaBlock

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
