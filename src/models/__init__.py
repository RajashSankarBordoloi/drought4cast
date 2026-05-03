"""
Model registry for drought4cast.

Maps config["model"]["type"] string to the corresponding nn.Module class.
New models only need to be added to MODEL_REGISTRY below.

Usage
-----
    from src.models import build_model
    model = build_model(config, npz_path=npz_path)
"""

import inspect
import os
from pathlib import Path

from src.models.pixel_lstm    import PixelLSTM
from src.models.pixel_gru     import PixelGRU
from src.models.pixel_tcn     import PixelTCN
from src.models.patch_tst     import PatchTST
from src.models.pixel_mamba   import PixelMamba
from src.models.convlstm      import ConvLSTMModel
from src.models.drought_mamba import DroughtMamba

MODEL_REGISTRY: dict[str, type] = {
    # Tier 1 — pixel-independent baselines
    "pixel_lstm":    PixelLSTM,
    "pixel_gru":     PixelGRU,
    "pixel_tcn":     PixelTCN,
    "patch_tst":     PatchTST,
    "pixel_mamba":   PixelMamba,
    # Tier 2 — spatial models
    "convlstm":      ConvLSTMModel,
    # "predrnn":     PredRNN,      # TODO: Tier-2
    # Tier 3 — primary contribution
    "drought_mamba": DroughtMamba,
}

# Keys that are routing/meta — not passed to the model constructor
_META_KEYS = {"type"}

# Models that need the .npz mask for grid/geometry (mask_path injected by build_model)
_GRID_MODELS = {"convlstm", "drought_mamba"}


def build_model(config: dict, npz_path: str | Path | None = None):
    """
    Instantiate a model from the merged config dict.

    Reads config["model"]["type"] to select the class, then passes
    all remaining config["model"] keys as constructor kwargs.

    For grid-based models (ConvLSTM), npz_path is passed as mask_path
    so the model can load the land mask for flat <-> grid mapping.

    Parameters
    ----------
    config   : merged YAML config dict
    npz_path : path to preprocessed .npz file (required for grid models)

    Returns
    -------
    nn.Module with signature model(x_spat, x_tele) -> logits (B, N, C)
    """
    mcfg       = config["model"]
    model_type = mcfg["type"]

    if model_type not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(
            f"Unknown model type '{model_type}'. Available: {available}"
        )

    cls    = MODEL_REGISTRY[model_type]

    # Filter kwargs to only parameters the model's __init__ actually accepts.
    # This prevents base.yaml defaults (e.g. hidden_dim, num_layers) from being
    # passed to models that don't have those arguments (e.g. PixelTCN, PatchTST).
    valid_params = set(inspect.signature(cls.__init__).parameters) - {"self"}
    kwargs = {k: v for k, v in mcfg.items()
              if k not in _META_KEYS and k in valid_params}

    # Inject mask_path for grid-based models
    if model_type in _GRID_MODELS:
        if npz_path is None:
            # Try to resolve from config
            _PROJECT_ROOT = Path(__file__).resolve().parents[2]
            data_dir = Path(os.environ.get("DROUGHT4CAST_DATA", _PROJECT_ROOT / "data"))
            npz_path = data_dir / "processed" / config["data"]["npz_file"]
        kwargs["mask_path"] = str(npz_path)

    return cls(**kwargs)
