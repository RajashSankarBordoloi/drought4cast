#!/usr/bin/env python3
# scripts/viz_architecture.py
"""IceNet-Fig.1-style DroughtMamba architecture figure with REAL input/output.

Left  : real input channel slabs (isometric), window Feb 2018 – Jul 2018.
Middle: DroughtMamba (mamba_dual) block diagram, faithful to drought_mamba.py.
Right : real predicted P(SEV) slabs (ENS-cal) for L1 Aug / L2 Sep / L3 Oct 2018,
        with P(MOD)/P(ND) ghosted behind.

Offline/CPU. Reads data/processed/preprocessed_data_seq_len_6.npz (real input)
and predictions_mamba_dual_lead{1,2,3}.npz (real ENS-cal output). No post-processing
(temperature scaling / 5-seed ensemble) block is drawn — main architecture only.

"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREP_NPZ = os.path.join(BASE, "data/processed/preprocessed_data_seq_len_6.npz")

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}


def parse_input_range(s: str) -> tuple[int, int]:
    """'Feb 2018 – Jul 2018' -> (201802, 201807). Accepts en-dash or hyphen."""
    sep = "–" if "–" in s else "-"
    parts = [p.strip() for p in s.split(sep)]
    if len(parts) != 2:
        raise ValueError(f"Cannot parse input range {s!r}; expected 'Mon YYYY – Mon YYYY'")
    left, right = parts

    def to_yyyymm(part: str) -> int:
        toks = part.split()
        if len(toks) != 2 or toks[0] not in _MONTHS:
            raise ValueError(f"Cannot parse month-year {part!r}; expected 'Mon YYYY'")
        mon, yr = toks
        return int(yr) * 100 + _MONTHS[mon]

    return to_yyyymm(left), to_yyyymm(right)


def yyyymm_index(times_int: np.ndarray, yyyymm: int) -> int:
    """Index of yyyymm in the times_int (YYYYMM) array; ValueError if absent."""
    hits = np.where(times_int.astype(int) == int(yyyymm))[0]
    if hits.size == 0:
        raise ValueError(f"{yyyymm} not found in times_int")
    return int(hits[0])


def reconstruct_map(vec: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Scatter a land-pixel vector back onto the (H,W) grid; non-land = NaN."""
    out = np.full(mask.shape, np.nan, dtype=float)
    out[mask] = vec
    return out


# channel name -> source. Spatial maps come from X_spatial (by channel_names index)
# or the standalone SMP array; teleconnection indices are spatially constant scalars.
_SPATIAL_ALIASES = {"smp": "SMP", "soilmoisture": "soilmoisture", "rainfall": "rainfall",
                    "maxtemp": "MaxTemp", "mintemp": "MinTemp", "pet": "PET",
                    "vpd": "VPD", "ndvi": "ndvi", "ws10m": "WS10m", "ws2m": "WS2m"}
_TELECON_ALIASES = {"enso": "El-Nino", "el-nino": "El-Nino", "iod": "IOD",
                    "pdo": "PDO", "mjo80": "MJO80", "mjo120": "MJO120", "mjo140": "MJO140"}


def get_input_slabs(npz_path, end_yyyymm, channels):
    """Return (slabs, meta) for the FRONT (latest) input month.

    slabs: {channel -> (129,135) real map} for spatial channels.
    meta : {mask, lats, lons, front_label, scalars:{telecon->value}, time_index}.
    """
    d = np.load(npz_path, allow_pickle=True)
    mask = d["mask_refined"].astype(bool)
    times = d["times_int"]
    ti = yyyymm_index(times, end_yyyymm)

    chan_names = [x.decode() if isinstance(x, bytes) else str(x)
                  for x in d["channel_names"]]
    tel_names = [x.decode() if isinstance(x, bytes) else str(x)
                 for x in d["telecon_names"]]

    slabs, scalars = {}, {}
    for name in channels:
        key = name.lower()
        if key in _SPATIAL_ALIASES:
            canon = _SPATIAL_ALIASES[key]
            if canon == "SMP":
                vec = d["SMP"][ti]
            else:
                vec = d["X_spatial"][ti, chan_names.index(canon)]
            slabs[name] = reconstruct_map(vec, mask)
        elif key in _TELECON_ALIASES:
            scalars[name] = float(d["X_telecon"][ti, tel_names.index(_TELECON_ALIASES[key])])
        else:
            raise ValueError(f"unknown channel {name!r}")

    yr, mo = end_yyyymm // 100, end_yyyymm % 100
    front_label = f"{[k for k, v in _MONTHS.items() if v == mo][0]} {yr}"
    meta = {"mask": mask, "lats": d["lats"], "lons": d["lons"],
            "front_label": front_label, "scalars": scalars, "time_index": ti}
    return slabs, meta
