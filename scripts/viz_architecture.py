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
    left, right = [p.strip() for p in s.split(sep)]

    def to_yyyymm(part: str) -> int:
        mon, yr = part.split()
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
