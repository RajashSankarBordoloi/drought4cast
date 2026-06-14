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
import matplotlib.transforms as mtransforms
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.colors import ListedColormap, BoundaryNorm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREP_NPZ = os.path.join(BASE, "data/processed/preprocessed_data_seq_len_6.npz")

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}
_MONTH_NAMES = {v: k for k, v in _MONTHS.items()}   # 1->'Jan', ... 12->'Dec'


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
    if mo not in _MONTH_NAMES:
        raise ValueError(f"Invalid month {mo} from end_yyyymm={end_yyyymm}")
    front_label = f"{_MONTH_NAMES[mo]} {yr}"
    meta = {"mask": mask, "lats": d["lats"], "lons": d["lons"],
            "front_label": front_label, "scalars": scalars, "time_index": ti}
    return slabs, meta


def get_output_slabs(input_range):
    """Return {lead -> {sev,mod,nd,target,mask}} for the shared input window."""
    outs = {}
    for L in (1, 2, 3):
        d = np.load(os.path.join(BASE, f"predictions_mamba_dual_lead{L}.npz"),
                    allow_pickle=True)
        inputs = [str(x) for x in d["input_ranges"]]
        if input_range not in inputs:
            raise ValueError(
                f"input_range {input_range!r} not in lead{L} npz "
                f"(example: {inputs[0]!r})")
        i = inputs.index(input_range)
        mask = d["mask"].astype(bool)
        outs[L] = {
            "sev": reconstruct_map(d["probs_sev"][i][mask], mask),
            "mod": reconstruct_map(d["probs_mod"][i][mask], mask),
            "nd":  reconstruct_map(d["probs_nd"][i][mask], mask),
            "target": str(d["target_dates"][i]),
            "mask": mask,
        }
    return outs


# ---------------------------------------------------------------------------
# Isometric slab renderer
# ---------------------------------------------------------------------------

def draw_slab(ax, img, x0, y0, w, h, skew, cmap, vmin=None, vmax=None,
              alpha=1.0, edge="#333333", lw=0.6, zorder=1):
    """Render `img` as an isometric (vertically-skewed) slab at (x0,y0).

    The slab spans [x0, x0+w] in x; the y-shear (`skew_deg(0, ·)`) shifts the
    right edge UP by `skew*w`, giving a 3-D parallelogram look (IceNet slab
    style). Returns the AxesImage artist.
    """
    transform = (mtransforms.Affine2D()
                 .scale(w / img.shape[1], h / img.shape[0])
                 .skew_deg(0, np.degrees(np.arctan(skew)))
                 .translate(x0, y0)) + ax.transData
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha,
                   origin="lower", transform=transform, zorder=zorder,
                   interpolation="nearest")
    # parallelogram border — matches the y-shear transform above:
    # right column rises by skew*w (NOT an x-shear of the top edge).
    corners = np.array([[x0,     y0],
                        [x0 + w, y0 + skew * w],
                        [x0 + w, y0 + h + skew * w],
                        [x0,     y0 + h]])
    ax.plot(np.append(corners[:, 0], corners[0, 0]),
            np.append(corners[:, 1], corners[0, 1]),
            color=edge, lw=lw, zorder=zorder + 0.1)
    return im


# ---------------------------------------------------------------------------
# Block-diagram palette
# ---------------------------------------------------------------------------

# block-type palette
BLOCK_COLORS = {"conv": "#cfe8f3", "mamba": "#d9c6ec",
                "fusion": "#ffe2b8", "side": "#d6ecd2"}
COAST_KW = dict(color="#555555", lw=0.4, alpha=0.6)


def _coastline(ax, mask, transform):
    """Faint coastline = boundary of the land mask, drawn under the slab transform."""
    ax.contour(mask.astype(float), levels=[0.5], colors="#444444",
               linewidths=0.4, alpha=0.6, transform=transform, zorder=2)


def _block(ax, x, y, w, h, label, dims, kind):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                         linewidth=1.0, edgecolor="#333333",
                         facecolor=BLOCK_COLORS[kind], zorder=3)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=8.5, zorder=4, wrap=True)
    if dims:
        ax.text(x + w / 2, y - 0.04, dims, ha="center", va="top",
                fontsize=7, color="#555555", zorder=4)
    return (x + w, y + h / 2)  # right-middle anchor


def _arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 color="#444444", lw=1.1, zorder=2,
                                 shrinkA=2, shrinkB=2))


def build_figure(input_range, channels):
    start, end = parse_input_range(input_range)
    in_slabs, in_meta = get_input_slabs(PREP_NPZ, end, channels)
    out_slabs = get_output_slabs(input_range)

    fig = plt.figure(figsize=(18, 6.2), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 18); ax.set_ylim(0, 6.2); ax.axis("off")

    # ---- Zone 1: input slabs (isometric, stacked) -------------------------
    spatial = [c for c in channels if c in in_slabs]
    sk = 0.45
    x_in, dy = 0.7, 0.55
    for i, name in enumerate(reversed(spatial)):      # back-to-front
        y = 1.5 + i * dy
        draw_slab(ax, in_slabs[name], x_in, y, w=1.6, h=1.1, skew=sk,
                  cmap="viridis", zorder=1 + i)
        _coastline(ax, in_meta["mask"],
                   (mtransforms.Affine2D()
                    .scale(1.6 / in_slabs[name].shape[1], 1.1 / in_slabs[name].shape[0])
                    .skew_deg(0, np.degrees(np.arctan(sk))).translate(x_in, y)) + ax.transData)
        ax.text(x_in - 0.1, y + 0.55, name, ha="right", va="center", fontsize=7.5)
    ax.text(x_in + 1.1, 1.15, f"31 channels × 6 months\n(front: {in_meta['front_label']}, 129×135)",
            ha="center", va="top", fontsize=8, color="#333333")
    if in_meta["scalars"]:
        sc = ", ".join(f"{k}={v:+.2f}" for k, v in in_meta["scalars"].items())
        ax.text(x_in + 1.1, 0.5, f"teleconn: {sc}", ha="center", va="top",
                fontsize=7, color="#555555")

    # ---- Zone 2: backbone blocks -----------------------------------------
    # explicit left-edge x of each column (non-overlapping), shared row y/height
    by, bh, bw = 3.2, 0.8, 1.25
    ymid = by + bh / 2
    x_feat, x_tm, x_kal, x_lr, x_pp, x_fu, x_hd = 3.6, 5.15, 6.75, 7.95, 9.65, 11.35, 13.05
    a = _block(ax, x_feat, by, bw, bh, "feat_proj\nDW-sep 3×3", "31→32", "conv")
    # dual-stream temporal mamba (two stacked blocks → Kalman fusion)
    t1 = _block(ax, x_tm, by + 0.55, bw, 0.55, "temporal Mamba\n(6 mo)", "", "mamba")
    t2 = _block(ax, x_tm, by - 0.35, bw, 0.55, "temporal Mamba\n(recent 3 mo)", "", "mamba")
    k  = _block(ax, x_kal, by, 0.9, bh, "Kalman\nfusion", "32", "fusion")
    lr = _block(ax, x_lr, by, bw, bh, "local_refine\nDW-sep 3×3", "32→32", "conv")
    pp = _block(ax, x_pp, by, bw, bh, "pixel_proj\n1×1", "32→64", "conv")
    fu = _block(ax, x_fu, by, bw, bh, "fuse_conv\n3×3", "96→32", "fusion")
    hd = _block(ax, x_hd, by, 0.9, bh, "head\n1×1", "32→3", "conv")
    # persistence side-input (below fuse_conv, feeding up into it)
    ps_w = 1.7
    ps_cx = x_fu + bw / 2
    ps_top = by - 0.45
    ps = _block(ax, ps_cx - ps_w / 2, ps_top - 0.7, ps_w, 0.7,
                "persistence\nch 13–16 (last mo)", "4→32", "side")

    _arrow(ax, a, (x_tm, by + 0.55 + 0.275))            # feat_proj → 6-mo stream
    _arrow(ax, a, (x_tm, by - 0.35 + 0.275))            # feat_proj → 3-mo stream
    _arrow(ax, t1, (x_kal, ymid + 0.18))                # 6-mo → Kalman
    _arrow(ax, t2, (x_kal, ymid - 0.18))                # 3-mo → Kalman
    _arrow(ax, k,  (x_lr, ymid))
    _arrow(ax, lr, (x_pp, ymid))
    _arrow(ax, pp, (x_fu, ymid))
    _arrow(ax, fu, (x_hd, ymid))
    _arrow(ax, (ps_cx, ps_top), (ps_cx, by))            # persistence up into fuse_conv

    # input slab stack → feat_proj
    _arrow(ax, (x_in + 2.5, 3.0), (x_feat, ymid))

    # ---- Zone 3: output slabs (P(SEV) front, MOD/ND ghosted) -------------
    x_out = 14.4
    ow, oh = 1.4, 1.0
    out_mid_y = None
    for j, L in enumerate((3, 2, 1)):                  # L1 drawn last → front-most
        y = 1.7 + j * 0.7
        if L == 1:
            out_mid_y = y + oh / 2
        draw_slab(ax, out_slabs[L]["nd"], x_out - 0.34, y + 0.30, ow, oh, sk,
                  cmap="Reds", vmin=0, vmax=1, alpha=0.25, zorder=1 + j)
        draw_slab(ax, out_slabs[L]["mod"], x_out - 0.17, y + 0.15, ow, oh, sk,
                  cmap="Reds", vmin=0, vmax=1, alpha=0.45, zorder=1.3 + j)
        im = draw_slab(ax, out_slabs[L]["sev"], x_out, y, ow, oh, sk,
                       cmap="Reds", vmin=0, vmax=1, alpha=1.0, zorder=2 + j)
        ax.text(x_out + 1.55, y + oh / 2, f"L{L}: {out_slabs[L]['target']}",
                ha="left", va="center", fontsize=8)
    ax.text(x_out + 0.2, 1.15, "P(SEV) front;\nP(MOD)/P(ND) behind",
            ha="center", va="top", fontsize=7, color="#555555")
    _arrow(ax, (x_hd + 0.9, ymid), (x_out - 0.15, out_mid_y))   # head → forecast
    cax = fig.add_axes([0.965, 0.30, 0.007, 0.38])
    fig.colorbar(im, cax=cax, label="P(SEV)")

    # ---- legend + title --------------------------------------------------
    handles = [Patch(facecolor=BLOCK_COLORS[k2], edgecolor="#333", label=lab)
               for k2, lab in [("conv", "conv"), ("mamba", "Mamba"),
                               ("fusion", "fusion"), ("side", "side-input")]]
    ax.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
              frameon=False, bbox_to_anchor=(0.5, 0.01))
    ax.text(9.0, 5.95, "DroughtMamba (mamba_dual): real input → architecture → real P(SEV) forecast",
            ha="center", va="top", fontsize=12, fontweight="bold")
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input_range", default="Feb 2018 – Jul 2018")
    ap.add_argument("--channels", default="SMP,rainfall,ndvi,VPD,MaxTemp,enso")
    ap.add_argument("--out", default=os.path.join(BASE, "experiments/architecture_figure"))
    ap.add_argument("--no_telegram", action="store_true")
    args = ap.parse_args(argv)

    channels = [c.strip() for c in args.channels.split(",")]
    fig = build_figure(args.input_range, channels)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    png, pdf = args.out + ".png", args.out + ".pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}\nwrote {pdf}")

    if not args.no_telegram:
        os.system(f'bash {os.path.join(BASE, "jobs/tg.sh")} document "{png}"')


if __name__ == "__main__":
    main()
