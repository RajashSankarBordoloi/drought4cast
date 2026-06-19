#!/usr/bin/env python3
# scripts/scan_evolution_headtohead.py
"""Pick the best FIXED-INPUT window for a ConvLSTM-vs-DroughtMamba evolution head-to-head.

For each input window shared by all six prediction npz (conv/mamba x lead 1/2/3), the three
leads forecast three ADVANCING target months (t+1, t+2, t+3) from the SAME input. We want a
window where:
  (1) DroughtMamba tracks every advancing target  -> high min-over-leads 3-class HSS,
  (2) the scene genuinely EVOLVES  -> the GT-SEV footprint changes from t+1 to t+3
      (gt_evolve = 1 - IoU(GT_SEV@L1, GT_SEV@L3)); also DM's own preds move
      (pred_evolve = 1 - IoU(DM_SEV@L1, DM_SEV@L3)),
  (3) DroughtMamba beats ConvLSTM by a wide, lead-consistent margin -> min-over-leads
      (DM_HSS - Conv_HSS) large and positive.

Prints a ranked table; no figure is produced here (see viz_evolution_headtohead.py).
"""
from __future__ import annotations
import os
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEADS = (1, 2, 3)
MIN_SEV_PX = 20   # require a real drought to track at every target


def load(model, L):
    d = np.load(os.path.join(BASE, f"predictions_{model}_lead{L}.npz"), allow_pickle=True)
    return {"pc": d["pred_class"], "tc": d["true_class"], "mask": d["mask"].astype(bool),
            "dates": [str(x) for x in d["target_dates"]],
            "inputs": [str(x) for x in d["input_ranges"]]}


def hss3(pred, true, valid):
    """3-class Heidke skill score on valid pixels."""
    p = pred[valid]; t = true[valid]; n = p.size
    if n == 0:
        return float("nan")
    cm = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            cm[a, b] = np.sum((t == a) & (p == b))
    po = np.trace(cm) / n
    pe = np.sum(cm.sum(1) * cm.sum(0)) / (n * n)
    return (po - pe) / (1 - pe) if (1 - pe) > 0 else float("nan")


def sev_iou(a_sev, b_sev):
    inter = np.sum(a_sev & b_sev); union = np.sum(a_sev | b_sev)
    return inter / union if union > 0 else float("nan")


def main():
    conv = {L: load("convlstm", L) for L in LEADS}
    mamb = {L: load("mamba_dual", L) for L in LEADS}
    mask = mamb[1]["mask"]

    shared = [s for s in mamb[1]["inputs"]
              if all(s in conv[L]["inputs"] and s in mamb[L]["inputs"] for L in LEADS)]

    rows = []
    for inp in shared:
        ci = {L: conv[L]["inputs"].index(inp) for L in LEADS}
        mi = {L: mamb[L]["inputs"].index(inp) for L in LEADS}
        dm_hss, cv_hss, dm_recall, sev_counts = {}, {}, {}, {}
        gt_sev, dm_sev = {}, {}
        ok = True
        for L in LEADS:
            gt = mamb[L]["tc"][mi[L]].astype(int)
            valid = mask & (gt >= 0)
            nsev = int((gt[valid] == 0).sum())
            sev_counts[L] = nsev
            if nsev < MIN_SEV_PX:
                ok = False
            dm = mamb[L]["pc"][mi[L]].astype(int)
            cv = conv[L]["pc"][ci[L]].astype(int)
            dm_hss[L] = hss3(dm, gt, valid)
            cv_hss[L] = hss3(cv, gt, valid)
            sevpx = valid & (gt == 0)
            dm_recall[L] = float((dm[sevpx] == 0).mean()) if sevpx.any() else float("nan")
            gt_sev[L] = valid & (gt == 0)
            dm_sev[L] = valid & (dm == 0)
        if not ok:
            continue
        gt_evolve = 1 - sev_iou(gt_sev[1], gt_sev[3])
        pred_evolve = 1 - sev_iou(dm_sev[1], dm_sev[3])
        min_dm = min(dm_hss.values())
        margin = {L: dm_hss[L] - cv_hss[L] for L in LEADS}
        min_margin = min(margin.values())
        rows.append({
            "inp": inp, "targets": [mamb[L]["dates"][mi[L]] for L in LEADS],
            "dm_hss": dm_hss, "cv_hss": cv_hss, "dm_recall": dm_recall,
            "min_dm": min_dm, "margin": margin, "min_margin": min_margin,
            "gt_evolve": gt_evolve, "pred_evolve": pred_evolve, "sev": sev_counts,
        })

    # composite: DM must track at every lead (min_dm) AND beat conv at every lead
    # (min_margin) AND the scene must evolve (gt_evolve). Equal-weight after gating.
    def score(r):
        return r["min_dm"] + r["min_margin"] + 0.5 * r["gt_evolve"]

    rows.sort(key=score, reverse=True)
    print(f"{len(rows)} candidate windows (>= {MIN_SEV_PX} true-SEV px at every target)\n")
    hdr = (f"{'input window':<22} {'targets':<26} "
           f"{'DM HSS L123':<20} {'Conv HSS L123':<20} "
           f"{'minMrg':>7} {'gtEvo':>6} {'prEvo':>6} {'score':>6}")
    print(hdr); print("-" * len(hdr))
    for r in rows[:12]:
        dmh = "/".join(f"{r['dm_hss'][L]:.2f}" for L in LEADS)
        cvh = "/".join(f"{r['cv_hss'][L]:.2f}" for L in LEADS)
        tg = "/".join(t.replace(" ", "") for t in r["targets"])
        print(f"{r['inp']:<22} {tg:<26} {dmh:<20} {cvh:<20} "
              f"{r['min_margin']:>7.2f} {r['gt_evolve']:>6.2f} "
              f"{r['pred_evolve']:>6.2f} {score(r):>6.2f}")

    if rows:
        b = rows[0]
        print(f"\nBEST: input {b['inp']!r}  targets {b['targets']}")
        for L in LEADS:
            print(f"  L{L} (t+{L}, {b['targets'][L-1]}): "
                  f"DM HSS {b['dm_hss'][L]:.3f} | Conv HSS {b['cv_hss'][L]:.3f} | "
                  f"DM SEV-recall {b['dm_recall'][L]:.2f} | true-SEV px {b['sev'][L]}")
        print(f"  GT evolves (1-IoU SEV L1<->L3) = {b['gt_evolve']:.2f}; "
              f"DM preds evolve = {b['pred_evolve']:.2f}")


if __name__ == "__main__":
    main()
