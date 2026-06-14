#!/usr/bin/env python3
# scripts/verification_metrics_fulltest.py
"""Full-test verification metrics per lead for the deployed ENS-cal ensemble.

Two metric families, both over ALL valid land pixels of the full test set (no
onset/control subsetting), per lead, from predictions_mamba_dual_lead{L}.npz:

  Detection contingency (event = P(SEV) > 0.20, NOT argmax):
    y_sev    = (true_class == 0)            # observed SEV
    pred_pos = (probs_sev   > 0.20)         # forecast elevated risk
    TP/FP/FN/TN over valid land pixels
    POD (prob. of detection / recall) = TP / (TP + FN)
    FAR (false-alarm RATE, as in eval_elevated_risk) = FP / (FP + TN)
        -- NOTE: this is the false-alarm RATE FP/(FP+TN), the user's requested
           definition, NOT the false-alarm RATIO FP/(TP+FP).
    CSI (critical success index / threat score) = TP / (TP + FP + FN)

  Distributional / probabilistic (the model's full 3-class output, argmax for HSS):
    HSS  = full 3-class Heidke skill score   (training.metrics.hss on log-probs)
    CRPS = raw mean ordinal CRPS              (training.metrics._ordinal_crps)
    CRPSS= ordinal CRPS skill vs train climo  (training.metrics.crpss)

Known-answer (asserts at runtime): POD@0.20 reproduces the deployed elevated-risk
recall@0.20 = 0.646 / 0.396 / 0.299 (eval_elevated_risk_ensemble.json) for L1/2/3.

Outputs:
  experiments/verification_metrics_fulltest.json
  experiments/verification_metrics_fulltest.png
Offline/CPU — no GPU, no checkpoint reruns.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.metrics import hss, crpss, _ordinal_crps, _valid_pixels  # noqa: E402

LEADS = [1, 2, 3]
THR = 0.20
NPZ = "predictions_mamba_dual_lead{}.npz"
OUT_DIR = Path("experiments")
OUT_JSON = OUT_DIR / "verification_metrics_fulltest.json"
OUT_PNG = OUT_DIR / "verification_metrics_fulltest.png"

# Known-answer anchor: deployed ENS-cal elevated-risk recall@0.20 (= POD).
POD_EXPECTED = {1: 0.646, 2: 0.396, 3: 0.299}


def _load(lead: int):
    """probs (T,3,H,W) tensor, targets (T,H,W) tensor with -1 over ocean."""
    d = np.load(NPZ.format(lead), allow_pickle=True)
    probs = np.stack([d["probs_sev"], d["probs_mod"], d["probs_nd"]], axis=1)
    tc = d["true_class"].astype(np.int64)
    tc[:, ~d["mask"].astype(bool)] = -1
    return torch.from_numpy(probs).float(), torch.from_numpy(tc)


def detection_contingency(logp: torch.Tensor, targets: torch.Tensor) -> dict:
    """Binary P(SEV)>THR detection contingency over valid land pixels.

    NOTE: _valid_pixels applies softmax, so it must be fed LOG-probs (softmax(log p)=p)
    to recover the true ENS-cal probabilities — feeding raw probs would re-softmax them.
    """
    pf, tf = _valid_pixels(logp, targets)         # (V,3), (V,)
    psev = pf[:, 0]
    y_sev = (tf == 0)
    pred_pos = (psev > THR)
    tp = int((pred_pos & y_sev).sum())
    fp = int((pred_pos & ~y_sev).sum())
    fn = int((~pred_pos & y_sev).sum())
    tn = int((~pred_pos & ~y_sev).sum())
    pod = tp / max(tp + fn, 1)                     # = recall
    far_rate = fp / max(fp + tn, 1)                # false-alarm RATE FP/(FP+TN)
    csi = tp / max(tp + fp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "pod": pod, "far_rate": far_rate, "csi": csi,
            "n_obs_sev": tp + fn, "n_valid": tp + fp + fn + tn}


def evaluate(lead: int) -> dict:
    probs, targets = _load(lead)
    logp = torch.log(probs.clamp_min(1e-12))
    det = detection_contingency(logp, targets)
    pf, tf = _valid_pixels(logp, targets)
    return {
        **det,
        "hss": float(hss(logp, targets)),
        "crps_raw": float(_ordinal_crps(pf, tf)),
        "crpss": float(crpss(logp, targets)),
    }


def main():
    OUT_DIR.mkdir(exist_ok=True)
    results = {}
    print(f"{'lead':>4} {'POD':>6} {'FAR_rate':>9} {'CSI':>6} {'HSS':>6} "
          f"{'CRPS':>7} {'CRPSS':>7}")
    for lead in LEADS:
        r = evaluate(lead)
        results[str(lead)] = r
        print(f"{lead:>4} {r['pod']:>6.3f} {r['far_rate']:>9.4f} {r['csi']:>6.3f} "
              f"{r['hss']:>6.3f} {r['crps_raw']:>7.4f} {r['crpss']:>7.4f}")

    # Known-answer check: POD@0.20 must reproduce elevated-risk recall@0.20.
    print("\nKnown-answer (POD@0.20 vs elevated-risk recall@0.20):")
    for lead in LEADS:
        got, exp = results[str(lead)]["pod"], POD_EXPECTED[lead]
        ok = abs(got - exp) < 1e-3
        print(f"  L{lead}: POD={got:.3f}  expected={exp:.3f}  "
              f"{'OK' if ok else 'MISMATCH'}")
        assert ok, f"POD@0.20 lead{lead} {got:.4f} != expected {exp:.3f}"

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON: {OUT_JSON}")

    # Table figure.
    cols = ["POD", "FAR (rate)", "CSI", "HSS", "CRPS", "CRPSS"]
    cell = []
    for lead in LEADS:
        r = results[str(lead)]
        cell.append([f"{r['pod']:.3f}", f"{r['far_rate']:.4f}", f"{r['csi']:.3f}",
                     f"{r['hss']:.3f}", f"{r['crps_raw']:.4f}", f"{r['crpss']:.3f}"])
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.axis("off")
    tbl = ax.table(cellText=cell, rowLabels=[f"Lead {L}" for L in LEADS],
                   colLabels=cols, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.6)
    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#34495e"); tbl[0, j].set_text_props(color="w")
    ax.set_title("Full-test verification metrics -- deployed ENS-cal ensemble (test 2016-2022)\n"
                 "event = P(SEV)>0.20 for POD/FAR/CSI (FAR = false-alarm RATE FP/(FP+TN)); "
                 "HSS = 3-class argmax; CRPS/CRPSS = ordinal",
                 fontsize=8.5, pad=10)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved PNG:  {OUT_PNG}")


if __name__ == "__main__":
    main()
