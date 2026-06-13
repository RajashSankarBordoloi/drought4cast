#!/usr/bin/env python3
# scripts/eval_combo_pilots.py
"""
Combo pilot — train+val retraining (1.3) x SMP trend channel (2.1b), seed 42.

Hypothesis (pre-registered before submission): the two closed levers have
COMPLEMENTARY failure modes — train+val gave lead-consistent CRPSS gains
(+0.049/+0.065/+0.050) but paid HSS at every lead; the trend channel lifted
HSS at every lead (+0.013/+0.026/+0.007) but its CRPSS gains were sub-noise.
If the effects coexist, the combination clears the strict gate where each
alone could not. Prior remains ib13-shaped (combinations have failed twice).

Pilot checkpoints combo_lead{L} (branch exp/trainval-trend-combo): seed-42
mamba_dual, --train_plus_val --smp_trend_file, FIXED epoch budget = the
matched val-selected trend run's best epoch (trend_lead{L}: L1=13, L2=9,
L3=9 — NOT abl_bar's 6/2/9, because the trend channel shifts training
dynamics and the 1.3 design pairs each budget with its own counterpart).

Calibration arms (1.3 found carryT >= last12 nearly everywhere):
  carryT — T carried from trend_lead{L}'s val fit (the matched counterpart
           model: same inputs/arch, val-trained) — PRIMARY arm
  last12 — T fit on the last 12 target-months of train+val (in-sample,
           weaker protocol; secondary)

Reference: abl_bar_lead{L} (seed 42), same gate as 1.1/1.2/1.3/2.1b:
PASS only if ΔCRPSS > +0.04 at some lead AND no metric < -0.005 anywhere.

Usage:  python scripts/eval_combo_pilots.py
Output: experiments/eval_combo_pilots.json
"""
from __future__ import annotations
import json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.eval_ablations_test import (  # noqa: E402
    eval_ckpt, get_loaders, collect, flat_valid, fit_T, auc_psev, LEADS)
from models.drought_mamba import DroughtMamba  # noqa: E402
from training.metrics import compute_all_metrics  # noqa: E402

ARMS = ["carryT", "last12"]
METRICS = ["hss", "crpss", "auc", "f1sev"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    t0 = time.time()
    out = {"bar_seed42": {}, "trend_seed42": {}, "pilots": {a: {} for a in ARMS}}

    print("=== abl_bar (seed 42) — gate reference ===", flush=True)
    bar = {}
    for L in LEADS:
        r = eval_ckpt(f"abl_bar_lead{L}", device)
        bar[L] = r
        out["bar_seed42"][L] = r
        print(f"  L{L}: {r}", flush=True)

    print("\n=== trend_lead{L} (seed 42) — carryT source ===", flush=True)
    trend = {}
    for L in LEADS:
        r = eval_ckpt(f"trend_lead{L}", device)
        trend[L] = r
        out["trend_seed42"][L] = r
        print(f"  L{L}: T={r['T']}", flush=True)

    for L in LEADS:
        path = os.path.join("checkpoints", f"combo_lead{L}", "best_model.pt")
        if not os.path.exists(path):
            print(f"\nL{L}: combo_lead{L} missing — skipped", flush=True)
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        cfg.device = str(device)
        # eval needs only val/test loaders — skip the trainval train split
        cfg.train_plus_val = False

        model = DroughtMamba(cfg).to(device)
        model.load_state_dict(ck["model_state"], strict=True)
        model.eval()

        data = get_loaders(cfg, device)
        val_loader, test_loader = data["val_loader"], data["test_loader"]

        # last12 arm: T on the last 12 target-months of train+val (= last 12
        # val targets; in-sample for the combo model)
        vlog, vtgt = collect(model, val_loader, device)
        val_ds = val_loader.dataset
        sel = torch.from_numpy(
            (val_ds.valid_t + cfg.lead) >= (val_ds._split_end - 12))
        n_sel = int(sel.sum())
        assert n_sel >= 10, f"L{L}: only {n_sel} last-12 calibration samples"
        lf12, tf12 = flat_valid(vlog[sel], vtgt[sel])
        T12 = fit_T(lf12, tf12)

        tlog, ttgt = collect(model, test_loader, device)
        tlf, ttf = flat_valid(tlog, ttgt)
        m_raw = compute_all_metrics(tlog, ttgt)

        print(f"\n=== combo_lead{L} (epoch {ck['epoch']}, "
              f"T_carry={trend[L]['T']:.3f}, T_last12={T12:.3f}) ===", flush=True)
        for arm, T in (("carryT", trend[L]["T"]), ("last12", T12)):
            m_cal = compute_all_metrics(tlog / T, ttgt)
            r = {
                "T": round(T, 4),
                "epoch": int(ck["epoch"]),
                "hss": round(m_raw["hss"], 4),
                "crpss": round(m_cal["crpss"], 4),
                "auc": round(auc_psev(tlf, ttf, T), 4),
                "f1sev": round(m_cal["f1_sev"], 4),
            }
            out["pilots"][arm][L] = r
            d = {k: round(r[k] - bar[L][k], 4) for k in METRICS}
            print(f"  {arm}: " + "  ".join(
                f"{k}={r[k]:.4f}(Δ{d[k]:+.4f})" for k in METRICS), flush=True)

    # ---- gate verdict (vs abl_bar) ----
    print("\n" + "=" * 80)
    print("GATE: needs ΔCRPSS > +0.04 at some lead AND no metric regression at any lead")
    print("=" * 80)
    for arm in ARMS:
        if any(out["pilots"][arm].get(L) is None for L in LEADS):
            print(f"\n{arm}: INCOMPLETE (missing checkpoints)")
            out["pilots"][arm]["verdict"] = "INCOMPLETE"
            continue
        deltas = {L: {k: out["pilots"][arm][L][k] - bar[L][k] for k in METRICS}
                  for L in LEADS}
        clears = any(d["crpss"] > 0.04 for d in deltas.values())
        regress = [(L, k, round(d[k], 4)) for L, d in deltas.items()
                   for k in METRICS if d[k] < -0.005]
        verdict = "PASS -> 5-seed" if (clears and not regress) else "FAIL"
        print(f"\n{arm}: {verdict}")
        print("  ΔCRPSS by lead: " + "  ".join(
            f"L{L}{d['crpss']:+.4f}" for L, d in deltas.items()))
        print("  ΔHSS by lead:   " + "  ".join(
            f"L{L}{d['hss']:+.4f}" for L, d in deltas.items()))
        if regress:
            print(f"  regressions (<-0.005): {regress}")
        out["pilots"][arm]["verdict"] = verdict

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_combo_pilots.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nelapsed={round((time.time()-t0)/60,1)}min  "
          f"saved -> experiments/eval_combo_pilots.json", flush=True)


if __name__ == "__main__":
    main()
