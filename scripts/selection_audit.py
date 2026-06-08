#!/usr/bin/env python3
# scripts/selection_audit.py
"""
Checkpoint-SELECTION audit for mamba_dual.

Hypothesis under test (SEVERE finding from the architecture review):
  The training selects the checkpoint / early-stops on val_HSS (argmax).
  This is (a) misaligned with the project's primary metric (calibrated CRPSS/AUC),
  and (b) a high-variance selector whose epoch jitter (~0.008) rivals the
  architecture effects being measured. If true, selecting on a smoother / aligned
  rule (val_loss, val_CRPSS, or SWA weight-averaging) should improve TEST CRPSS/AUC
  at zero extra compute.

Method:
  - Train mamba_dual for a FIXED epoch budget (no early stopping) so the whole
    trajectory is visible. Snapshot model weights every epoch (RAM, GroupNorm =>
    weight averaging is valid with no BN recalibration).
  - For every epoch snapshot: fit scalar T on val, then evaluate on TEST:
    raw HSS, calibrated CRPSS, calibrated AUC(P(SEV)), calibrated f1_sev.
  - Compare selection RULES (each uses ONLY val information):
      R_HSS   = argmax val_HSS          (current behaviour)
      R_LOSS  = argmin val_loss
      R_CRPSS = argmax val_CRPSS(cal)
      R_SWA   = uniform avg of last-K epoch weights
  - Report each rule's TEST metrics, and the across-epoch correlation between
    val selection signals and test outcomes (is val even predictive of test?).

Usage:
  python scripts/selection_audit.py --lead 1 --seed 42 --epochs 45 --swa_k 10
"""
from __future__ import annotations
import argparse, json, os, sys, time, copy
from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingWarmRestarts, SequentialLR

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CRISPConfig
from training.utils import seed_everything
from data.dataset import load_data
from models.drought_mamba import DroughtMamba
from training.losses import DroughtLoss
from training.metrics import compute_all_metrics
import torch.nn.functional as F

IGNORE = -1


def collect(model, loader, device):
    model.eval()
    L, Y = [], []
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0], batch[1]
            x = x.to(device, non_blocking=True)
            out = model(x)
            L.append(out["logits"].cpu()); Y.append(y.cpu())
    return torch.cat(L, 0), torch.cat(Y, 0)


def flat_valid(logits, targets):
    B, C, H, W = logits.shape
    lf = logits.permute(0, 2, 3, 1).reshape(-1, C)
    tf = targets.reshape(-1)
    v = tf != IGNORE
    return lf[v], tf[v]


def fit_T(lf, tf, T_min=0.05, T_max=5.0, n=200):
    best_T, best = 1.0, float("inf")
    for T in torch.linspace(T_min, T_max, n).tolist():
        nll = F.cross_entropy(lf / T, tf).item()
        if nll < best:
            best, best_T = nll, T
    return best_T


def auc_psev(lf, tf, T):
    """ROC AUC of calibrated P(SEV) vs (y==SEV) over valid pixels."""
    p = F.softmax(lf / T, dim=1)[:, 0].numpy()
    y = (tf == 0).numpy().astype(np.int64)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ties
    # (cheap tie handling: group equal values)
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = (csum - (cnt - 1) / 2.0)
    ranks = avg[inv]
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def build_model(cfg):
    cfg.patch_spatial = False
    cfg.dual_stream = True
    cfg.spatial_mamba = False
    return DroughtMamba(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--swa_k", type=int, default=10)
    args = ap.parse_args()

    seed_everything(args.seed)
    cfg = CRISPConfig()
    cfg.lead = args.lead
    cfg.max_epochs = args.epochs
    device = torch.device(cfg.device)

    data = load_data(cfg)
    train_loader, val_loader, test_loader = data["train_loader"], data["val_loader"], data["test_loader"]

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[audit] lead={args.lead} seed={args.seed} params={n_params:,} epochs={args.epochs}")

    criterion = DroughtLoss(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    warm = LinearLR(opt, start_factor=1.0 / max(cfg.warmup_epochs, 1), end_factor=1.0,
                    total_iters=cfg.warmup_epochs)
    cos = CosineAnnealingWarmRestarts(opt, T_0=cfg.cosine_T0, T_mult=cfg.cosine_T_mult,
                                      eta_min=cfg.cosine_eta_min)
    sched = SequentialLR(opt, [warm, cos], milestones=[cfg.warmup_epochs])
    scaler = GradScaler(enabled=cfg.use_amp and device.type == "cuda")

    snapshots = OrderedDict()   # epoch -> cpu state_dict
    per_epoch = []

    # pre-collect test targets shape once (full, for compute_all_metrics)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = 0.0; nb = 0
        for batch in train_loader:
            x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
            with autocast(enabled=cfg.use_amp and device.type == "cuda"):
                out = model(x)
                losses = criterion(out["logits"], y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update()
            tot += float(losses["total"].item()); nb += 1
        sched.step()
        train_loss = tot / max(nb, 1)

        # snapshot weights (cpu copy)
        snapshots[epoch] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # val: collect logits, compute val_loss (DroughtLoss), val metrics, fit T, val crpss cal
        vlog, vtgt = collect(model, val_loader, device)
        vlf, vtf = flat_valid(vlog, vtgt)
        with torch.no_grad():
            val_loss = float(criterion(vlog.to(device), vtgt.to(device))["total"].item())
        vm_raw = compute_all_metrics(vlog, vtgt)
        T = fit_T(vlf, vtf)
        vm_cal = compute_all_metrics(vlog / T, vtgt)

        # test: collect once, metrics with this T
        tlog, ttgt = collect(model, test_loader, device)
        tlf, ttf = flat_valid(tlog, ttgt)
        tm_raw = compute_all_metrics(tlog, ttgt)
        tm_cal = compute_all_metrics(tlog / T, ttgt)
        t_auc = auc_psev(tlf, ttf, T)

        rec = dict(epoch=epoch, train_loss=round(train_loss, 4), val_loss=round(val_loss, 4), T=round(T, 4),
                   val_hss=round(vm_raw["hss"], 4), val_crpss_raw=round(vm_raw["crpss"], 4),
                   val_crpss_cal=round(vm_cal["crpss"], 4),
                   test_hss_raw=round(tm_raw["hss"], 4), test_crpss_cal=round(tm_cal["crpss"], 4),
                   test_auc_cal=round(float(t_auc), 4), test_f1sev_cal=round(tm_cal["f1_sev"], 4))
        per_epoch.append(rec)
        print(f"ep{epoch:02d} trn={train_loss:.4f} val_loss={val_loss:.4f} val_hss={vm_raw['hss']:.4f} "
              f"val_crpss_cal={vm_cal['crpss']:.4f} | test_hss={tm_raw['hss']:.4f} "
              f"test_crpss={tm_cal['crpss']:.4f} test_auc={t_auc:.4f}", flush=True)

    # ---- selection rules (use ONLY val signals) ----
    def at(epoch):
        return next(r for r in per_epoch if r["epoch"] == epoch)

    ep_hss   = max(per_epoch, key=lambda r: r["val_hss"])["epoch"]
    ep_loss  = min(per_epoch, key=lambda r: r["val_loss"])["epoch"]
    ep_crpss = max(per_epoch, key=lambda r: r["val_crpss_cal"])["epoch"]

    # SWA: average last-K snapshots
    last_k = list(snapshots.keys())[-args.swa_k:]
    swa_state = {}
    for k in snapshots[last_k[0]]:
        ref = snapshots[last_k[0]][k]
        if ref.is_floating_point():
            swa_state[k] = torch.stack([snapshots[e][k].float() for e in last_k], 0).mean(0).to(ref.dtype)
        else:
            swa_state[k] = ref.clone()   # integer buffers (if any): keep last
    model.load_state_dict(swa_state); model.to(device)
    vlog, vtgt = collect(model, val_loader, device); vlf, vtf = flat_valid(vlog, vtgt)
    T_swa = fit_T(vlf, vtf)
    tlog, ttgt = collect(model, test_loader, device); tlf, ttf = flat_valid(tlog, ttgt)
    swa = dict(epochs=last_k, T=round(T_swa, 4),
               test_hss_raw=round(compute_all_metrics(tlog, ttgt)["hss"], 4),
               test_crpss_cal=round(compute_all_metrics(tlog / T_swa, ttgt)["crpss"], 4),
               test_auc_cal=round(float(auc_psev(tlf, ttf, T_swa)), 4),
               test_f1sev_cal=round(compute_all_metrics(tlog / T_swa, ttgt)["f1_sev"], 4))

    # ---- correlations across epochs (post-warmup) ----
    conv = [r for r in per_epoch if r["epoch"] >= 8]
    def corr(a, b):
        a = np.array([r[a] for r in conv]); b = np.array([r[b] for r in conv])
        if a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    summary = {
        "lead": args.lead, "seed": args.seed, "epochs": args.epochs,
        "per_epoch": per_epoch,
        "rules": {
            "R_HSS  (current)": {"epoch": ep_hss, **{k: at(ep_hss)[k] for k in
                                  ["test_hss_raw", "test_crpss_cal", "test_auc_cal", "test_f1sev_cal"]}},
            "R_LOSS":           {"epoch": ep_loss, **{k: at(ep_loss)[k] for k in
                                  ["test_hss_raw", "test_crpss_cal", "test_auc_cal", "test_f1sev_cal"]}},
            "R_CRPSS":          {"epoch": ep_crpss, **{k: at(ep_crpss)[k] for k in
                                  ["test_hss_raw", "test_crpss_cal", "test_auc_cal", "test_f1sev_cal"]}},
            "R_SWA":            swa,
        },
        "val_test_corr": {
            "val_hss~test_hss":       corr("val_hss", "test_hss_raw"),
            "val_hss~test_crpss":     corr("val_hss", "test_crpss_cal"),
            "val_hss~test_auc":       corr("val_hss", "test_auc_cal"),
            "val_loss~test_crpss":    corr("val_loss", "test_crpss_cal"),
            "val_loss~test_auc":      corr("val_loss", "test_auc_cal"),
            "val_crpss~test_crpss":   corr("val_crpss_cal", "test_crpss_cal"),
            "val_crpss~test_auc":     corr("val_crpss_cal", "test_auc_cal"),
        },
        "elapsed_min": round((time.time() - t0) / 60, 1),
    }

    os.makedirs("experiments", exist_ok=True)
    outp = f"experiments/selection_audit_lead{args.lead}_seed{args.seed}.json"
    with open(outp, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"SELECTION AUDIT  lead={args.lead} seed={args.seed}  ({summary['elapsed_min']} min)")
    print("=" * 70)
    print(f"{'rule':18s} {'epoch':>8s} {'test_HSS':>9s} {'test_CRPSS':>11s} {'test_AUC':>9s} {'test_f1sev':>11s}")
    for name, r in summary["rules"].items():
        ep = r.get("epoch") if "epoch" in r else r.get("epochs")
        print(f"{name:18s} {str(ep):>8s} {r['test_hss_raw']:>9.4f} {r['test_crpss_cal']:>11.4f} "
              f"{r['test_auc_cal']:>9.4f} {r['test_f1sev_cal']:>11.4f}")
    print("\nval→test correlations (post-warmup, ep>=8):")
    for k, v in summary["val_test_corr"].items():
        print(f"  {k:26s} {v:+.3f}")
    print(f"\nSaved → {outp}")


if __name__ == "__main__":
    main()
