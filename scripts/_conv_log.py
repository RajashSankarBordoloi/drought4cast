import json, os, numpy as np
import sys; sys.path.insert(0, ".")

LOG_PATHS = {
    1: "logs/mamba_seed_42/train_log.jsonl",
    2: "logs/mamba_dual_lead2_seed_42/train_log.jsonl",
    3: "logs/mamba_dual_lead3_seed_42/train_log.jsonl",
}

persist_hss = {1: 0.444, 2: 0.277, 3: 0.199}

print("=== TRAINING CONVERGENCE BY LEAD ===")
for lead, lp in LOG_PATHS.items():
    if not os.path.exists(lp):
        print("  lead=%d: not found" % lead)
        continue
    hss_vals, f1s_vals, loss_vals, lr_vals = [], [], [], []
    with open(lp) as f:
        for line in f:
            try:
                rec = json.loads(line.strip())
                if "val" in rec:
                    hss_vals.append(rec["val"].get("hss", float("nan")))
                    f1s_vals.append(rec["val"].get("f1_sev", float("nan")))
                    loss_vals.append(rec["val"].get("loss_total", float("nan")))
                    lr_vals.append(rec.get("lr", float("nan")))
            except Exception:
                pass
    if not hss_vals:
        print("  lead=%d: no valid entries" % lead)
        continue

    best_ep = int(np.argmax(hss_vals)) + 1
    best_v  = max(hss_vals)
    post    = hss_vals[best_ep - 1:]
    degrad  = post[0] - post[-1] if len(post) > 1 else 0.0
    n       = len(hss_vals)

    print("")
    print("  lead=%d  (%d epochs logged)" % (lead, n))
    print("  Best: ep=%d  val_HSS=%.4f  post-peak drop=%.4f" % (best_ep, best_v, degrad))
    print("  ep  |  LR        |  val_HSS  |  val_f1sev  |  val_loss")
    for ep in [1, 2, 3, 5, 10, 20, 30, 50]:
        i = ep - 1
        if i >= n:
            break
        print("  %3d | %.2e  |  %.4f   |  %.4f     |  %.4f" % (
            ep, lr_vals[i], hss_vals[i], f1s_vals[i], loss_vals[i]))

    if n >= 3:
        slope_12 = hss_vals[1] - hss_vals[0]
        slope_23 = hss_vals[2] - hss_vals[1] if n > 2 else 0
        print("  HSS slope ep1->2: %+.4f  ep2->3: %+.4f" % (slope_12, slope_23))

    p_bar = persist_hss.get(lead, 0)
    beats = [i + 1 for i, h in enumerate(hss_vals) if h > p_bar]
    print("  Epochs above persistence HSS (%.3f): %s" % (p_bar, str(beats[:10])))

    # Overfitting diagnostic: how quickly does HSS drop after peak?
    if best_ep < n:
        drop_5ep  = hss_vals[min(best_ep-1+5, n-1)] - hss_vals[best_ep-1]
        drop_20ep = hss_vals[min(best_ep-1+20, n-1)] - hss_vals[best_ep-1]
        print("  HSS drop 5 eps after peak: %.4f   20 eps after peak: %.4f" % (drop_5ep, drop_20ep))
