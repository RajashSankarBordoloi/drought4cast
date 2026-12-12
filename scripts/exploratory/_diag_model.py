import sys; sys.path.insert(0, ".")
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import json, os

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset

NPZ = "data/processed/preprocessed_data_seq_len_6.npz"
data_npz = np.load(NPZ, allow_pickle=False)
mask = data_npz["mask_refined"].astype(bool)

CKPTS = {
    1: "checkpoints/mamba_dual_seed_42/best_model.pt",
    2: "checkpoints/mamba_dual_lead2_seed_42/best_model.pt",
    3: "checkpoints/mamba_dual_lead3_seed_42/best_model.pt",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

lead_maps = {}
for lead in [1, 2, 3]:
    ckpt = torch.load(CKPTS[lead], map_location=device, weights_only=False)
    ep = ckpt.get("epoch"); bs = ckpt.get("best_score")
    print(f"\n=== lead={lead}  ep={ep}  best={bs:.4f} ===")
    cfg = CRISPConfig()
    cfg.lead = lead
    cfg.patch_spatial = False
    cfg.dual_stream = True
    cfg.spatial_mamba = False
    model = DroughtMamba(cfg).to(device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.eval()

    ds = DroughtDataset(NPZ, cfg, "test")
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    p_sev_all, tgt_all, smp_all = [], [], []
    t_vals = ds.valid_t.tolist()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            probs = F.softmax(out["logits"], dim=1)
            p_sev_all.append(probs[:, 0].cpu().numpy())
            tgt_all.append(y.numpy())
            smp_all.append(x[:, 16, -1].cpu().numpy())

    p_sev = np.concatenate(p_sev_all, 0)
    tgt   = np.concatenate(tgt_all, 0)
    smp   = np.concatenate(smp_all, 0)
    valid = (tgt >= 0) & mask[None]
    pv = p_sev[valid]; tv = tgt[valid]; sv = smp[valid]
    sev_bin = (tv == 0).astype(np.float32)
    r_persist = float(np.corrcoef(-sv, pv)[0, 1])
    r_target  = float(np.corrcoef(sev_bin, pv)[0, 1])
    auc = roc_auc_score(sev_bin.astype(int), pv)
    persist_share = r_persist / r_target if r_target > 0 else float("nan")
    print("  AUC=%.4f  r_persist=%.4f  r_target=%.4f  persist/total=%.3f" % (auc, r_persist, r_target, persist_share))
    print("  P(SEV) mean=%.4f  std=%.4f" % (pv.mean(), pv.std()))

    # Gradient attribution
    model.train()
    x0, _ = ds[0]
    x0 = x0.unsqueeze(0).to(device)
    model.zero_grad()
    x0.requires_grad_(True)
    out2 = model(x0)
    out2["logits"].sum().backward()
    g_pp  = model.persist_proj[0].weight.grad.abs().mean().item()
    g_fp  = model.feat_proj.pw.weight.grad.abs().mean().item()
    g_tm  = model.temporal_mamba.mamba.in_proj.weight.grad.abs().mean().item()
    g_eps = model.log_eps.grad.abs().item() if model.log_eps.grad is not None else float("nan")
    eps_val = float(torch.exp(model.log_eps).item())
    print("  Grads: persist_proj=%.5f  feat_proj=%.5f  mamba_inproj=%.5f" % (g_pp, g_fp, g_tm))
    print("         log_eps_grad=%.5f  eps=%.4f  persist/feat=%.3f" % (g_eps, eps_val, g_pp/g_fp))

    lead_maps[lead] = (t_vals, p_sev[:, mask])
    del model

print("\n=== CROSS-LEAD SPATIAL CORRELATION (same t, different target month) ===")
for other in [2, 3]:
    t1 = {t: i for i, t in enumerate(lead_maps[1][0])}
    to = {t: i for i, t in enumerate(lead_maps[other][0])}
    common = sorted(set(t1) & set(to))
    i1 = [t1[t] for t in common]; io = [to[t] for t in common]
    m1 = lead_maps[1][1][i1]; mo = lead_maps[other][1][io]
    r_vals = [float(np.corrcoef(m1[j], mo[j])[0, 1])
              for j in range(len(common)) if m1[j].std() > 0 and mo[j].std() > 0]
    print("  lead=1 vs lead=%d: mean_r=%.4f  min=%.4f  max=%.4f  (n=%d months)" % (
        other, np.mean(r_vals), np.min(r_vals), np.max(r_vals), len(common)))

print("\n=== TRAINING CONVERGENCE ===")
LOG_PATHS = {
    1: "logs/mamba_seed_42/train_log.jsonl",
    2: "logs/mamba_dual_lead2_seed_42/train_log.jsonl",
    3: "logs/mamba_dual_lead3_seed_42/train_log.jsonl",
}
for lead, lp in LOG_PATHS.items():
    if not os.path.exists(lp):
        print("  lead=%d: log not found at %s" % (lead, lp))
        continue
    hss_vals = []
    with open(lp) as f:
        for line in f:
            try:
                rec = json.loads(line.strip())
                if "val" in rec:
                    hss_vals.append(rec["val"].get("hss", float("nan")))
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
    print("  lead=%d (%d epochs): best=ep%d HSS=%.4f  post-peak drop=%.4f" % (lead, n, best_ep, best_v, degrad))
    print("    ep1=%.4f ep2=%.4f ep5=%.4f ep10=%.4f ep20=%.4f" % (
        hss_vals[0], hss_vals[1],
        hss_vals[min(4, n-1)], hss_vals[min(9, n-1)], hss_vals[min(19, n-1)]))
