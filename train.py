"""
train.py  — Orchestration: build, train, and evaluate all 5 models independently.

Model / dataset matrix:
  Classification (DrugBank, Enzyme, IC): M1, M2, M3
  Regression     (DAVIS, KIBA)         : M1, M2, M3, M4, M5

Each model is instantiated from its own self-contained module under models/.
Each trainer is called from its own module under trainers/.
No components are shared across models.
"""

import os
import time
import numpy as np
import torch
import torch.optim as optim
import shap

from config import *
from metrics import all_metrics, monitor_score
from data import build_adjs

# ── Model imports (each file is self-contained) ───────────────
from models.m2_rgcn_dm  import M2_RGCN_DM,  UncertaintyWeighting as UW_DM
from models.m3_rgcn_cx  import M3_RGCN_CX,  UncertaintyWeighting as UW_CX

# ── Trainer imports (each file is self-contained) ─────────────
from trainers.train_rgcn      import train_rgcn_step,     eval_rgcn



# ════════════════════════════════════════════════════════════════
# Early stopping
# ════════════════════════════════════════════════════════════════
class EarlyStopping:
    def __init__(self, patience=20, enabled=True):
        self.patience   = patience
        self.enabled    = enabled
        self.counter    = 0
        self.best       = None
        self.best_state = None
        self.stopped    = None

    def step(self, score, model, epoch):
        if self.best is None or score > self.best:
            self.best       = score
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
            self.counter    = 0
        else:
            self.counter += 1
            if self.enabled and self.counter >= self.patience:
                self.stopped = epoch
                return True
        return False

    def restore(self, model):
        if self.best_state:
            model.load_state_dict(self.best_state)


# ════════════════════════════════════════════════════════════════
# FLOPs / SHAP utilities
# ════════════════════════════════════════════════════════════════
def compute_flops(model, p_ten, d_ten, ei, nm_ew, P, mtype="rgcn", n_sample=32):
    try:
        from thop import profile as thop_profile
        model.eval()
        if mtype == "base":
            pi = torch.zeros(n_sample, dtype=torch.long, device=DEVICE)
            di = torch.ones(n_sample,  dtype=torch.long, device=DEVICE) * P
            flops, params = thop_profile(
                model, inputs=(p_ten, d_ten, ei, pi, di, nm_ew), verbose=False)
        else:
            hi = torch.ones(n_sample,  dtype=torch.long, device=DEVICE) * P
            ti = torch.zeros(n_sample, dtype=torch.long, device=DEVICE)
            r  = torch.zeros(n_sample, dtype=torch.long, device=DEVICE)
            flops, params = thop_profile(
                model, inputs=(p_ten, d_ten, ei, nm_ew, hi, ti, r), verbose=False)
        return flops / 1e9, params / 1e6
    except Exception:
        params = sum(p.numel() for p in model.parameters()) / 1e6
        return float("nan"), params


def compute_shap_importance(model, p_ten, d_ten,
                             ei_p, nm_p, va_pairs, P, _task,
                             n_bg=50, n_exp=20):
    model.eval()
    with torch.no_grad():
        H = model.encode(p_ten, d_ten, ei_p, nm_p).cpu().numpy()

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(va_pairs))

    def pair_features(pairs):
        d_idx = pairs[:, 1].astype(int) + P
        p_idx = pairs[:, 0].astype(int)
        return np.concatenate([H[d_idx], H[p_idx]], axis=1)

    def predict_fn(feat):
        hd  = HIDDEN_DIM
        h_d = torch.tensor(feat[:, :hd], dtype=torch.float, device=DEVICE)
        h_p = torch.tensor(feat[:, hd:], dtype=torch.float, device=DEVICE)
        r   = torch.zeros(len(feat), dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            h_g, t_g, _ = model.attn_gate(h_d, h_p)
            out = model.dec(h_g, t_g, r)
        return out.cpu().numpy()

    background = pair_features(va_pairs[idx[:n_bg]])
    explain    = pair_features(va_pairs[idx[n_bg:n_bg + n_exp]])
    explainer  = shap.KernelExplainer(predict_fn, background)
    sv         = explainer.shap_values(explain, nsamples=50, silent=True)
    if isinstance(sv, list): sv = sv[0]
    return np.abs(sv).mean(0)


# ════════════════════════════════════════════════════════════════
# Layer-embedding capture & decoder-attention collection (RGCN only)
# ════════════════════════════════════════════════════════════════
@torch.no_grad()
def get_layer_embeddings(model, p_ten, d_ten, ei_pd, nm_pd):
    model.eval()
    _, hiddens = model.encode_all(p_ten, d_ten, ei_pd, nm_pd)
    return [h.cpu().numpy() for h in hiddens]


@torch.no_grad()
def collect_decoder_attention(model, p_ten, d_ten, ei_pd, nm_pd, pairs, P):
    model.eval()
    head = torch.tensor(pairs[:, 1], dtype=torch.long, device=DEVICE) + P
    tail = torch.tensor(pairs[:, 0], dtype=torch.long, device=DEVICE)
    r    = torch.zeros(len(head), dtype=torch.long, device=DEVICE)
    _, attn = model(p_ten, d_ten, ei_pd, nm_pd, head, tail, r, return_attn=True)
    return attn.cpu().numpy()


def collect_residue_attention(model, p_ten, d_ten, ei_pd, nm_pd,
                               pairs, P, prot_int,
                               n_finetune=300, lr=1e-3):
    """Fine-tune model.seq_attn post-hoc, then collect per-residue attention.

    seq_attn is trained to reconstruct the RGCN protein embedding from
    drug-aware sequence attention (independent of main scoring path).
    Returns a dict  {prot_idx: alpha_array (L,)}  for unique proteins
    in `pairs`.

    Parameters
    ----------
    prot_int : np.ndarray  shape (P, PROT_MAX_LEN)  integer-encoded sequences
    """
    if not hasattr(model, 'seq_attn'):
        return {}

    model.eval()
    with torch.no_grad():
        H = model.encode(p_ten, d_ten, ei_pd, nm_pd)   # (K, hd)

    # ── Fine-tune seq_attn ──────────────────────────────────────
    rng   = np.random.default_rng(SEED)
    n_ft  = min(len(pairs), 512)
    idx_f = rng.permutation(len(pairs))[:n_ft]

    hi_ft = torch.tensor(pairs[idx_f, 1], dtype=torch.long, device=DEVICE) + P
    ti_ft = torch.tensor(pairs[idx_f, 0], dtype=torch.long, device=DEVICE)
    ps_ft = torch.tensor(prot_int[pairs[idx_f, 0]], dtype=torch.long, device=DEVICE)

    prot_target = H[ti_ft].detach()   # RGCN protein embeddings (target)
    drug_query  = H[hi_ft].detach()   # RGCN drug embeddings   (query)

    import torch.nn.functional as _F
    seq_attn = model.seq_attn
    opt_sa   = optim.Adam(seq_attn.parameters(), lr=lr)
    seq_attn.train()
    for _ in range(n_finetune):
        opt_sa.zero_grad()
        _, ctx = seq_attn(ps_ft, drug_query)
        _F.mse_loss(ctx, prot_target).backward()
        opt_sa.step()

    # ── Collect per-residue α for each unique protein ───────────
    seq_attn.eval()
    res_attn = {}
    seen     = set()
    with torch.no_grad():
        for k in range(len(pairs)):
            pi = int(pairs[k, 0])
            di = int(pairs[k, 1])
            if pi in seen:
                continue
            seen.add(pi)
            ps  = torch.tensor(prot_int[pi:pi+1],  dtype=torch.long,  device=DEVICE)
            dq  = H[di + P : di + P + 1].detach()
            alpha, _ = seq_attn(ps, dq)
            # Replace any nan (all-padding edge case) with uniform
            a = alpha[0].cpu().numpy()
            if not np.isfinite(a).all():
                a = np.ones_like(a) / max(a.shape[0], 1)
            res_attn[pi] = a   # (PROT_MAX_LEN,)

    return res_attn


# ════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════
def move_to_device(eis, nms, dev):
    return [e.to(dev) for e in eis], [n.to(dev) for n in nms]


# ════════════════════════════════════════════════════════════════
# Main fold runner
# ════════════════════════════════════════════════════════════════
def run_one_fold(fold_i, ds_name, ids, folds, pa, da, P, D, K, task,
                 lam_ddi=0.3, lam_tti=0.3,
                 do_embs=False, run_prefix="",
                 raw_data=None, use_learned_lambda=False,
                 y_min=None, y_max=None):
    """Train all applicable models for one cross-validation fold.

    Model / dataset matrix
    ----------------------
    Classification  (DrugBank, Enzyme, IC): M1, M2, M3
    Regression      (DAVIS, KIBA)         : M1, M2, M3, M4, M5

    Parameters
    ----------
    raw_data : (prot_int, drug_int, drug_graphs) or None
        Sequence data for RGCN seq_attn.

    Returns
    -------
    results : dict  name → {metrics, pred, lbl, history, stopped}
    shared  : tuple of shared tensors for downstream analysis
    embs    : dict  name → node embedding array  (when do_embs=True)
    extra   : dict  with "layer_embs" and "decoder_attn"
    """
    # ── train / val split ─────────────────────────────────────
    tr_mask = folds != fold_i
    va_mask = folds == fold_i

    tr_ids    = ids[tr_mask];  va_ids   = ids[va_mask]
    tr_pairs  = tr_ids[:, :2].astype(np.int64)
    tr_labels = tr_ids[:, 2].astype(np.float32)
    va_pairs  = va_ids[:, :2].astype(np.int64)
    va_labels = va_ids[:, 2].astype(np.float32)

    _reg_thresh = np.quantile(tr_labels, 0.8)
    pos_pairs = tr_pairs[tr_labels > (0.5 if task == "classification"
                                      else _reg_thresh)]
    neg_pairs = tr_pairs[~(tr_labels > (0.5 if task == "classification"
                                        else _reg_thresh))]

    # ── RGCN adjacency matrices ───────────────────────────────
    print("  Building RGCN adjacency matrices …")
    (ei_p, nm_p, ddi_soft, tti_soft,
     _sim_dd, _sim_tt) = build_adjs(
        da, pa, tr_pairs, tr_labels, P, D, K, task, SIM_THRESHOLD)



    # ── Tensors ───────────────────────────────────────────────
    p_ten  = torch.tensor(pa, dtype=torch.float, device=DEVICE)
    d_ten  = torch.tensor(da, dtype=torch.float, device=DEVICE)
    tr_dev = torch.tensor(tr_pairs,  dtype=torch.long,  device=DEVICE)
    va_dev = torch.tensor(va_pairs,  dtype=torch.long,  device=DEVICE)
    tl_dev = torch.tensor(tr_labels, dtype=torch.float, device=DEVICE)
    vl_dev = torch.tensor(va_labels, dtype=torch.float, device=DEVICE)
    ei_pd, nm_pd   = move_to_device(ei_p, nm_p, DEVICE)
    ddi_soft_d     = ddi_soft.to(DEVICE)
    tti_soft_d     = tti_soft.to(DEVICE)


    # ── Raw sequence / graph data (M4, M5 — regression only) ─
    prot_int_t = drug_int_t = drug_graphs = None
    if raw_data is not None and task == "regression":
        _pi, _di, _dg = raw_data
        if _pi is not None:
            prot_int_t  = _pi    # np.ndarray kept as-is; tensors built per batch
            drug_int_t  = _di
            drug_graphs = _dg

    # ── Model hyper-params ────────────────────────────────────
    pnn_h = [220, [], HIDDEN_DIM, 1]
    dnn_h = [881, [], HIDDEN_DIM, 1]
    gat_h = [HIDDEN_DIM, HIDDEN_DIM, HIDDEN_DIM, 0.2, GAT_HEADS]
    dec_h = [HIDDEN_DIM, DTI_NN_HIDDEN, len(DTI_NN_HIDDEN)]

    # ── Build model list ──────────────────────────────────────
    model_list = []
    


    # M2, M3: RGCN models — run on ALL datasets
    model_list += [
        ("RGCN-DM",
         M2_RGCN_DM(881, 220, HIDDEN_DIM, NUM_RELS,
                    RGCN_LAYERS, DROPOUT, task).to(DEVICE),
         "rgcn_dm"),
        ("RGCN-CX",
         M3_RGCN_CX(881, 220, HIDDEN_DIM, NUM_RELS,
                    RGCN_LAYERS, DROPOUT, task).to(DEVICE),
         "rgcn_cx"),
    ]



    # ── Uncertainty-weighting modules (RGCN models) ───────────
    uw_modules = {}
    if use_learned_lambda:
        for name, m, mtype in model_list:
            if mtype in ("rgcn_dm", "rgcn_cx"):
                UW = UW_DM if mtype == "rgcn_dm" else UW_CX
                uw_modules[name] = UW(n_tasks=3).to(DEVICE)

    # ── Optimisers ────────────────────────────────────────────
    def _make_opt(name, m, mtype):
        params = list(m.parameters())
        if name in uw_modules:
            params += list(uw_modules[name].parameters())
        return optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)

    es   = {n: EarlyStopping(PATIENCE, enabled=USE_EARLY_STOPPING)
            for n, _, _ in model_list}
    opts = {n: _make_opt(n, m, mt) for n, m, mt in model_list}
    hist = {n: {"tr": [], "va": []}  for n, _, _ in model_list}
    done = {n: False                  for n, _, _ in model_list}

    # ── Training loop ─────────────────────────────────────────
    es_status = (f"patience={PATIENCE}" if USE_EARLY_STOPPING
                 else "early-stopping DISABLED")
    print(f"\n  Training (max {EPOCHS} epochs, {es_status}"
          f"{', learned-λ' if use_learned_lambda else ''}) …")

    for epoch in range(1, EPOCHS + 1):
        if all(done.values()):
            break

        for name, m, mtype in model_list:
            if done[name]:
                continue

            # ── M2 / RGCN-DM ─────────────────────────────────
            if mtype == "rgcn_dm":
                lo = train_rgcn_step(
                    m, opts[name], p_ten, d_ten,
                    ei_pd, nm_pd, tr_dev, tl_dev,
                    ei_pd[REL_DDI], ddi_soft_d,
                    ei_pd[REL_TTI], tti_soft_d,
                    P, task, lam_ddi, lam_tti,
                    uw_module=uw_modules.get(name))
                vm, _ = eval_rgcn(
                    m, p_ten, d_ten, ei_pd, nm_pd,
                    va_dev, vl_dev, P, task,
                    y_min=y_min, y_max=y_max)

            # ── M3 / RGCN-CX ─────────────────────────────────
            elif mtype == "rgcn_cx":
                lo = train_rgcn_step(
                    m, opts[name], p_ten, d_ten,
                    ei_pd, nm_pd, tr_dev, tl_dev,
                    ei_pd[REL_DDI], ddi_soft_d,
                    ei_pd[REL_TTI], tti_soft_d,
                    P, task, lam_ddi, lam_tti,
                    uw_module=uw_modules.get(name))
                vm, _ = eval_rgcn(
                    m, p_ten, d_ten, ei_pd, nm_pd,
                    va_dev, vl_dev, P, task,
                    y_min=y_min, y_max=y_max)



            sc = monitor_score(vm, task)
            hist[name]["tr"].append(lo)
            hist[name]["va"].append(sc)
            if es[name].step(sc, m, epoch):
                done[name] = True

        if epoch % 20 == 0 or epoch == 1:
            parts = [f"{n}={hist[n]['va'][-1]:.4f}"
                     for n, _, _ in model_list if hist[n]["va"]]
            print(f"  Ep {epoch:4d}  " + " | ".join(parts))

    # ── Collect results ───────────────────────────────────────
    results = {}
    embs    = {}
    extra   = {"layer_embs": {}, "decoder_attn": {}, "residue_attn": {}}

    for name, m, mtype in model_list:
        es[name].restore(m)
        ep_stop = es[name].stopped or EPOCHS
        print(f"  [{name}] best ep {ep_stop}", end="")

        if name in uw_modules:
            w = uw_modules[name].effective_weights()
            print(f"  UW weights: DTI={w[0]:.3f} DDI={w[1]:.3f} TTI={w[2]:.3f}",
                  end="")
        print()

        save_name = f"{name}_{ds_name}_fold{fold_i+1}.pth"
        if run_prefix:
            save_name = f"{run_prefix}_" + save_name
        torch.save(es[name].best_state,
                   os.path.join(SAVE_DIR, "models", save_name))

        # ── Final evaluation ──────────────────────────────────
        if mtype in ("rgcn_dm", "rgcn_cx"):
            vm, bp = eval_rgcn(
                m, p_ten, d_ten, ei_pd, nm_pd, va_dev, vl_dev, P, task,
                y_min=y_min, y_max=y_max)
            bl = vl_dev
            if do_embs:
                with torch.no_grad():
                    embs[name] = m.encode(
                        p_ten, d_ten, ei_pd, nm_pd).cpu().numpy()
                extra["layer_embs"][name]  = get_layer_embeddings(
                    m, p_ten, d_ten, ei_pd, nm_pd)
                extra["decoder_attn"][name] = collect_decoder_attention(
                    m, p_ten, d_ten, ei_pd, nm_pd, va_pairs, P)
                # Per-residue attention (regression datasets with prot_int)
                if task == "regression" and prot_int_t is not None:
                    extra["residue_attn"][name] = collect_residue_attention(
                        m, p_ten, d_ten, ei_pd, nm_pd,
                        va_pairs, P, prot_int_t)



        # Un-normalise stored pred/lbl so scatter plots use the original scale
        if task == "regression" and y_min is not None and y_max is not None:
            scale = float(y_max - y_min)
            bp = bp.detach() * scale + float(y_min)
            if torch.is_tensor(bl):
                bl = bl.detach() * scale + float(y_min)
            else:
                bl = np.asarray(bl, dtype=np.float32) * scale + float(y_min)

        results[name] = {
            "metrics": vm,
            "pred"   : bp.cpu(),
            "lbl"    : bl.cpu() if torch.is_tensor(bl) else bl,
            "history": hist[name],
            "stopped": ep_stop,
        }

    shared = (ei_pd, nm_pd, p_ten, d_ten, va_pairs, va_labels,
              vl_dev, None, None)
    return results, shared, embs, extra
