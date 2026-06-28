"""
trainers/train_rgcn.py
======================
Train / eval steps shared by M2_RGCN_DM and M3_RGCN_CX.

Works for both classification and regression, with optional
uncertainty-weighted (Kendall 2018) multi-task loss.

Zero cross-over: does not import from models.py or other trainers.
"""

import numpy as np
import torch
import torch.nn.functional as F

from config import DEVICE
from metrics import all_metrics


def _safe_bce(pred, lbl):
    """Numerically-safe BCE that bypasses the CUDA Loss.cu assertion.

    F.binary_cross_entropy hard-crashes on GPU if any value is outside [0,1]
    OR is NaN/Inf (which can occur from RGCN soft-label boundaries).
    We avoid the CUDA kernel entirely by computing BCE manually.
    """
    pred = torch.nan_to_num(pred, nan=0.5, posinf=0.9999, neginf=1e-6)
    pred = pred.clamp(1e-7, 1.0 - 1e-7)
    lbl  = lbl.clamp(0.0, 1.0)
    return -(lbl * pred.log() + (1.0 - lbl) * (1.0 - pred).log()).mean()


def get_loss_fn(task):
    return _safe_bce if task == "classification" else F.mse_loss


def train_rgcn_step(model, opt, p_ten, d_ten, ei, nm,
                    tr_pairs, tr_lbl,
                    ddi_ei, ddi_soft,
                    tti_ei, tti_soft,
                    P, task, lam_ddi, lam_tti,
                    max_aux_edges=50_000,
                    uw_module=None):
    """One gradient step for an RGCN model (M2 or M3).

    Drug = head entity (index P + d_idx), Protein = tail entity (p_idx).
    When uw_module is not None, task weights are learned via homoscedastic
    uncertainty (Kendall et al. 2018).
    """
    model.train()
    opt.zero_grad()
    loss_fn = get_loss_fn(task)

    # ── DTI loss ─────────────────────────────────────────────────
    head = tr_pairs[:, 1] + P          # drug index
    tail = tr_pairs[:, 0]              # protein index
    r    = torch.zeros(len(head), dtype=torch.long, device=DEVICE)

    pred     = model(p_ten, d_ten, ei, nm, head, tail, r)
    lbl_dti  = tr_lbl.detach()
    if task == "classification":
        lbl_dti = lbl_dti.clamp(0.0, 1.0)
    loss_dti = loss_fn(pred, lbl_dti)

    # ── DDI auxiliary loss ────────────────────────────────────────
    loss_ddi = torch.tensor(0.0, device=DEVICE)
    if ddi_ei.shape[1] > 0 and (lam_ddi > 0 or uw_module is not None):
        idx   = torch.randperm(ddi_ei.shape[1], device=DEVICE)[:max_aux_edges]
        r_ddi = torch.ones(len(idx), dtype=torch.long, device=DEVICE)
        p_ddi = model(p_ten, d_ten, ei, nm,
                      ddi_ei[0][idx], ddi_ei[1][idx], r_ddi)
        loss_ddi = loss_fn(p_ddi, ddi_soft[idx].detach().clamp(0.0, 1.0))

    # ── TTI auxiliary loss ────────────────────────────────────────
    loss_tti = torch.tensor(0.0, device=DEVICE)
    if tti_ei.shape[1] > 0 and (lam_tti > 0 or uw_module is not None):
        idx   = torch.randperm(tti_ei.shape[1], device=DEVICE)[:max_aux_edges]
        r_tti = torch.full((len(idx),), 2, dtype=torch.long, device=DEVICE)
        p_tti = model(p_ten, d_ten, ei, nm,
                      tti_ei[0][idx], tti_ei[1][idx], r_tti)
        loss_tti = loss_fn(p_tti, tti_soft[idx].detach().clamp(0.0, 1.0))

    # ── Combine ───────────────────────────────────────────────────
    if uw_module is not None:
        loss = uw_module(loss_dti, loss_ddi, loss_tti)
    else:
        loss = loss_dti + lam_ddi * loss_ddi + lam_tti * loss_tti

    loss.backward()
    opt.step()
    return loss.item()


@torch.no_grad()
def eval_rgcn(model, p_ten, d_ten, ei, nm, va_pairs, va_lbl, P, task,
              y_min=None, y_max=None):
    """Evaluate an RGCN model (M2 or M3).

    Returns
    -------
    metrics : dict
    pred    : Tensor (N,)
    """
    model.eval()
    head = torch.tensor(va_pairs[:, 1], dtype=torch.long, device=DEVICE) + P
    tail = torch.tensor(va_pairs[:, 0], dtype=torch.long, device=DEVICE)
    r    = torch.zeros(len(head), dtype=torch.long, device=DEVICE)
    pred = model(p_ten, d_ten, ei, nm, head, tail, r)
    m    = all_metrics(pred, va_lbl, task, y_min=y_min, y_max=y_max)
    return m, pred
