import torch
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              precision_score, recall_score,
                              accuracy_score, matthews_corrcoef)
from scipy.stats import pearsonr

# Canonical key lists
CLS_KEYS = ["acc", "prec", "rec", "spec", "mcc", "auc", "aupr"]   # 7 metrics
REG_KEYS = ["mse", "rmse", "pcc", "ci"]                            # 4 metrics


# ── helpers ──────────────────────────────────────────────────────
def _to_np(x):
    if torch.is_tensor(x):
        return x.cpu().detach().numpy()
    return np.asarray(x)


def concordance_index(yt, yp):
    yp = _to_np(yp); yt = _to_np(yt)
    n = len(yt); c = 0.0; p = 0.0
    for i in range(n):
        diff_t = yt[i] - yt[i+1:]
        diff_p = yp[i] - yp[i+1:]
        valid  = np.abs(diff_t) > 1e-6
        p     += valid.sum()
        if valid.any():
            c += ((diff_t[valid] * diff_p[valid]) > 0).sum()
            c += 0.5 * (np.abs(diff_p[valid]) < 1e-9).sum()
    return c / p if p > 0 else 0.5


# ── task-specific metric functions ──────────────────────────────
def cls_metrics(prob, labels) -> dict:
    """Return the 7 classification metrics (CLS_KEYS)."""
    prob   = _to_np(prob).astype(np.float32)
    labels = _to_np(labels).astype(np.float32)
    y  = labels.astype(int)
    yh = (prob >= 0.5).astype(int)
    out = {
        "acc" : float(accuracy_score(y, yh)),
        "prec": float(precision_score(y, yh, zero_division=0)),
        "rec" : float(recall_score(y, yh, zero_division=0)),
        "spec": float(recall_score(y, yh, pos_label=0, zero_division=0)),
        "mcc" : float(matthews_corrcoef(y, yh)),
    }
    try:    out["auc"]  = float(roc_auc_score(y, prob))
    except: out["auc"]  = float("nan")
    try:    out["aupr"] = float(average_precision_score(y, prob))
    except: out["aupr"] = float("nan")
    return out


def reg_metrics(pred, labels, y_min=None, y_max=None) -> dict:
    """Return the 4 regression metrics (REG_KEYS).

    If y_min and y_max are provided the predictions and labels are
    de-normalised back to the original affinity scale before computing
    MSE / RMSE so that results are comparable to published numbers.
    PCC and CI are scale-invariant and are unaffected either way.
    """
    pred   = _to_np(pred).astype(np.float32)
    labels = _to_np(labels).astype(np.float32)
    if y_min is not None and y_max is not None:
        scale  = float(y_max - y_min)
        pred   = pred   * scale + float(y_min)
        labels = labels * scale + float(y_min)
    mse  = float(np.mean((pred - labels) ** 2))
    rmse = float(np.sqrt(mse))
    try:    pcc = float(pearsonr(pred, labels)[0])
    except: pcc = float("nan")
    return {"mse": mse, "rmse": rmse, "pcc": pcc,
            "ci": concordance_index(labels, pred)}


# ── unified dispatcher used by all eval functions ────────────────
def all_metrics(pred, labels, task: str, y_min=None, y_max=None) -> dict:
    """Return the task-relevant metrics only.

    Classification → 7 CLS metrics (CLS_KEYS).
    Regression     → 4 REG metrics (REG_KEYS).
    Pass y_min / y_max for regression so MSE/RMSE are on the original
    affinity scale (matching published results).
    """
    if task == "classification":
        return cls_metrics(pred, labels)
    return reg_metrics(pred, labels, y_min=y_min, y_max=y_max)


# ── early-stopping monitor score ─────────────────────────────────
def monitor_score(metrics: dict, task: str) -> float:
    if task == "classification":
        return metrics.get("auc", float("nan"))
    return -metrics.get("rmse", float("nan"))
