"""Statistical checks: DeLong test for two correlated ROC-AUCs, Brier score, calibration error."""
import numpy as np
from scipy import stats


def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong(y, risk_a, risk_b):
    """DeLong et al. (1988) test, fast version of Sun & Xu (2014).

    Compares the ROC-AUC of two risk scores on the same cases.
    Returns dict: auc_a, auc_b, diff (b - a), z, p (two-sided).
    """
    y = np.asarray(y).astype(bool)
    S = np.vstack([np.asarray(risk_a, float), np.asarray(risk_b, float)])
    pos, neg = S[:, y], S[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    auc = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = auc[1] - auc[0]
    z = diff / np.sqrt(var) if var > 0 else np.inf
    p = 2 * stats.norm.sf(abs(z))
    return dict(auc_a=round(float(auc[0]), 4), auc_b=round(float(auc[1]), 4), diff=round(float(diff), 4),
                z=round(float(z), 2), p=float(p))


def brier(y, pd_):
    return float(np.mean((np.asarray(pd_) - np.asarray(y)) ** 2))


def ece(y, pd_, bins=10):
    """Expected calibration error: equal-count bins of predicted PD, weighted |mean PD - default rate|."""
    y, p = np.asarray(y, float), np.asarray(pd_, float)
    order = np.argsort(p)
    err = 0.0
    for idx in np.array_split(order, bins):
        err += len(idx) / len(p) * abs(p[idx].mean() - y[idx].mean())
    return float(err)
