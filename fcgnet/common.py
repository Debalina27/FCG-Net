"""Shared pieces: splits, scaling, FRS model, FCG weights, metrics."""
import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import train_test_split

from .config import SEED

# ---------------------------------------------------------------- splits

def stratified_split(y, seed=SEED, sizes=(0.70, 0.15, 0.15)):
    """Random 70/15/15 split that keeps the label rate the same in each part."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=1 - sizes[0], stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=sizes[2] / (sizes[1] + sizes[2]),
                              stratify=np.asarray(y)[rest], random_state=seed)
    split = np.empty(len(y), dtype=object)
    split[tr], split[va], split[te] = "train", "validation", "test"
    return split


def time_split(t, sizes=(0.70, 0.15, 0.15)):
    """Oldest 70% train, next 15% validation, newest 15% test."""
    order = np.argsort(np.asarray(t), kind="stable")
    n = len(order)
    a, b = int(sizes[0] * n), int((sizes[0] + sizes[1]) * n)
    split = np.empty(n, dtype=object)
    split[order[:a]], split[order[a:b]], split[order[b:]] = "train", "validation", "test"
    return split


def masks(split):
    split = np.asarray(split)
    return split == "train", split == "validation", split == "test"

# ---------------------------------------------------------------- scaling

def oriented_minmax(df, good, bad, fit_mask):
    """Scale each column to 0..1 using training rows only.

    `good` columns: higher value = safer borrower. `bad` columns are flipped so
    that for every output column higher = safer. Missing values get the
    training median.
    """
    X = df[good + bad].astype(float).copy()
    for c in X.columns:
        med = X.loc[fit_mask, c].median()
        X[c] = X[c].fillna(med)
        lo, hi = X.loc[fit_mask, c].quantile(0.01), X.loc[fit_mask, c].quantile(0.99)
        X[c] = ((X[c] - lo) / (hi - lo)).clip(0, 1) if hi > lo else 0.5
        if c in bad:
            X[c] = 1 - X[c]
    return X

# ---------------------------------------------------------------- score parts

def fixed_score(X):
    """Paper version: plain average of the scaled features (equal weights)."""
    return X.mean(axis=1).values


def learned_score(X, y, tr, va, Cs=(0.01, 0.1, 1, 10)):
    """Learned version: logistic weights on the same scaled features.

    Returns a safety score in 0..1 (1 - predicted risk) and the learned weights.
    C is chosen on the validation set.
    """
    best = None
    for C in Cs:
        m = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr])
        s = average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or s > best[0]:
            best = (s, C, m)
    m = best[2]
    safety = 1 - m.predict_proba(X)[:, 1]
    names = X.columns if hasattr(X, "columns") else range(X.shape[1])
    weights = pd.Series(-m.coef_[0], index=names)  # positive = makes borrower safer
    return safety, weights, best[1]


def fit_frs(X, y, tr, va, leaves=(15, 31, 63), seed=SEED):
    """FRS: gradient boosting risk model. Tree size chosen on validation AP."""
    best = None
    for L in leaves:
        m = HistGradientBoostingClassifier(max_leaf_nodes=L, learning_rate=0.05, max_iter=300,
                                           l2_regularization=1.0, random_state=seed)
        m.fit(X[tr], y[tr])
        s = average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or s > best[0]:
            best = (s, L, m)
    return best[2].predict_proba(X)[:, 1], best[2], best[1]

# ---------------------------------------------------------------- FCG

def select_weights(parts, y, va, step=0.1, min_w=0.0):
    """Pick FCG weights on the validation set (highest AP for catching bad cases).

    parts: dict name -> safety array (higher = safer). Weights sum to 1.
    min_w: smallest weight allowed for each part (0.1 keeps every part in the score).
    """
    names = list(parts)
    S = np.column_stack([parts[k] for k in names])
    grid = np.round(np.arange(0, 1 + 1e-9, step), 6)
    best = None
    for w in itertools.product(grid, repeat=len(names)):
        w = np.array(w)
        if abs(w.sum() - 1) > 1e-9 or (w < min_w - 1e-9).any():
            continue
        ap = average_precision_score(y[va], -(S[va] @ w))
        if best is None or ap > best[0]:
            best = (ap, w)
    return {k: float(v) for k, v in zip(names, best[1].round(2))}


def fcg_score(parts, weights):
    """FCG = sum of weight x safety part. Missing parts are skipped and the
    remaining weights are rescaled so they still sum to 1."""
    names = [k for k in weights if k in parts]
    S = np.column_stack([parts[k] for k in names]).astype(float)
    W = np.array([weights[k] for k in names], dtype=float)
    avail = ~np.isnan(S)
    num = np.nansum(S * W, axis=1)
    den = (avail * W).sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def stack_fcg(parts, y, fit_mask, C=1.0):
    """Calibrated stacking: learn how to join the parts on the validation set.

    Each part (a 0..1 safety score) is turned into log-odds, and a logistic regression
    on these log-odds is fitted on the rows in fit_mask (the validation set). This
    calibrates the parts to one scale and learns their weights together.
    Returns (fcg, weights): fcg = 1 - predicted risk for every row; weights = share of
    each part in the score (negative coefficients, which would mean "safer = riskier",
    are set to 0 before taking shares).
    """
    names = list(parts)
    Z = np.column_stack([np.log(np.clip(parts[k], 1e-4, 1 - 1e-4) / (1 - np.clip(parts[k], 1e-4, 1 - 1e-4)))
                         for k in names])
    m = LogisticRegression(C=C, max_iter=2000).fit(Z[fit_mask], np.asarray(y)[fit_mask])
    fcg = 1 - m.predict_proba(Z)[:, 1]
    raw = np.maximum(-m.coef_[0], 0)
    w = raw / raw.sum() if raw.sum() > 0 else np.full(len(names), 1 / len(names))
    return fcg, {k: round(float(v), 3) for k, v in zip(names, w)}


def to_cibil(fcg):
    """Show the 0..1 FCG score on the 300-900 CIBIL scale."""
    return 300 + 600 * np.asarray(fcg)

# ---------------------------------------------------------------- metrics

def best_f1_threshold(risk_va, y_va):
    p, r, t = precision_recall_curve(y_va, risk_va)
    f = 2 * p * r / (p + r + 1e-12)
    return t[np.argmax(f[:-1])]


def evaluate(risk, y, mask, thr=None):
    """ROC-AUC, AP, F1 (threshold from validation), and bad rate in the riskiest 10%."""
    r, t = np.asarray(risk)[mask], np.asarray(y)[mask]
    ok = ~np.isnan(r)
    r, t = r[ok], t[ok]
    top = r >= np.quantile(r, 0.9)
    out = dict(n=int(len(t)), bad_rate=round(float(t.mean()), 4),
               roc_auc=round(roc_auc_score(t, r), 4), ap=round(average_precision_score(t, r), 4),
               bad_rate_top10=round(float(t[top].mean()), 4))
    if thr is not None:
        out["f1"] = round(f1_score(t, (r >= thr).astype(int)), 4)
    return out


def report(scores, y, split, groups=None):
    """Table of test-set metrics for several risk scores (higher = riskier).

    F1 uses a threshold picked on the validation set.
    groups: optional dict name -> boolean mask to also report sub-groups.
    """
    tr, va, te = masks(split)
    rows = []
    for name, risk in scores.items():
        risk = np.asarray(risk, dtype=float)
        okv = va & ~np.isnan(risk)
        thr = best_f1_threshold(risk[okv], np.asarray(y)[okv])
        for g, gm in ({"all": np.ones(len(y), bool)} | (groups or {})).items():
            m = te & gm & ~np.isnan(risk)
            if m.sum() == 0 or np.asarray(y)[m].min() == np.asarray(y)[m].max():
                continue
            rows.append(dict(score=name, group=g, **evaluate(risk, y, m, thr)))
    return pd.DataFrame(rows)


def bootstrap_diff(y, risk_a, risk_b, mask, metric="ap", n=1000, seed=SEED):
    """Bootstrap 95% interval for metric(b) - metric(a) on the rows in mask."""
    f = average_precision_score if metric == "ap" else roc_auc_score
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y)[mask], np.asarray(risk_a)[mask], np.asarray(risk_b)[mask]
    idx = np.arange(len(y))
    d = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        if y[s].min() == y[s].max():
            continue
        d.append(f(y[s], b[s]) - f(y[s], a[s]))
    return dict(diff=round(float(f(y, b) - f(y, a)), 4), lo=round(float(np.percentile(d, 2.5)), 4),
                hi=round(float(np.percentile(d, 97.5)), 4))
