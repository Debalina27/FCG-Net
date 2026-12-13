"""Graph neural features (SIGN) for the hybrid FRS, and a SIGN-MLP GNN baseline.

SIGN (Frasca, Rossi et al., 2020) is a scalable graph neural network: it first
averages each node's features over its neighbours (1 hop, 2 hops, ...), then
learns on the averaged features. The averaging needs only sparse matrix
products, so it runs on millions of nodes without a GPU.

    H_0 = X,   H_k = A_hat @ H_{k-1},   A_hat = D^-1 A   (row-normalised)

The averaging uses no labels, so the features can go into FRS without
leaking any answer.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer


def propagate(A, X, hops=2, names=None):
    """Return [A_hat X, A_hat^2 X, ...] as a DataFrame (neighbour averages)."""
    B = A.copy().tocsr()
    B.data[:] = 1.0
    deg = np.asarray(B.sum(axis=1)).ravel()
    Ahat = sp.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)) @ B
    X = np.asarray(X, dtype=np.float32)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X).astype(np.float32)
    names = names or [f"f{k}" for k in range(X.shape[1])]
    out, H = {}, X
    for k in range(1, hops + 1):
        H = (Ahat @ H).astype(np.float32)
        for j, nm in enumerate(names):
            out[f"nbr{k}_{nm}"] = H[:, j]
    return pd.DataFrame(out)


def sign_mlp(P, y, tr, va, hidden=(64, 32), seed=42, max_train=300000):
    """GNN baseline: an MLP trained on [X, A_hat X, A_hat^2 X] (SIGN).

    Inputs are rank-scaled with training rows only. Early stopping uses a slice
    of the training rows. On very large data, training uses all fraud cases and a
    random sample of the other training rows (max_train in total).
    Returns predicted fraud probability for every node.
    """
    P = np.asarray(P, dtype=np.float32)
    P = np.where(np.isnan(P), np.nanmedian(P[tr], axis=0), P)
    q = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=200000,
                            random_state=seed).fit(P[tr])
    Z = q.transform(P).astype(np.float32)
    m = MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-4, batch_size=1024, learning_rate_init=1e-3,
                      max_iter=60, early_stopping=True, validation_fraction=0.1, n_iter_no_change=6,
                      random_state=seed)
    idx = np.flatnonzero(tr)
    if len(idx) > max_train:   # keep every fraud case and a random sample of the rest (speed)
        rng = np.random.default_rng(seed)
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        idx = np.r_[pos, rng.choice(neg, max_train - len(pos), replace=False)]
    m.fit(Z[idx], y[idx])
    p = m.predict_proba(Z)[:, 1]
    return p, average_precision_score(y[va], p[va])
