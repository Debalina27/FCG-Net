"""DGraphFin: a trained GraphSAGE GNN, cross-fitted into the FRS (idea from the AML paper's fusion).

Design fixed before running:
- GraphSAGE, 2 layers, mean aggregation, hidden size 32, ReLU, full batch on all 3.7M users (background users
  stay in the graph), inputs = the 17 own features + log degree, rank-scaled to a normal on training users.
  Written in NumPy (PyTorch cannot be installed here). Class-weighted cross-entropy on training labels only,
  Adam (lr 0.01), L2 5e-4, up to 300 epochs, early stopping on validation AP (patience 20).
- Cross-fitting: training users split 50/50 (stratified, seed 42); each half's GNN score comes from the model
  trained on the other half; validation and test scores come from a model trained on all training users.
- Fusion FRS = the hybrid FRS features + the cross-fitted GNN score, same gradient boosting and leaf choice.
- Report test ROC-AUC/AP for the ladder and bootstrap AP differences (500 resamples)."""
import time, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from fcgnet import dgraph, common as C, network as N, graph as G
from fcgnet.config import out_path

def adam_update(p, g, st, lr, t, b1=0.9, b2=0.999, eps=1e-8):
    st["m"] = b1 * st["m"] + (1 - b1) * g
    st["v"] = b2 * st["v"] + (1 - b2) * g * g
    mh, vh = st["m"] / (1 - b1 ** t), st["v"] / (1 - b2 ** t)
    p -= lr * mh / (np.sqrt(vh) + eps)

def sage(Z, AZ, Ahat, AhatT, y, fit_idx, va_idx, h=32, lr=0.01, l2=5e-4, epochs=300, patience=20, seed=42):
    rng = np.random.default_rng(seed)
    d = Z.shape[1]
    P = {"W1s": rng.normal(0, np.sqrt(2 / d), (d, h)).astype(np.float32),
         "W1n": rng.normal(0, np.sqrt(2 / d), (d, h)).astype(np.float32),
         "b1": np.zeros(h, np.float32),
         "w2s": rng.normal(0, np.sqrt(1 / h), h).astype(np.float32),
         "w2n": rng.normal(0, np.sqrt(1 / h), h).astype(np.float32),
         "b2": np.zeros(1, np.float32)}
    S = {k: {"m": np.zeros_like(v), "v": np.zeros_like(v)} for k, v in P.items()}
    yf = y[fit_idx].astype(np.float32)
    wpos = (yf == 0).sum() / max((yf == 1).sum(), 1)
    wts = np.where(yf == 1, wpos, 1.0).astype(np.float32); wts /= wts.sum()
    best, bad, bestP = -1, 0, None
    def forward():
        P1 = Z @ P["W1s"] + AZ @ P["W1n"] + P["b1"]
        H1 = np.maximum(P1, 0)
        AH1 = (Ahat @ H1).astype(np.float32)
        logit = H1 @ P["w2s"] + AH1 @ P["w2n"] + P["b2"][0]
        return P1, H1, AH1, logit
    for ep in range(1, epochs + 1):
        P1, H1, AH1, logit = forward()
        pr = 1 / (1 + np.exp(-np.clip(logit[fit_idx], -30, 30)))
        dl = np.zeros(len(Z), np.float32); dl[fit_idx] = wts * (pr - yf)
        g = {"w2s": H1.T @ dl, "w2n": AH1.T @ dl, "b2": np.array([dl.sum()], np.float32)}
        # dH1 = dl w2s^T + (A^T dl) w2n^T is non-zero only on fit users and their neighbours
        adl = (AhatT @ dl).astype(np.float32)
        rows = np.flatnonzero((dl != 0) | (adl != 0))
        dP1 = (np.outer(dl[rows], P["w2s"]) + np.outer(adl[rows], P["w2n"])) * (P1[rows] > 0)
        g["W1s"], g["W1n"], g["b1"] = Z[rows].T @ dP1, AZ[rows].T @ dP1, dP1.sum(0)
        for k in P:
            gg = g[k] + (l2 * P[k] if k[0] == "W" or k[0] == "w" else 0)
            adam_update(P[k], gg.astype(np.float32), S[k], lr, ep)
        ap = average_precision_score(y[va_idx], logit[va_idx])
        if ap > best:
            best, bad, bestP = ap, 0, {k: v.copy() for k, v in P.items()}
        else:
            bad += 1
            if bad >= patience: break
    P.update(bestP)
    logit = forward()[3]
    return 1 / (1 + np.exp(-np.clip(logit, -30, 30))), best, ep

if __name__ == "__main__":
    t0 = time.time()
    X, y, A, split, E = dgraph.load_dgraph()
    tr, va, te = C.masks(split); lab = y >= 0; yy = np.where(lab, y, 0)
    # GNN inputs (computed first, to save memory)
    deg0 = np.asarray(N.binary(A).sum(1)).ravel()
    B0 = np.c_[X.values.astype(np.float32), np.log1p(deg0).astype(np.float32)]
    B0 = np.where(np.isnan(B0), np.nanmedian(B0[tr], axis=0), B0)
    q = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=200000, random_state=42).fit(B0[tr])
    Z = q.transform(B0).astype(np.float32)
    Bn = A.copy().tocsr(); Bn.data[:] = 1.0
    deg = np.asarray(Bn.sum(1)).ravel()
    Ahat = (sp.diags(np.where(deg > 0, 1 / np.maximum(deg, 1), 0)) @ Bn).astype(np.float32).tocsr()
    AhatT = Ahat.T.tocsr()
    AZ = (Ahat @ Z).astype(np.float32)
    tr_idx, va_idx = np.flatnonzero(tr), np.flatnonzero(va)
    f1, f2 = train_test_split(tr_idx, test_size=0.5, stratify=y[tr_idx], random_state=42)
    gnn = np.zeros(len(y), np.float32); log = {}
    pA, apA, eA = sage(Z, AZ, Ahat, AhatT, y, f1, va_idx); gnn[f2] = pA[f2]
    print("fold A", round(apA, 4), eA, f"{time.time()-t0:.0f}s", flush=True)
    pB, apB, eB = sage(Z, AZ, Ahat, AhatT, y, f2, va_idx); gnn[f1] = pB[f1]
    print("fold B", round(apB, 4), eB, f"{time.time()-t0:.0f}s", flush=True)
    pAll, apAll, eAll = sage(Z, AZ, Ahat, AhatT, y, tr_idx, va_idx)
    notr = ~tr; gnn[notr] = pAll[notr]
    print("all", round(apAll, 4), eAll, f"{time.time()-t0:.0f}s", flush=True)
    del Z, AZ, Ahat, AhatT, pA, pB, pAll, B0
    import gc; gc.collect()
    F = N.cna_features(A, fraud_train=((y == 1) & tr).astype(float))
    base = pd.concat([X, F[["degree"]]], axis=1)
    S = G.propagate(A, base.values, hops=2, names=list(base.columns))
    hybrid = pd.concat([X, E, F, S], axis=1).astype("float32")
    del S; gc.collect()
    print("features ready", f"{time.time()-t0:.0f}s", flush=True)
    scores = {}
    for name, M in {"FRS: own features": X, "FRS: + network features": pd.concat([X, E, F], axis=1),
                    "FRS: + SIGN graph features (hybrid)": hybrid}.items():
        p, _, L = C.fit_frs(M[lab].astype("float32"), yy[lab], tr[lab], va[lab], leaves=(31, 63))
        s = np.full(len(y), np.nan); s[lab] = p; scores[name] = s
    scores["GNN: GraphSAGE (trained)"] = np.where(lab, gnn, np.nan)
    fus = hybrid.copy(); fus["gnn_score"] = gnn
    p, model, L = C.fit_frs(fus[lab], yy[lab], tr[lab], va[lab], leaves=(31, 63))
    s = np.full(len(y), np.nan); s[lab] = p; scores["FRS: hybrid + GraphSAGE score (fusion)"] = s
    old = pd.read_csv(out_path("dgraphfin_scores.csv"))
    sm = np.full(len(y), np.nan); sm[lab] = old["GNN baseline: SIGN-MLP"].values; scores["GNN baseline: SIGN-MLP"] = sm
    m = te & lab
    rows = [dict(model=k, roc_auc=roc_auc_score(y[m], v[m]), ap=average_precision_score(y[m], v[m])) for k, v in scores.items()]
    R = pd.DataFrame(rows)
    d1 = C.bootstrap_diff(yy, scores["FRS: + SIGN graph features (hybrid)"], scores["FRS: hybrid + GraphSAGE score (fusion)"], m, metric="ap", n=500)
    d2 = C.bootstrap_diff(yy, scores["GNN: GraphSAGE (trained)"], scores["FRS: hybrid + GraphSAGE score (fusion)"], m, metric="ap", n=500)
    print(R.round(4).to_string()); print("fusion - hybrid AP:", d1); print("fusion - GraphSAGE AP:", d2)
    R.to_csv(out_path("dgraphfin_gnn_results.csv"), index=False)
    pd.Series({"val_ap_foldA": apA, "val_ap_foldB": apB, "val_ap_all": apAll, "epochs": f"{eA},{eB},{eAll}",
               "fusion_leaves": L, "fusion_minus_hybrid_ap": str(d1), "fusion_minus_graphsage_ap": str(d2)}).to_csv(
        out_path("dgraphfin_gnn_settings.csv"), header=False)
    # (scores for every user, used to rank communities, are made by dgraph_communities.py)
    print(f"time {time.time()-t0:.0f}s")
