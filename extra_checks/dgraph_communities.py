"""Fraud intelligence on DGraphFin: rank Leiden communities by predicted risk (idea from the AML paper).

Design fixed before running:
- Leiden (modularity, seed 42) on the undirected contact network of all 3.7M users.
- Risk of a user = the hybrid FRS score (the fusion FRS was planned, but it equals the hybrid FRS in test AP
  and its all-user scores were lost to an out-of-memory stop, so the paper's main hybrid FRS is used); training users are left out of the ranking (their scores are fitted
  on their own labels), so only validation, test and background users rank a community.
- Communities with at least 10 members and at least one test-labelled member are ranked by the mean risk of
  their non-training members. Report the fraud rate among test-labelled members of the top 10, 25, 50 and 100
  communities, against the test base rate, and a high-risk tier (test users above the threshold that maximises
  validation F1)."""
import numpy as np, pandas as pd, igraph as ig, leidenalg as la
from sklearn.metrics import precision_recall_curve
import gc
from fcgnet import dgraph, common as C, network as N, graph as G
from fcgnet.config import out_path

X, y, A, split, E = dgraph.load_dgraph()
tr, va, te = C.masks(split)
lab = y >= 0; yy = np.where(lab, y, 0)
F = N.cna_features(A, fraud_train=((y == 1) & tr).astype(float))
base = pd.concat([X, F[["degree"]]], axis=1)
S = G.propagate(A, base.values, hops=2, names=list(base.columns))
H = pd.concat([X, E, F, S], axis=1).astype("float32"); del S, base, F; gc.collect()
_, model, L = C.fit_frs(H[lab], yy[lab], tr[lab], va[lab], leaves=(31, 63))
risk = np.concatenate([model.predict_proba(H.iloc[i:i + 500000])[:, 1] for i in range(0, len(H), 500000)])
del H; gc.collect()
np.save(out_path("dgraphfin_hybrid_risk_all.npy"), risk.astype(np.float32))
print("risk ready, leaves", L, flush=True)
U = A.tocoo(); keep = U.row < U.col
g = ig.Graph(n=A.shape[0], edges=np.c_[U.row[keep], U.col[keep]].tolist(), directed=False)
part = la.find_partition(g, la.ModularityVertexPartition, seed=42)
comm = np.asarray(part.membership)
print("communities", len(part), "modularity", round(part.modularity, 3), flush=True)
d = pd.DataFrame({"c": comm, "risk": risk, "tr": tr, "te_lab": te & (y >= 0), "fraud": (y == 1) & te})
size = d.groupby("c").size()
rank_risk = d[~d.tr].groupby("c").risk.mean()
nte = d.groupby("c").te_lab.sum(); nfr = d.groupby("c").fraud.sum()
T = pd.DataFrame({"size": size, "mean_risk": rank_risk, "test_labelled": nte, "test_fraud": nfr}).dropna()
T = T[(T["size"] >= 10) & (T.test_labelled >= 1)].sort_values("mean_risk", ascending=False)
base = (y[te] == 1).mean()
rows = []
for k in (10, 25, 50, 100):
    t = T.head(k)
    rate = t.test_fraud.sum() / t.test_labelled.sum()
    rows.append(dict(top_k=k, test_labelled=int(t.test_labelled.sum()), test_fraud=int(t.test_fraud.sum()),
                     fraud_rate=round(rate, 4), lift=round(rate / base, 2)))
p, r, th = precision_recall_curve(y[va], risk[va]); f1 = 2 * p * r / np.maximum(p + r, 1e-12)
thr = th[np.argmax(f1[:-1])]
hi = te & (risk >= thr)
rows.append(dict(top_k="high tier (test users above validation-F1 threshold)", test_labelled=int(hi.sum()),
                 test_fraud=int((y[hi] == 1).sum()), fraud_rate=round((y[hi] == 1).mean(), 4),
                 lift=round((y[hi] == 1).mean() / base, 2)))
R = pd.DataFrame(rows); R["base_rate"] = round(base, 4)
R.to_csv(out_path("dgraphfin_communities.csv"), index=False)
pd.Series({"communities": len(part), "modularity": round(part.modularity, 4), "ranked": len(T),
           "threshold": float(thr)}).to_csv(out_path("dgraphfin_communities_settings.csv"), header=False)
print(R.to_string())
