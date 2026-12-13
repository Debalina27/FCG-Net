"""Task D: does completed trust help fraud detection more when trust is sparser?
Design fixed before running: keep 10%, 25%, 50% or 100% of the training ratings (seed 0; validation and
test ratings unchanged), rebuild every part with the main settings, and compare FCG built with completed
trust against FCG built with observed trust only, over 200 repeated 50/50 validation/test splits
(grid weights, min weight 0.1), for the future label and the REV2 label."""
import sys, time, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from fcgnet import trust as T, bitcoin as B, common as C
from fcgnet.config import out_path

FRACS = (0.10, 0.25, 0.50, 1.00)

def one(name, frac, seed=0, n_rep=200):
    d, users = T.load_bitcoin(name)
    n = len(users)
    if frac < 1:
        rng = np.random.default_rng(seed)
        tr_idx = np.flatnonzero(d.split.values == "train")
        drop = rng.choice(tr_idx, size=int(round((1 - frac) * len(tr_idx))), replace=False)
        d = d.drop(index=drop).reset_index(drop=True)
    U, A = T.user_table(d, n)
    X = np.column_stack([T.minmax(np.log1p(U[c].values)) for c in ["degree", "clustering", "pagerank", "density"]])
    tc = T.TrustCompletion(d, A, X, signed=True).fit_bias().fit(((1.0, 0.1, 1.0),), max_it=300, verbose=False)
    RT, RO = tc.received_trust(), T.observed_trust(d, n)
    U["ats"] = T.ats_score(U)
    U["gts"], U["gts_observed"] = T.gts_score(RT, U), T.gts_score(RO, U)
    F_obs, F_tc = B.frs_features(U, A, RO), B.frs_features(U, A, RT)
    tr = d[d.split == "train"]
    in_train = np.zeros(n, bool)
    in_train[np.unique(np.r_[tr.i.values, tr.j.values])] = True
    rows = []
    for lab in ("future", "rev2"):
        if lab == "future":
            e, yall = U.eligible.values, U.fraud.values
        else:
            r2 = B.rev2_labels(name, users)
            e, yall = (r2 >= 0) & in_train, r2
        y = yall[e].astype(int)
        if y.sum() < 10:
            rows.append(dict(network=name, fraction=frac, label=lab, users=len(y), fraud=int(y.sum()), note="too few fraud"))
            continue
        frs_o, frs_c = B.frs_cv(F_obs[e].values, y), B.frs_cv(F_tc[e].values, y)
        Ue = U[e]
        P_obs = {"ats": Ue.ats.values, "gts": Ue.gts_observed.values, "safe": 1 - frs_o}
        P_tc = {"ats": Ue.ats.values, "gts": Ue.gts.values, "safe": 1 - frs_c}
        rr = np.random.RandomState(0)
        da, ao, ac = [], [], []
        for r in range(n_rep):
            v, t = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=rr.randint(1 << 30))
            va = np.zeros(len(y), bool); va[v] = True
            so = C.fcg_score(P_obs, C.select_weights(P_obs, y, va, min_w=0.1))
            sc = C.fcg_score(P_tc, C.select_weights(P_tc, y, va, min_w=0.1))
            a_o, a_c = roc_auc_score(y[t], -so[t]), roc_auc_score(y[t], -sc[t])
            ao.append(a_o); ac.append(a_c); da.append(a_c - a_o)
        da = np.array(da)
        rows.append(dict(network=name, fraction=frac, label=lab, users=len(y), fraud=int(y.sum()),
                         train_ratings=len(tr), auc_observed=np.mean(ao), auc_completed=np.mean(ac),
                         gain=da.mean(), gain_low=np.quantile(da, 0.025), gain_high=np.quantile(da, 0.975),
                         wins=(da > 0).mean()))
    return rows

if __name__ == "__main__":
    nets = sys.argv[1:] or ["alpha", "otc"]
    allrows = []
    for name in nets:
        for frac in FRACS:
            t0 = time.time()
            allrows += one(name, frac)
            pd.DataFrame(allrows).to_csv(out_path(f"sparsity_fraud_{'_'.join(nets)}.csv"), index=False)
            print(name, frac, f"{time.time()-t0:.0f}s", flush=True)
