"""Adaptive (camouflage) fake-rating attack and FRS hardening on Bitcoin OTC / Alpha.
Design fixed before running: see PREREG_sybil_adaptive.md in this folder."""
import sys, time, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from fcgnet import common as C, trust as T
from fcgnet.bitcoin import frs_features
from fcgnet.config import out_path
from extra_checks.sybil_attack import attack as attack_naive

TRUST_TOKENS = ("trust_mean", "trust_spread", "trusted_share")


def attack_adaptive(d, n, victims, k, m=5, seed=42):
    """Camouflage attack: fakes copy honest behaviour. No labels or model are used."""
    rng = np.random.default_rng(seed)
    tr = d[d.split == "train"]
    t1 = tr.time.max(); t0 = t1 - 0.10 * (t1 - tr.time.min())
    g = tr.groupby("j").rating.agg(["count", "mean"])
    g = g[g["count"] >= 5]
    well = g.index[g["mean"] >= g["mean"].quantile(0.75)]
    pool_vic = tr.rating.values[np.isin(tr.j.values, well)]
    pool_all = tr.rating.values
    targets = np.unique(tr.j.values)
    rows, nid = [], n
    for v in victims:
        fakes = np.arange(nid, nid + k); nid += k
        for f in fakes:
            rows.append((f, v, rng.choice(pool_vic)))
            tg = rng.choice(targets[targets != v], size=m, replace=False)
            for x in tg:
                rows.append((f, x, rng.choice(pool_all)))
        if k >= 2:
            for a, b in zip(fakes, np.roll(fakes, -1)):
                rows.append((a, b, rng.choice(pool_all)))
    rows = np.array(rows)
    times = np.sort(rng.uniform(t0, t1, len(rows))).astype(np.int64)
    fk = pd.DataFrame({"i": rows[:, 0], "j": rows[:, 1], "rating": rows[:, 2], "time": times, "split": "train"})
    fk["trust"] = (fk.rating + 10) / 20.0
    fk["source"], fk["target"] = -fk.i, -fk.j
    return pd.concat([d, fk[d.columns]], ignore_index=True), nid


def build(d, n_all, n):
    U, A = T.user_table(d, n_all)
    X = np.column_stack([T.minmax(np.log1p(U[c].values)) for c in ["degree", "clustering", "pagerank", "density"]])
    tc = T.TrustCompletion(d, A, X, signed=True).fit_bias().fit(((1.0, 0.1, 1.0),), max_it=300, verbose=False)
    RT = tc.received_trust()
    F = frs_features(U, A, RT).iloc[:n].reset_index(drop=True)
    Uo, RTo = U.iloc[:n].reset_index(drop=True), RT.iloc[:n].reset_index(drop=True)
    return F, np.asarray(T.ats_score(Uo)), np.asarray(T.gts_score(RTo, Uo)), Uo


def frs_modes(F_clean, F_train_att, F_eval, y, seed=42):
    """Out-of-fold FRS for three variants. F_eval: scenario -> feature matrix (includes 'clean')."""
    cols = list(F_clean.columns)
    keep = [i for i, c in enumerate(cols) if not any(t in c for t in TRUST_TOKENS)]
    Xc, Xt = F_clean.values, F_train_att.values
    ev = {k: v.values for k, v in F_eval.items()}
    out = {md: {k: np.zeros(len(y)) for k in ev} for md in ("std", "aug", "notrust")}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    mk = lambda: HistGradientBoostingClassifier(max_leaf_nodes=8, min_samples_leaf=20, learning_rate=0.05,
                                                max_iter=200, random_state=seed)
    for a, b in cv.split(Xc, y):
        m = {"std": mk().fit(Xc[a], y[a]),
             "aug": mk().fit(np.vstack([Xc[a], Xt[a]]), np.r_[y[a], y[a]]),
             "notrust": mk().fit(Xc[a][:, keep], y[a])}
        for md in m:
            for k, X in ev.items():
                Z = X[b][:, keep] if md == "notrust" else X[b]
                out[md][k][b] += m[md].predict_proba(Z)[:, 1] / 5
    return out, [cols[i] for i in keep]


def run(name, n_rep=200):
    t0 = time.time()
    d, users = T.load_bitcoin(name); n = len(users)
    Fc, atsc, gtsc, Uc = build(d, n, n)
    e = Uc.eligible.values; fr = Uc.fraud.values
    y = fr[e].astype(int); victims = np.where(e & (fr == 1))[0]
    print(f"{name}: {e.sum()} labelled, {len(victims)} fraud; clean built {time.time()-t0:.0f}s", flush=True)
    sc = {"clean": (Fc, atsc, gtsc)}
    d7, n7 = attack_naive(d, n, victims, 5, seed=7); F7, *_ = build(d7, n7, n)
    print(f"  naive train-aug graph built {time.time()-t0:.0f}s", flush=True)
    for label, fn, k, seed in [("naive5", attack_naive, 5, 42), ("adaptive5", attack_adaptive, 5, 42),
                               ("adaptive10", attack_adaptive, 10, 42)]:
        da, na = fn(d, n, victims, k, seed=seed)
        sc[label] = build(da, na, n)[:3]
        print(f"  {label} built {time.time()-t0:.0f}s", flush=True)
    F_eval = {k: v[0].iloc[np.where(e)[0]] for k, v in sc.items()}
    frs, kept = frs_modes(Fc.iloc[np.where(e)[0]], F7.iloc[np.where(e)[0]], F_eval, y)
    print(f"  FRS done {time.time()-t0:.0f}s; notrust keeps {len(kept)} of {Fc.shape[1]} features", flush=True)
    ats = {k: v[1][e] for k, v in sc.items()}; gts = {k: v[2][e] for k, v in sc.items()}
    rows = []
    rng = np.random.RandomState(0)
    for r in range(n_rep):
        v, t = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=rng.randint(1 << 30))
        va = np.zeros(len(y), bool); va[v] = True
        W = {md: C.select_weights({"ats": ats["clean"], "gts": gts["clean"], "safe": 1 - frs[md]["clean"]},
                                  y, va, min_w=0.1) for md in frs}
        for s in sc:
            risk = {"ATS": 1 - ats[s], "GTS": 1 - gts[s]}
            for md, nm in [("std", "FRS-std"), ("aug", "FRS-aug"), ("notrust", "FRS-notrust")]:
                risk[nm] = frs[md][s]
                parts = {"ats": ats[s], "gts": gts[s], "safe": 1 - frs[md][s]}
                risk["FCG-" + md] = -C.fcg_score(parts, W[md])
            for nm, rk in risk.items():
                rows.append(dict(dataset=name, scenario=s, rep=r, score=nm, auc=roc_auc_score(y[t], rk[t]),
                                 ap=average_precision_score(y[t], rk[t])))
    R = pd.DataFrame(rows)
    cl = R[R.scenario == "clean"].set_index(["rep", "score"])
    R = R.join(cl[["auc", "ap"]].rename(columns={"auc": "auc_clean", "ap": "ap_clean"}), on=["rep", "score"])
    R["auc_drop"] = R.auc_clean - R.auc; R["ap_drop"] = R.ap_clean - R.ap
    g = R.groupby(["dataset", "scenario", "score"], sort=False)
    S = g[["auc_clean", "auc", "auc_drop", "ap_clean", "ap", "ap_drop"]].mean().round(4)
    S["auc_drop_low"] = g.auc_drop.quantile(0.025).round(4); S["auc_drop_high"] = g.auc_drop.quantile(0.975).round(4)
    S = S.reset_index().rename(columns={"auc": "auc_attacked", "ap": "ap_attacked"})
    print(S.to_string(), flush=True)
    return S


if __name__ == "__main__":
    name = sys.argv[1]
    run(name).to_csv(out_path(f"sybil_adaptive_{name}.csv"), index=False)
