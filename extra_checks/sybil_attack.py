"""Fake-rating (sybil) attack on Bitcoin OTC / Alpha.
Design fixed before running: see PREREG_sybil.md in this folder."""
import sys, time, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from fcgnet import common as C, trust as T, trust_baselines as TB
from fcgnet.bitcoin import frs_features
from fcgnet.config import out_path


def attack(d, n, victims, k, seed=42):
    """Add k fake accounts per victim; each gives the victim +10, and the fakes rate each other +10 in a ring."""
    if k == 0:
        return d.copy(), n
    rng = np.random.default_rng(seed)
    tr = d[d.split == "train"]
    t1 = tr.time.max(); t0 = t1 - 0.10 * (t1 - tr.time.min())
    rows, nid = [], n
    for v in victims:
        fakes = np.arange(nid, nid + k); nid += k
        for f in fakes:
            rows.append((f, v))
        if k >= 2:
            for a, b in zip(fakes, np.roll(fakes, -1)):
                rows.append((a, b))
    rows = np.array(rows)
    times = np.sort(rng.uniform(t0, t1, len(rows))).astype(np.int64)
    fk = pd.DataFrame({"i": rows[:, 0], "j": rows[:, 1], "rating": 10, "time": times, "split": "train"})
    fk["trust"] = 1.0
    fk["source"], fk["target"] = -fk.i, -fk.j
    out = pd.concat([d, fk[d.columns]], ignore_index=True)
    return out, nid


def build(d, n_all, n):
    """All per-user parts on (possibly attacked) ratings; returns rows of the n original users."""
    U, A = T.user_table(d, n_all)
    X = np.column_stack([T.minmax(np.log1p(U[c].values)) for c in ["degree", "clustering", "pagerank", "density"]])
    tc = T.TrustCompletion(d, A, X, signed=True).fit_bias().fit(((1.0, 0.1, 1.0),), max_it=300, verbose=False)
    RT = tc.received_trust()
    F = frs_features(U, A, RT).iloc[:n].reset_index(drop=True)
    Uo, RTo = U.iloc[:n].reset_index(drop=True), RT.iloc[:n].reset_index(drop=True)
    BL = TB.baseline_table(d, n_all).iloc[:n].reset_index(drop=True)
    P = pd.DataFrame({"ats": T.ats_score(Uo), "gts": T.gts_score(RTo, Uo),
                      "fg_goodness": BL.fg_goodness.values, "rev2_goodness": BL.rev2_goodness.values})
    return F, P, Uo


def frs_clean_vs_attacked(Xc, Xa, y, seed=42):
    pc, pa = np.zeros(len(y)), np.zeros(len(y))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    for a, b in cv.split(Xc, y):
        m = HistGradientBoostingClassifier(max_leaf_nodes=8, min_samples_leaf=20, learning_rate=0.05,
                                           max_iter=200, random_state=seed).fit(Xc[a], y[a])
        pc[b] += m.predict_proba(Xc[b])[:, 1] / 5
        pa[b] += m.predict_proba(Xa[b])[:, 1] / 5
    return pc, pa


def parts_of(P, frs):
    return {"ats": P.ats.values, "gts": P.gts.values, "safe": 1 - frs}


def run(name, ks=(2, 5, 10), n_rep=200):
    t0 = time.time()
    d, users = T.load_bitcoin(name); n = len(users)
    Fc, Pc, Uc = build(d, n, n)
    e = Uc.eligible.values; y = Uc.fraud.values[e].astype(int)
    victims = np.where(e & (Uc.fraud.values == 1))[0]
    print(f"{name}: {e.sum()} labelled, {len(victims)} fraud; clean built {time.time()-t0:.0f}s", flush=True)
    rows = []
    for k in ks:
        da, na = attack(d, n, victims, k)
        Fa, Pa, _ = build(da, na, n)
        pc, pa = frs_clean_vs_attacked(Fc.values[e], Fa.values[e], y)
        sc = {"FRS": (pc, pa), "GTS": (1 - Pc.gts.values[e], 1 - Pa.gts.values[e]),
              "ATS": (1 - Pc.ats.values[e], 1 - Pa.ats.values[e]),
              "FG goodness": (-Pc.fg_goodness.values[e], -Pa.fg_goodness.values[e]),
              "REV2 goodness": (-Pc.rev2_goodness.values[e], -Pa.rev2_goodness.values[e])}
        partc, parta = parts_of(Pc[e], pc), parts_of(Pa[e], pa)
        rng = np.random.RandomState(0)
        for r in range(n_rep):
            v, t = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=rng.randint(1 << 30))
            va = np.zeros(len(y), bool); va[v] = True
            w = C.select_weights(partc, y, va, min_w=0.1)
            s2 = dict(sc, FCG=(-C.fcg_score(partc, w), -C.fcg_score(parta, w)))
            for s, (rc, ra) in s2.items():
                rows.append(dict(dataset=name, k=k, rep=r, score=s,
                                 auc_clean=roc_auc_score(y[t], rc[t]), auc_attacked=roc_auc_score(y[t], ra[t]),
                                 ap_clean=average_precision_score(y[t], rc[t]),
                                 ap_attacked=average_precision_score(y[t], ra[t])))
        print(f"  k={k} done {time.time()-t0:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    R["auc_drop"] = R.auc_clean - R.auc_attacked
    R["ap_drop"] = R.ap_clean - R.ap_attacked
    g = R.groupby(["dataset", "k", "score"], sort=False)
    S = g[["auc_clean", "auc_attacked", "auc_drop", "ap_clean", "ap_attacked", "ap_drop"]].mean().round(4)
    S["auc_drop_low"] = g.auc_drop.quantile(0.025).round(4)
    S["auc_drop_high"] = g.auc_drop.quantile(0.975).round(4)
    S = S.reset_index()
    print(S.to_string(), flush=True)
    return R, S


if __name__ == "__main__":
    name = sys.argv[1]
    R, S = run(name)
    S.to_csv(out_path(f"sybil_attack_{name}.csv"), index=False)
