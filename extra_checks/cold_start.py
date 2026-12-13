"""Cold-start (inductive) trust for users who received no rating in training.
Design fixed before running: see PREREG_cold_start.md in this folder."""
import time, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, average_precision_score
from fcgnet import trust as T
from fcgnet.config import out_path

FEATS = ["n_given", "mean_given", "sd_given", "neg_share_given", "rater_bias", "days_active",
         "months_active", "mean_c_rated", "mean_recv_rated", "out_pagerank", "gave_none"]


def out_pagerank(I, J, n, d=0.85, it=60):
    A = sp.csr_matrix((np.ones(len(I)), (I, J)), shape=(n, n))
    A.data[:] = 1
    out = np.asarray(A.sum(1)).ravel()
    P = sp.diags(1 / np.maximum(out, 1)) @ A
    r = np.full(n, 1 / n)
    for _ in range(it):
        r = (1 - d) / n + d * (P.T @ r + r[out == 0].sum() / n)
    return r


def rater_features(tc):
    tr, n = tc.tr, tc.n
    I, J, Y = tr.i.values, tr.j.values, tr.trust.values
    cut = tr.time.max()
    F = pd.DataFrame(0.0, index=np.arange(n), columns=FEATS)
    g = tr.groupby("i")
    cnt = g.size()
    F.loc[cnt.index, "n_given"] = np.log1p(cnt.values)
    F.loc[cnt.index, "mean_given"] = g.trust.mean().values
    F.loc[cnt.index, "sd_given"] = g.trust.std(ddof=0).values
    F.loc[cnt.index, "neg_share_given"] = g.rating.apply(lambda x: (x < 0).mean()).values
    F.loc[cnt.index, "days_active"] = ((cut - g.time.min()) / 86400).values
    F.loc[cnt.index, "months_active"] = g.time.apply(lambda x: (x // (30 * 86400)).nunique()).values
    F["rater_bias"] = tc.bi
    recv = tr.groupby("j").trust.mean()
    rm = np.full(n, tc.g); rm[recv.index] = recv.values
    tmp = pd.DataFrame({"i": I, "c": tc.bj[J], "r": rm[J]}).groupby("i")
    F.loc[cnt.index, "mean_c_rated"] = tmp.c.mean().values
    F.loc[cnt.index, "mean_recv_rated"] = tmp.r.mean().values
    F["out_pagerank"] = np.log(out_pagerank(I, J, n) * n)
    F["gave_none"] = 1.0
    F.loc[cnt.index, "gave_none"] = 0.0
    return F


def run(name, d, n, B=1000, seed=0):
    t0 = time.time()
    U, A = T.user_table(d, n)
    X = np.column_stack([T.minmax(np.log1p(U[c].values)) for c in ["degree", "clustering", "pagerank", "density"]])
    tc = T.TrustCompletion(d, A, X, signed=True).fit_bias()
    F = rater_features(tc)
    nrec = np.bincount(tc.tr.j.values, minlength=n)
    warm = nrec > 0
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                      l2_regularization=1.0, early_stopping=False, random_state=42)
    m.fit(F.values[warm], tc.bj[warm], sample_weight=nrec[warm])
    c_hat = m.predict(F.values)

    def pred(df, s):
        i, j = df.i.values, df.j.values
        return np.clip(tc.g + tc.bi[i] + s * c_hat[j], 0, 1)

    va = tc.va[nrec[tc.va.j.values] == 0]
    errs = {s: tc.rmse(pred(va, s), va.trust.values) for s in np.round(np.arange(0, 1.01, 0.1), 1)}
    s = float(min(errs, key=errs.get))
    te = tc.te[nrec[tc.te.j.values] == 0].reset_index(drop=True)
    y = te.trust.values
    p_ind, p_pri, p_mean = pred(te, s), pred(te, 0.0), np.full(len(te), tc.g)
    # clustered bootstrap over cold targets
    rng = np.random.default_rng(seed)
    tg = te.j.values
    ut, inv = np.unique(tg, return_inverse=True)
    se_i, se_p = np.bincount(inv, (p_ind - y) ** 2), np.bincount(inv, (p_pri - y) ** 2)
    cn = np.bincount(inv)
    diffs = []
    for _ in range(B):
        k = np.bincount(rng.integers(0, len(ut), len(ut)), minlength=len(ut))
        diffs.append(np.sqrt((k * se_i).sum() / (k * cn).sum()) - np.sqrt((k * se_p).sum() / (k * cn).sum()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    gave = F.gave_none.values[tg] == 0
    neg = (te.rating.values < 0).astype(int)
    rows = []
    for gname, gm in [("all cold", np.ones(len(te), bool)), ("cold, gave ratings", gave), ("cold, fully new", ~gave)]:
        if gm.sum() == 0:
            continue
        for mname, p in [("Inductive (ours)", p_ind), ("Bias prior", p_pri), ("Training mean", p_mean)]:
            r = dict(dataset=name, group=gname, n=int(gm.sum()), targets=int(len(np.unique(tg[gm]))), model=mname,
                     rmse=round(tc.rmse(p[gm], y[gm]), 4))
            if neg[gm].min() != neg[gm].max():
                r["neg_auc"] = round(float(roc_auc_score(neg[gm], -p[gm])), 4)
                r["neg_ap"] = round(float(average_precision_score(neg[gm], -p[gm])), 4)
            rows.append(r)
    R = pd.DataFrame(rows)
    S = dict(dataset=name, shrink=s, val_cold_n=len(va), test_cold_n=len(te), test_share_cold=round(len(te) / len(tc.te), 3),
             rmse_diff=round(tc.rmse(p_ind, y) - tc.rmse(p_pri, y), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
             test_neg_rate_cold=round(neg.mean(), 3), seconds=round(time.time() - t0))
    print(S, flush=True)
    print(R.to_string(), flush=True)
    return R, S


if __name__ == "__main__":
    Rs, Ss = [], []
    for name in ["alpha", "otc"]:
        d, users = T.load_bitcoin(name)
        R, S = run("Bitcoin " + name.upper() if name == "otc" else "Bitcoin Alpha", d, len(users))
        Rs.append(R); Ss.append(S)
    from extra_checks.wiki_rfa import load as load_rfa   # needs data/wiki-RfA.txt.gz
    d, users = load_rfa()
    R, S = run("Wiki-RfA", d, len(users))
    Rs.append(R); Ss.append(S)
    pd.concat(Rs).to_csv(out_path("cold_start_trust.csv"), index=False)
    pd.DataFrame(Ss).to_csv(out_path("cold_start_trust_summary.csv"), index=False)
