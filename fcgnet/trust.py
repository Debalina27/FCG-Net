"""Trust part on Bitcoin OTC / Alpha: network, label, ATS, Trust Completion, GTS."""
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

from . import network as N
from .config import data_file

BAD_MEAN = (-3 + 10) / 20   # an average rating of -3 or lower, on the 0..1 trust scale


def load_bitcoin(name, cut=0.70):
    """Ratings sorted by time and split into train / validation / test (70 / 15 / 15)."""
    f = {"otc": "bitcoin_otc_ratings.csv.gz", "alpha": "bitcoin_alpha_ratings.csv.gz"}[name]
    d = pd.read_csv(data_file(f), header=None, names=["source", "target", "rating", "time"])
    d = d.sort_values("time", kind="stable").reset_index(drop=True)
    d["trust"] = (d.rating + 10) / 20
    n = len(d)
    a, b = int(cut * n), int((cut + (1 - cut) / 2) * n)
    d["split"] = np.where(d.index < a, "train", np.where(d.index < b, "validation", "test"))
    users = np.unique(d[["source", "target"]].values)
    uid = {u: k for k, u in enumerate(users)}
    d["i"] = d.source.map(uid)
    d["j"] = d.target.map(uid)
    return d, users


def user_table(d, n_users, min_later=2, bad_mean=BAD_MEAN):
    """Per-user network features, ATS features, past-bad flag and the fraud label.

    Everything except the label uses training ratings only.
    Label: in the newest 30% of ratings the user received at least `min_later`
    ratings with an average of `bad_mean` or lower. Only users who were active in
    training and received at least `min_later` later ratings are labelled (eligible).
    """
    tr = d[d.split == "train"]
    later = d[d.split != "train"]
    cut_time = tr.time.max()
    A = N.graph_from_edges(tr.i.values, tr.j.values, n_users)
    # past bad users (training period) for NFR
    g = tr.groupby("j").trust.agg(["count", "mean"])
    past_bad = np.zeros(n_users)
    past_bad[g[(g["count"] >= 2) & (g["mean"] <= BAD_MEAN)].index] = 1
    U = N.cna_features(A, fraud_train=past_bad)
    U["past_bad"] = past_bad
    # ATS features from the ratings each user GAVE in training
    gv = tr.groupby("i")
    first = gv.time.min()
    months = tr.assign(m=(tr.time // (30 * 86400)).astype(int)).groupby("i").m.agg(["nunique", "min"])
    age_days = (cut_time - first) / 86400
    span_months = (cut_time // (30 * 86400)) - months["min"] + 1
    U["account_age"] = 0.0
    U.loc[first.index, "account_age"] = age_days.values
    U["activity_freq"] = 0.0
    U.loc[gv.size().index, "activity_freq"] = (gv.size() / np.maximum(span_months, 1)).values
    U["partners"] = 0.0
    U.loc[gv.j.nunique().index, "partners"] = gv.j.nunique().values
    U["stability"] = 0.0
    U.loc[months.index, "stability"] = (months["nunique"] / np.maximum(span_months, 1)).values
    # label
    in_train = np.zeros(n_users, bool)
    in_train[np.unique(np.r_[tr.i.values, tr.j.values])] = True
    lg = later.groupby("j").trust.agg(["count", "mean"])
    U["eligible"] = False
    U.loc[lg[lg["count"] >= min_later].index, "eligible"] = True
    U["eligible"] &= in_train
    U["fraud"] = 0
    U.loc[lg[(lg["count"] >= min_later) & (lg["mean"] <= bad_mean)].index, "fraud"] = 1
    return U, A


ATS_COLS = ["account_age", "activity_freq", "partners", "stability"]


def minmax(x, fit=None):
    x = np.asarray(x, float)
    ref = x if fit is None else x[fit]
    lo, hi = np.nanpercentile(ref, 1), np.nanpercentile(ref, 99)
    return np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo else np.full_like(x, 0.5)


def ats_score(U):
    """ATS on Bitcoin = average of the four scaled activity features (log for counts)."""
    parts = [minmax(np.log1p(U[c].values)) for c in ATS_COLS]
    return np.mean(parts, axis=0)

# ---------------------------------------------------------------- Trust Completion


class TrustCompletion:
    """Bias prior + low-rank, graph-smooth completion of the residual trust.

    prior    M_ij = g + b_i + c_j                      (ridge least squares)
    residual R = T - M on observed cells
    solve    min_{Z,W} 1/2 ||P_Omega(Z + XW - R)||^2 + lam_n ||Z||_* + lam_g tr((Z+XW)' L (Z+XW)) + lam_x ||W||^2
    output   T_hat = clip(M + Z + XW, 0, 1)
    Solved by FISTA with singular value thresholding (randomized SVD).
    """

    def __init__(self, d, A, X, signed=True):
        """signed=True uses the signed Laplacian: trust of users linked by a positive rating is pulled
        together, and trust of users linked by a negative rating is pushed apart."""
        self.d, self.A, self.signed = d, A, signed
        self.n = A.shape[0]
        tr = d[d.split == "train"]
        self.tr, self.va, self.te = tr, d[d.split == "validation"], d[d.split == "test"]
        self.g = tr.trust.mean()
        self.X = np.c_[np.ones(self.n), X]
        if signed:
            s = np.sign(tr.rating.values).astype(float)
            S = sp.coo_matrix((np.r_[s, s], (np.r_[tr.i.values, tr.j.values], np.r_[tr.j.values, tr.i.values])),
                              shape=(self.n, self.n)).tocsr()
            S.sum_duplicates()
            S.data = np.sign(S.data)
            S.setdiag(0)
            S.eliminate_zeros()
            self.deg = np.asarray(abs(S).sum(axis=1)).ravel()
            self.L = sp.diags(self.deg) - S
        else:
            self.deg = np.asarray(N.binary(A).sum(axis=1)).ravel()
            self.L = sp.diags(self.deg) - N.binary(A)
        self.active = np.sort(tr.j.unique())          # users who received a training rating
        self.col = np.full(self.n, -1)
        self.col[self.active] = np.arange(len(self.active))

    @staticmethod
    def rmse(a, b):
        return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

    def fit_bias(self, lams=(1, 3, 10, 30, 100), it=25):
        I, J, Y = self.tr.i.values, self.tr.j.values, self.tr.trust.values
        best = None
        for lam in lams:
            bi, bj = np.zeros(self.n), np.zeros(self.n)
            for _ in range(it):
                bi = np.bincount(I, Y - self.g - bj[J], self.n) / (np.bincount(I, minlength=self.n) + lam)
                bj = np.bincount(J, Y - self.g - bi[I], self.n) / (np.bincount(J, minlength=self.n) + lam)
            e = self.rmse(self.prior(self.va.i.values, self.va.j.values, bi, bj), self.va.trust.values)
            if best is None or e < best[0]:
                best = (e, lam, bi, bj)
        self.bias_lambda, self.bi, self.bj = best[1], best[2], best[3]
        return self

    def prior(self, i, j, bi=None, bj=None):
        bi = self.bi if bi is None else bi
        bj = self.bj if bj is None else bj
        return np.clip(self.g + bi[i] + bj[j], 0, 1)

    def _solve(self, lam_n, lam_g, lam_x, gamma=0.01, max_it=200, tol=1e-4, k=40):
        n, act = self.n, self.active
        M = np.clip(self.g + self.bi[:, None] + self.bj[act][None, :], 0, 1)
        I, Jc = self.tr.i.values, self.col[self.tr.j.values]
        mask = np.zeros((n, len(act)), bool)
        mask[I, Jc] = True
        obs = np.zeros((n, len(act)))
        obs[I, Jc] = self.tr.trust.values - M[I, Jc]
        lo, hi = -M, 1 - M
        X = self.X
        step = 1 / (4 * lam_g * self.deg.max() + 2 * lam_x)
        XtXi = np.linalg.inv(lam_x * X.T @ X + gamma * np.eye(X.shape[1]))
        R = obs.copy()
        Y = R.copy()
        tm, ch = 1.0, np.inf
        for it in range(1, max_it + 1):
            W = XtXi @ (lam_x * X.T @ Y)
            Z = Y - step * (2 * lam_g * (self.L @ Y) + 2 * lam_x * (Y - X @ W))
            U, S, Vt = randomized_svd(Z, n_components=k, n_iter=2, random_state=0)
            Rn = (U * np.maximum(S - step * lam_n, 0)) @ Vt
            Rn = np.clip(Rn, lo, hi)
            Rn[mask] = obs[mask]
            ch = np.linalg.norm(Rn - R) / max(1, np.linalg.norm(R))
            tn = (1 + np.sqrt(1 + 4 * tm ** 2)) / 2
            Y = Rn + ((tm - 1) / tn) * (Rn - R)
            R, tm = Rn, tn
            if ch < tol:
                break
        return R + M, it, ch

    def predict(self, That, i, j):
        out = self.prior(i, j)
        c = self.col[j]
        a = c >= 0
        out[a] = That[i[a], c[a]]
        return out

    def fit(self, grid=((1.0, 0.1, 1.0), (0.3, 0.1, 1.0)), max_it=200, verbose=True):
        """Try each (lam_n, lam_g, lam_x) and keep the one with the lowest validation RMSE.
        Then blend with the bias prior: alpha * completion + (1 - alpha) * prior, alpha chosen on validation."""
        self.candidates, best = [], None
        for g in grid:
            t0 = time.time()
            That, it, ch = self._solve(*g, max_it=max_it)
            e = self.rmse(self.predict(That, self.va.i.values, self.va.j.values), self.va.trust.values)
            self.candidates.append(dict(lam=g, iterations=it, last_change=round(float(ch), 5),
                                        val_rmse=round(e, 4), seconds=round(time.time() - t0)))
            if verbose:
                print(self.candidates[-1], flush=True)
            if best is None or e < best[0]:
                best = (e, g, That)
        self.lam, self.That = best[1], best[2]
        # Blend with the prior, with its own alpha for sparse targets (1-4 training ratings)
        # and for well-rated targets (5+). Both alphas are chosen on validation.
        self.nrec = np.bincount(self.tr.j.values, minlength=self.n)
        i, j, y = self.va.i.values, self.va.j.values, self.va.trust.values
        tc, pr = self.predict(self.That, i, j), self.prior(i, j)
        sparse = self.nrec[j] < self.warm_min
        self.alphas = {}
        for key, gm in (("sparse", sparse), ("warm", ~sparse)):
            errs = {a: self.rmse(a * tc[gm] + (1 - a) * pr[gm], y[gm]) for a in np.round(np.arange(0, 1.01, 0.1), 1)}
            self.alphas[key] = float(min(errs, key=errs.get))
        self.alpha = f"{self.alphas['sparse']}/{self.alphas['warm']}"
        return self

    warm_min = 5

    def _alpha_vec(self, j):
        return np.where(self.nrec[j] < self.warm_min, self.alphas["sparse"], self.alphas["warm"])

    def predict_blend(self, i, j):
        a = self._alpha_vec(np.asarray(j))
        return a * self.predict(self.That, i, j) + (1 - a) * self.prior(i, j)

    def evaluate(self, part="test"):
        df = self.va if part == "validation" else self.te
        i, j, y = df.i.values, df.j.values, df.trust.values
        um = self.tr.groupby("j").trust.mean()
        umean = np.full(self.n, self.g)
        umean[um.index] = um.values
        preds = {"Trust Completion": self.predict(self.That, i, j),
                 f"Trust Completion blended (alpha sparse/warm={self.alpha})": self.predict_blend(i, j),
                 "Bias prior only": self.prior(i, j),
                 "User mean": umean[j], "Training mean": np.full(len(df), self.g)}
        nrec = np.bincount(self.tr.j.values, minlength=self.n)[j]
        groups = {"all": np.ones(len(df), bool), "target with 1-4 training ratings": (nrec >= 1) & (nrec <= 4),
                  "target with 5+ training ratings": nrec >= 5, "target with no training rating": nrec == 0}
        neg = (df.rating.values < 0).astype(int)
        from sklearn.metrics import roc_auc_score, average_precision_score
        rows = []
        for gname, gm in groups.items():
            if gm.sum() == 0:
                continue
            for k, p in preds.items():
                r = dict(model=k, group=gname, n=int(gm.sum()), rmse=round(self.rmse(p[gm], y[gm]), 4),
                         mae=round(float(np.mean(np.abs(p[gm] - y[gm]))), 4))
                if gname == "all" and neg.min() != neg.max():
                    r["neg_auc"] = round(float(roc_auc_score(neg, -p)), 4)
                    r["neg_ap"] = round(float(average_precision_score(neg, -p)), 4)
                rows.append(r)
        return pd.DataFrame(rows)

    def received_trust(self):
        """For every user j: mean, spread and trusted share of the trust they receive (completed)."""
        n = self.n
        m, s, f = np.zeros(n), np.zeros(n), np.zeros(n)
        rows = np.arange(n)
        for j in range(n):
            c = self.col[j]
            a = self._alpha_vec(np.array([j]))[0]
            col = (a * self.That[:, c] + (1 - a) * self.prior(rows, np.full(n, j))) if c >= 0 \
                else self.prior(rows, np.full(n, j))
            col = np.delete(col, j)
            m[j], s[j], f[j] = col.mean(), col.std(), (col > 0.5).mean()
        return pd.DataFrame({"trust_mean": m, "trust_spread": s, "trusted_share": f})


def gts_score(T, U):
    """GTS = average of scaled mean trust, consistency (1 - spread), trusted share, PageRank and 1 - NFR."""
    parts = [minmax(T.trust_mean), 1 - minmax(T.trust_spread), minmax(T.trusted_share),
             minmax(np.log(U.pagerank.values)), 1 - U.nfr.values]
    return np.mean(parts, axis=0)


def observed_trust(d, n_users):
    """Same three columns as received_trust, but from the observed training ratings only
    (no completion). Users with no rating get the training mean, spread 0, share of the mean."""
    tr = d[d.split == "train"]
    g = tr.trust.mean()
    grp = tr.groupby("j").trust
    m = np.full(n_users, g)
    s = np.zeros(n_users)
    f = np.full(n_users, float(g > 0.5))
    m[grp.mean().index] = grp.mean().values
    s[grp.std(ddof=0).index] = grp.std(ddof=0).values
    f[grp.mean().index] = grp.apply(lambda x: (x > 0.5).mean()).values
    return pd.DataFrame({"trust_mean": m, "trust_spread": s, "trusted_share": f})
