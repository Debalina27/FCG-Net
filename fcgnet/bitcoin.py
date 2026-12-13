"""Bitcoin OTC / Alpha: the full FCG on the same users, with ablations and repeated splits."""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from . import common as C, graph as G, trust as T, trust_baselines as TB

NET_COLS = ["degree", "clustering", "density", "pagerank", "nfr"]


def frs_cv(X, y, seed=42):
    """Out-of-fold fraud risk: gradient boosting, 5-fold CV repeated 5 times (averaged)."""
    p = np.zeros(len(y))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    for a, b in cv.split(X, y):
        m = HistGradientBoostingClassifier(max_leaf_nodes=8, min_samples_leaf=20, learning_rate=0.05,
                                           max_iter=200, random_state=seed).fit(X[a], y[a])
        p[b] += m.predict_proba(X[b])[:, 1] / 5
    return p


def frs_features(U, A, RT):
    """User's own network + activity features, received-trust features, and 1-hop neighbour averages."""
    S = G.propagate(A, np.c_[U[T.ATS_COLS].values, RT.values], hops=1, names=T.ATS_COLS + list(RT.columns))
    return pd.concat([U[NET_COLS + T.ATS_COLS], RT, S], axis=1)


def rev2_labels(name, users):
    """REV2 ground truth (Kumar et al., WSDM 2018): +1 = fair user, -1 = fraudulent / unfair user.
    Returns an array over our user index: 1 = fraud, 0 = fair, -1 = no label."""
    from .config import data_file
    gt = pd.read_csv(data_file(f"bitcoin_{name}_rev2_labels.csv"), header=None, names=["user", "label"])
    uid = {u: k for k, u in enumerate(users)}
    out = np.full(len(users), -1)
    k = gt.user.map(uid)
    ok = k.notna()
    out[k[ok].astype(int).values] = (gt.label[ok].values == -1).astype(int)
    return out


def run(name, grid=((1.0, 0.1, 1.0),), max_it=300, labels=("future", "rev2"), verbose=True):
    """Build every part for one Bitcoin network, once, then the labelled set for each label.

    labels: "future" = the user receives bad ratings in the newest 30% of ratings (our label);
            "rev2"   = REV2 ground truth, for users active in the training period.
    Returns a dict: label -> dict(E=labelled users with all parts, y=labels), plus the trust results.
    """
    t0 = time.time()
    d, users = T.load_bitcoin(name)
    n = len(users)
    U, A = T.user_table(d, n)
    if verbose:
        print(f"=== Bitcoin {name.upper()}: {n:,} users, {len(d):,} ratings")

    # Trust Completion (signed Laplacian, blended with the bias prior)
    X = np.column_stack([T.minmax(np.log1p(U[c].values)) for c in ["degree", "clustering", "pagerank", "density"]])
    tc = T.TrustCompletion(d, A, X, signed=True).fit_bias().fit(grid, max_it=max_it, verbose=verbose)
    tc_res = tc.evaluate("test")
    RT = tc.received_trust()          # completed trust
    RO = T.observed_trust(d, n)       # observed trust only

    U["ats"] = T.ats_score(U)
    U["gts"] = T.gts_score(RT, U)
    U["gts_observed"] = T.gts_score(RO, U)

    own = U[NET_COLS + T.ATS_COLS]
    F_none = pd.concat([own, G.propagate(A, U[T.ATS_COLS].values, hops=1, names=T.ATS_COLS)], axis=1)
    F_obs, F_tc = frs_features(U, A, RO), frs_features(U, A, RT)
    F_both = pd.concat([F_obs, frs_features(U, A, RT.add_suffix("_completed"))], axis=1)
    F_both = F_both.loc[:, ~F_both.columns.duplicated()]
    feats = {"no trust": F_none, "observed trust": F_obs, "completed trust": F_tc,
             "observed + completed trust": F_both}

    BL = TB.baseline_table(d, n)
    U = pd.concat([U, BL], axis=1)
    feats["baseline FG REV2"] = pd.concat([BL, U[["degree"]]], axis=1)
    feats["completed trust + FG REV2"] = pd.concat([F_tc, BL], axis=1)

    tr = d[d.split == "train"]
    in_train = np.zeros(n, bool)
    in_train[np.unique(np.r_[tr.i.values, tr.j.values])] = True
    out = dict(name=name, tc=tc, tc_res=tc_res, RT=RT, RO=RO, U=U)
    for lab in labels:
        if lab == "future":
            e, yall = U.eligible.values, U.fraud.values
        else:
            r2 = rev2_labels(name, users)
            e, yall = (r2 >= 0) & in_train, r2
        y = yall[e].astype(int)
        E = U[e].reset_index(drop=True)
        E.insert(0, "user", users[e])
        E.insert(1, "label_y", y)
        for k, F in feats.items():
            E["frs_" + k.replace(" + ", "_and_").replace(" ", "_")] = frs_cv(F[e].values, y)
        out[lab] = dict(E=E, y=y)
        if verbose:
            print(f"label '{lab}': {len(y)} labelled users, {int(y.sum())} fraud")
    if verbose:
        print(f"time {time.time() - t0:.0f}s")
    return out


BASELINES = {"Baseline: FG fairness": "fg_fairness", "Baseline: FG goodness": "fg_goodness",
             "Baseline: REV2 fairness": "rev2_fairness", "Baseline: REV2 goodness": "rev2_goodness"}


def combos(E):
    """The scores compared. Each value is a dict of safety parts (higher = safer)."""
    safe = 1 - E.frs_completed_trust.values
    base = {k: {"s": E[c].values} for k, c in BASELINES.items()}
    base["Baseline: GBM on FG + REV2 scores"] = {"s": 1 - E["frs_baseline_FG_REV2"].values}
    return {**base,
        "ATS only": {"ats": E.ats.values},
        "GTS only": {"gts": E.gts.values},
        "FRS only": {"safe": safe},
        "ATS + FRS": {"ats": E.ats.values, "safe": safe},
        "FCG (observed trust)": {"ats": E.ats.values, "gts": E.gts_observed.values,
                                 "safe": 1 - E.frs_observed_trust.values},
        "FCG = ATS + GTS + FRS": {"ats": E.ats.values, "gts": E.gts.values, "safe": safe},
        "FCG, FRS also given FG + REV2 scores": {"ats": E.ats.values, "gts": E.gts.values,
                                                 "safe": 1 - E["frs_completed_trust_and_FG_REV2"].values},
    }


def repeated_eval(E, y, n_rep=200, seed=0, min_w=0.1):
    """Repeat: split labelled users 50/50 (validation / test), choose weights on validation
    (grid, and calibrated stacking), score the test half. Returns per-repeat AUC and AP."""
    rng = np.random.RandomState(seed)
    cmb = combos(E)
    rows = []
    for r in range(n_rep):
        v, t = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=rng.randint(1 << 30))
        va = np.zeros(len(y), bool)
        va[v] = True
        for cname, parts in cmb.items():
            methods = {"grid": None, "stacking": None} if len(parts) > 1 else {"single": None}
            for meth in methods:
                if meth == "single":
                    risk = -list(parts.values())[0]
                elif meth == "grid":
                    risk = -C.fcg_score(parts, C.select_weights(parts, y, va, min_w=min_w))
                else:
                    risk = -C.stack_fcg(parts, y, va)[0]
                rows.append(dict(rep=r, score=cname, method=meth,
                                 auc=roc_auc_score(y[t], risk[t]), ap=average_precision_score(y[t], risk[t])))
    return pd.DataFrame(rows)


def summarise(R):
    """Mean and 95% range over repeats, per score and method."""
    g = R.groupby(["score", "method"], sort=False)
    out = g[["auc", "ap"]].mean().round(4)
    for m in ["auc", "ap"]:
        out[m + "_low"] = g[m].quantile(0.025).round(4)
        out[m + "_high"] = g[m].quantile(0.975).round(4)
    return out.reset_index()[["score", "method", "auc", "auc_low", "auc_high", "ap", "ap_low", "ap_high"]]


def paired(R, a, b, method_a="grid", method_b="grid"):
    """Difference a - b in each repeat (same split): mean, 95% range, share of repeats where a wins."""
    A = R[(R.score == a) & (R.method == method_a)].set_index("rep")
    B = R[(R.score == b) & (R.method == method_b)].set_index("rep")
    out = {}
    for m in ["auc", "ap"]:
        diff = A[m] - B[m]
        out[m] = dict(mean=round(float(diff.mean()), 4), low=round(float(diff.quantile(0.025)), 4),
                      high=round(float(diff.quantile(0.975)), 4), wins=round(float((diff > 0).mean()), 3))
    return out


def frs_ablation(E, y):
    """AUC / AP of the FRS alone with no trust, observed trust, completed trust (all users, out-of-fold)."""
    rows = []
    for k in ["no_trust", "observed_trust", "completed_trust", "observed_and_completed_trust",
              "baseline_FG_REV2", "completed_trust_and_FG_REV2"]:
        p = E["frs_" + k].values
        rows.append(dict(frs_features=k.replace("_and_", " + ").replace("_", " "), auc=round(roc_auc_score(y, p), 4),
                         ap=round(average_precision_score(y, p), 4)))
    return pd.DataFrame(rows)


def hard_cases(E, y):
    """AUC / AP only on users NOT already flagged by their training-period ratings (past_bad = 0):
    the cases where the label is not visible from the ratings the user had already received."""
    m = E.past_bad.values == 0
    rows = []
    cols = {"GTS only": 1 - E.gts.values, "ATS only": 1 - E.ats.values}
    for k, c in BASELINES.items():
        cols[k] = -E[c].values
    cols["Baseline: GBM on FG + REV2 scores"] = E["frs_baseline_FG_REV2"].values
    for k in ["no_trust", "observed_trust", "completed_trust", "observed_and_completed_trust",
              "completed_trust_and_FG_REV2"]:
        cols["FRS: " + k.replace("_and_", " + ").replace("_", " ")] = E["frs_" + k].values
    for k, p in cols.items():
        if y[m].min() == y[m].max():
            continue
        rows.append(dict(score=k, users=int(m.sum()), fraud=int(y[m].sum()),
                         auc=round(roc_auc_score(y[m], p[m]), 4), ap=round(average_precision_score(y[m], p[m]), 4)))
    return pd.DataFrame(rows)
