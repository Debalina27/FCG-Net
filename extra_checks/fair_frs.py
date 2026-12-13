"""Tasks A and B on the credit datasets.

A (design fixed before running): give our FRS the same budget as the boosting baselines. HistGradientBoosting,
learning rate 0.05, leaves in (15, 31, 63), up to 1000 trees; leaves and tree count picked on validation AP.
Then rebuild FCG (grid weights, min 0.1, chosen on validation AP; and calibrated stacking).

B (design fixed before running): the FRS learner is picked on validation AP among
HistGB (equal budget), LightGBM, XGBoost and CatBoost. The rule is applied to every dataset, whatever the test result.
Main results of the paper are not changed; these are extra rows."""
import sys, time, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from fcgnet import common as C, stats as S
from fcgnet.config import out_path
from extra_checks.boosting import data

def frs_equal_budget(X, y, tr, va, seed=42):
    best = None
    for L in (15, 31, 63):
        m = HistGradientBoostingClassifier(max_leaf_nodes=L, learning_rate=0.05, max_iter=1000, l2_regularization=1.0,
                                           early_stopping=False, random_state=seed).fit(X[tr], y[tr])
        for k, p in enumerate(m.staged_predict_proba(X[va]), start=1):
            if k % 10:
                continue
            s = average_precision_score(y[va], p[:, 1])
            if best is None or s > best[0]:
                best = (s, L, k)
    s, L, k = best
    m = HistGradientBoostingClassifier(max_leaf_nodes=L, learning_rate=0.05, max_iter=k, l2_regularization=1.0,
                                       early_stopping=False, random_state=seed).fit(X[tr], y[tr])
    return m.predict_proba(X)[:, 1], f"leaves={L}, trees={k}", s

if __name__ == "__main__":
    name = sys.argv[1]
    X, y, split, sc, tests = data(name)
    tr, va = split == "train", split == "validation"
    credit = (sc.credit_score if "credit_score" in sc else sc.fcs).values
    t0 = time.time()
    frs_a, note_a, ap_a = frs_equal_budget(X, y, tr, va)
    print(name, "equal-budget FRS", note_a, f"val AP {ap_a:.4f}", f"{time.time()-t0:.0f}s", flush=True)
    boost = dict(np.load(out_path(f"boosting_scores_{name}.npz")))
    cand = {"HistGB (equal budget)": frs_a, "LightGBM": boost["LightGBM"], "XGBoost": boost["XGBoost"],
            "CatBoost": boost["CatBoost"]}
    val_ap = {k: average_precision_score(y[va], v[va]) for k, v in cand.items()}
    chosen = max(val_ap, key=val_ap.get)
    print(name, "validation AP:", {k: round(v, 4) for k, v in val_ap.items()}, "-> chosen:", chosen, flush=True)
    risks = {"FCG-Net (paper)": 1 - sc.fcg.values, "FRS (paper)": sc.frs.values}
    weights = {}
    for tag, frs in [("A", frs_a), ("B", cand[chosen])]:
        parts = {"credit": credit, "safe": 1 - frs}
        w = C.select_weights(parts, y, va, min_w=0.1)
        weights[tag] = w
        risks[f"FRS-{tag}"] = frs
        risks[f"FCG-{tag}"] = 1 - C.fcg_score(parts, w)
        risks[f"FCG-{tag} (stacked)"] = 1 - C.stack_fcg(parts, y, va)[0]
    for k in ["LightGBM", "XGBoost", "CatBoost"]:
        risks[k] = boost[k]
    rows = []
    for tname, m in tests.items():
        for k, r in risks.items():
            row = dict(dataset=name, test=tname, model=k, roc_auc=roc_auc_score(y[m], r[m]),
                       ap=average_precision_score(y[m], r[m]))
            for ref in ["FCG-A", "FCG-B"]:
                if k != ref:
                    dl = S.delong(y[m], r[m], risks[ref][m])
                    row[f"{ref}_minus_model"], row[f"p_vs_{ref}"] = dl["diff"], dl["p"]
            rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs = {}
    out.to_csv(out_path(f"fair_frs_{name}.csv"), index=False)
    pd.Series({"equal_budget_frs": note_a, "chosen_learner": chosen, "weights_A": str(weights["A"]),
               "weights_B": str(weights["B"]), **{f"val_ap_{k}": round(v, 4) for k, v in val_ap.items()}}).to_csv(
        out_path(f"fair_frs_{name}_settings.csv"), header=False)
    print(out.round(4).to_string())
