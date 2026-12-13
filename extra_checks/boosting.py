"""Task 2: strong tabular baselines (LightGBM, XGBoost, CatBoost) on the FRS features.

Design fixed before running:
- same features and same splits as the FRS of each dataset (Home Credit, Lending Club, Freddie Mac);
- each model: learning rate 0.05, up to 1000 trees, early stopping (50 rounds) on validation;
  tree size picked on validation average precision from a small grid;
- test ROC-AUC and AP, compared with our FRS and FCG (saved scores), DeLong test FCG vs each model."""
import sys, time, numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, average_precision_score
from fcgnet import common as C, credit as K, freddie as FM, stats as S
from fcgnet.config import out_path

SEED = 42

def fit_lgb(X, y, tr, va):
    best = None
    for leaves in (31, 63):
        m = lgb.LGBMClassifier(num_leaves=leaves, learning_rate=0.05, n_estimators=1000, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
                               n_jobs=2, verbose=-1, metric="average_precision")
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
        p = m.predict_proba(X)[:, 1]
        s = average_precision_score(y[va], p[va])
        if best is None or s > best[0]:
            best = (s, p, f"leaves={leaves}, trees={m.best_iteration_}")
    return best[1], best[2]

def fit_xgb(X, y, tr, va):
    best = None
    for depth in (4, 6):
        m = xgb.XGBClassifier(max_depth=depth, learning_rate=0.05, n_estimators=1000, subsample=0.8,
                              colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", enable_categorical=True,
                              eval_metric="aucpr", early_stopping_rounds=50, random_state=SEED, n_jobs=2)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        p = m.predict_proba(X)[:, 1]
        s = average_precision_score(y[va], p[va])
        if best is None or s > best[0]:
            best = (s, p, f"depth={depth}, trees={m.best_iteration + 1}")
    return best[1], best[2]

def fit_cat(X, y, tr, va):
    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    Xc = X.copy()
    for c in cats:
        Xc[c] = Xc[c].astype(str)
    m = CatBoostClassifier(depth=6, learning_rate=0.05, iterations=1000, eval_metric="PRAUC",
                           od_type="Iter", od_wait=50, random_seed=SEED, thread_count=2, verbose=False)
    m.fit(Pool(Xc[tr], y[tr], cat_features=cats), eval_set=Pool(Xc[va], y[va], cat_features=cats), use_best_model=True)
    p = m.predict_proba(Pool(Xc, cat_features=cats))[:, 1]
    return p, f"depth=6, trees={m.get_best_iteration() + 1}"

def data(name):
    if name == "homecredit":
        df, y = K.load_homecredit()
        split = C.stratified_split(y)
        X = df[K.HC_FRS_COLS + K.HC_HIST_COLS]
        sc = pd.read_csv(out_path("homecredit_scores.csv"))
        assert (sc.SK_ID_CURR.values == df.SK_ID_CURR.values).all() and (sc.split.values == split).all()
        tests = {"test": split == "test"}
    elif name == "lendingclub":
        df, y = K.load_lendingclub()
        split = C.stratified_split(y)
        X = df[K.LC_FRS_COLS]
        sc = pd.read_csv(out_path("lendingclub_scores.csv"))
        assert (sc.id.values == df.id.values).all() and (sc.split.values == split).all()
        tests = {"test": split == "test"}
    else:
        df, y = FM.load()
        split = FM.split_by_year(df)
        X = df[FM.NUM + FM.CATS]
        sc = pd.read_csv(out_path("freddie_scores.csv"))
        assert (sc.loan_id.values == df.loan_id.values).all() and (sc.split.values == split).all()
        tests = {"test_2007": split == "test_2007", "test_2008": split == "test_2008"}
    return X.reset_index(drop=True), np.asarray(y), split, sc, tests

if __name__ == "__main__":
    rows = []
    for name in sys.argv[1:] or ["freddie", "homecredit", "lendingclub"]:
        X, y, split, sc, tests = data(name)
        tr, va = split == "train", split == "validation"
        risks = {"FRS (ours)": sc.frs.values, "FCG-Net": 1 - sc.fcg.values}
        notes = {}
        for mname, f in [("LightGBM", fit_lgb), ("XGBoost", fit_xgb), ("CatBoost", fit_cat)]:
            t0 = time.time()
            risks[mname], notes[mname] = f(X, y, tr, va)
            print(name, mname, notes[mname], f"{time.time()-t0:.0f}s", flush=True)
        for tname, m in tests.items():
            for mname, r in risks.items():
                row = dict(dataset=name, test=tname, model=mname, n=int(m.sum()),
                           roc_auc=roc_auc_score(y[m], r[m]), ap=average_precision_score(y[m], r[m]),
                           setting=notes.get(mname, ""))
                if mname not in ("FCG-Net",):
                    dl = S.delong(y[m], r[m], risks["FCG-Net"][m])
                    row.update({k: dl[k] for k in dl} if isinstance(dl, dict) else {"delong": dl})
                rows.append(row)
        pd.DataFrame(rows).to_csv(out_path(f"boosting_baselines_{name}.csv"), index=False)
        np.savez_compressed(out_path(f"boosting_scores_{name}.npz"), **{k.split()[0]: v for k, v in risks.items()})
    print(pd.DataFrame(rows).round(4).to_string())
