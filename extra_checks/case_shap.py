"""Shapley explanation of the FRS for the Home Credit case-study borrowers A-D of the paper.

The four borrowers are found again from the saved scores by their published values (CIBIL-scale score, age,
default, borrower type, FRS and credit part). The FRS is refit with the main pipeline (same seed; checked equal to
the saved scores). TreeSHAP is not exact for this model (its categorical split breaks additivity), so we use
shap's model-agnostic permutation explainer on the FRS log-odds, with 200 random training borrowers as the
background; it is additive by construction (base value + contributions = the borrower's log-odds)."""
import numpy as np, pandas as pd, shap
from fcgnet import credit as K, homecredit_model as HM
from fcgnet.config import out_path

df, y = K.load_homecredit()
sc = pd.read_csv(out_path("homecredit_scores.csv")); split = sc.split.values
out = HM.build(df, y, split)
assert np.allclose(out["frs"], sc.frs.values, atol=1e-6), "refit FRS differs from saved scores"
te = split == "test"; cs = np.round(sc.cibil_score.values).astype(int); age = np.round(df.age_years.values)
want = {"A": (868, 60, 0, True, 0.055, 0.961), "B": (856, 23, 0, False, 0.073, 0.919),
        "C": (607, 28, 1, True, 0.506, 0.671), "D": (874, 32, 1, True, 0.042, 0.947)}
picks = {}
for k, (c, a, d, e, f, cr) in want.items():
    m = (te & (cs == c) & (y == d) & (sc.existing.values == e) & (age == a)
         & (np.abs(out["frs"] - f) < 6e-4) & (np.abs(out["credit"] - cr) < 6e-4))
    idx = np.flatnonzero(m); print(k, idx, out["frs"][idx], out["credit"][idx]); assert len(idx) == 1, (k, idx); picks[k] = idx[0]
X0 = df[out["frs_cols"]]
model = out["frs_model"]
cats = {c: X0[c].cat.categories for c in X0.columns if str(X0[c].dtype) == "category"}
X = X0.copy()
for c in cats:   # the explainer works on numbers: categories become their codes and back
    X[c] = X[c].cat.codes.replace(-1, np.nan).astype(float)
X = X.astype(float)
def f(Z):
    D = pd.DataFrame(np.asarray(Z, dtype=float), columns=X.columns)
    for c, cc in cats.items():
        codes = D[c].fillna(-1).round().astype(int).values
        D[c] = pd.Categorical.from_codes(codes, categories=cc)
    return model.decision_function(D)
rng = np.random.default_rng(42)
bg = X.iloc[rng.choice(np.flatnonzero(split == "train"), 200, replace=False)]
expl = shap.PermutationExplainer(f, shap.maskers.Independent(bg.values, max_samples=200), seed=42)
rows = []
for k, i in picks.items():
    e = expl(X.iloc[[i]].values, max_evals=2 * X.shape[1] * 20 + 1)
    sv, base = e.values[0], float(e.base_values[0])
    lo = float(model.decision_function(X0.iloc[[i]])[0])
    for r, j in enumerate(np.argsort(-np.abs(sv))[:5]):
        rows.append(dict(borrower=k, row=int(i), cibil=int(cs[i]), frs=round(float(out["frs"][i]), 4),
                         log_odds=round(lo, 4), base=round(base, 4), sum_check=round(base + sv.sum(), 4),
                         rank=r + 1, feature=X.columns[j], value=X0.iloc[i, j], shapley=round(float(sv[j]), 4)))
R = pd.DataFrame(rows); R.to_csv(out_path("homecredit_case_shap.csv"), index=False)
print(R.to_string())
