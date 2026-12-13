"""Lending Club out-of-time test (design fixed before running).

Train on loans issued 2007-2013 (15% of them, stratified, held for validation); test separately on loans issued in
2014, 2015 and 2016. Loans issued in 2017-2018 are left out: the data keep only finished loans, so those years
over-represent early defaults and early payoffs. Every other step is the main Lending Club pipeline: learned FCS,
FRS (gradient-boosted trees, leaves picked on validation AP), FCG with grid weights (step 0.1, minimum 0.1) and the
calibrated stacked FCG. Question: does the credit part add accuracy over the FRS when the test years shift?"""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from fcgnet import credit, common as C, stats as S
from fcgnet.config import out_path

df, y = credit.load_lendingclub()
yr = df.issue_date.dt.year.values
split = np.full(len(y), "unused", dtype=object)
old = np.flatnonzero(yr <= 2013)
tr_i, va_i = train_test_split(old, test_size=0.15, stratify=y[old], random_state=42)
split[tr_i], split[va_i] = "train", "validation"
for t in (2014, 2015, 2016):
    split[yr == t] = f"test_{t}"
tr, va = split == "train", split == "validation"

Xf = C.oriented_minmax(df, credit.LC_FCS_GOOD, credit.LC_FCS_BAD, tr)
fcs, w_fcs, _ = C.learned_score(Xf.values, y, tr, va)
frs, _, leaves = C.fit_frs(df[credit.LC_FRS_COLS], y, tr, va, leaves=(31, 63))
parts = {"credit": fcs, "safe": 1 - frs}
w = C.select_weights(parts, y, va, min_w=0.1)
fcg = C.fcg_score(parts, w)
fcg_st, w_st = C.stack_fcg(parts, y, va)
grade = df.grade.map({g: k for k, g in enumerate("ABCDEFG")}).astype(float).values
risks = {"FICO": -df.fico.values, "Lending Club grade": grade, "FCS": 1 - fcs, "FRS": frs,
         "FCG (grid)": 1 - fcg, "FCG (stacked)": 1 - fcg_st}
rows = []
for s in ["validation", "test_2014", "test_2015", "test_2016"]:
    m = split == s
    ok = ~np.isnan(risks["FICO"]) & ~np.isnan(grade)
    for k, r in risks.items():
        mm = m & ~np.isnan(r)
        row = dict(set=s, n=int(m.sum()), default_rate=round(float(y[m].mean()), 4), score=k,
                   roc_auc=roc_auc_score(y[mm], r[mm]), ap=average_precision_score(y[mm], r[mm]))
        if k != "FCG (grid)":
            mm2 = mm & ~np.isnan(risks["FCG (grid)"])
            dl = S.delong(y[mm2], risks["FCG (grid)"][mm2], r[mm2])
            row["fcg_minus_score"], row["p"] = -dl["diff"], dl["p"]   # stats.delong returns b - a
        rows.append(row)
R = pd.DataFrame(rows)
R.to_csv(out_path("lendingclub_out_of_time.csv"), index=False)
pd.Series({"train_years": "2007-2013", "n_train": int(tr.sum()), "n_validation": int(va.sum()),
           "frs_leaves": leaves, "fcg_weights": str(w), "stacked_shares": str(w_st)}).to_csv(
    out_path("lendingclub_out_of_time_settings.csv"), header=False)
print("weights", w, "leaves", leaves)
print(R.round(4).to_string())
