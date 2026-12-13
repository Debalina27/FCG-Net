"""Build one row of past-credit history features per Home Credit borrower.

Reads the raw Home Credit tables from data/homecredit/ and writes
data/FCG-Net_Real_Datasets/homecredit_history.csv.gz (key: SK_ID_CURR).
All tables describe what happened before the loan application, so no
column uses information from after the application.

Run:  python prep/make_homecredit_history.py
"""
import os
import sys
import time
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "homecredit")
sys.path.insert(0, ROOT)
from fcgnet.config import data_file  # noqa: E402

BORROWERS = data_file("homecredit_borrowers.csv.gz")
OUT = os.path.join(os.path.dirname(BORROWERS), "homecredit_history.csv.gz")


def raw(name, cols, dtype=None):
    t = time.time()
    d = pd.read_csv(os.path.join(RAW, name), usecols=cols, dtype=dtype)
    print(f"  read {name}: {len(d):,} rows ({time.time() - t:.0f}s)", flush=True)
    return d


def div(a, b):
    return a / b.replace(0, np.nan)


def bureau_features():
    b = raw("bureau.csv", ["SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
                           "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE", "CNT_CREDIT_PROLONG"])
    bb = raw("bureau_balance.csv", ["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
             dtype={"SK_ID_BUREAU": np.int32, "MONTHS_BALANCE": np.int16, "STATUS": "category"})
    # STATUS: C = closed, X = unknown, 0 = on time, 1..5 = late by 1-30 .. 120+ days
    late = pd.to_numeric(bb.STATUS.astype(str), errors="coerce")
    bb = pd.DataFrame({"SK_ID_BUREAU": bb.SK_ID_BUREAU, "known": late.notna(), "late": late.fillna(0).astype(np.int8)})
    per = bb.groupby("SK_ID_BUREAU").agg(months=("late", "size"), known=("known", "sum"),
                                         late_months=("late", lambda s: int((s > 0).sum())), worst=("late", "max"))
    del bb
    b = b.merge(per, left_on="SK_ID_BUREAU", right_index=True, how="left")
    b["active"] = b.CREDIT_ACTIVE.eq("Active")
    g = b.groupby("SK_ID_CURR")
    f = pd.DataFrame({
        "bureau_active_credits": g.active.sum(),
        "bureau_debt_ratio": div(g.AMT_CREDIT_SUM_DEBT.sum(), g.AMT_CREDIT_SUM.sum()).clip(0, 5),
        "bureau_overdue_amount": g.AMT_CREDIT_SUM_OVERDUE.sum(),
        "bureau_max_overdue_days": g.CREDIT_DAY_OVERDUE.max(),
        "bureau_prolonged": g.CNT_CREDIT_PROLONG.sum(),
        "bureau_days_since_last_credit": -g.DAYS_CREDIT.max(),
        "bureau_monthly_late_share": div(g.late_months.sum(), g.known.sum()),
        "bureau_worst_late_status": g.worst.max(),
        "bureau_months_recorded": g.months.sum(),
    })
    return f


def previous_features():
    p = raw("previous_application.csv", ["SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT",
                                         "RATE_DOWN_PAYMENT", "DAYS_DECISION", "CNT_PAYMENT"])
    p["approved"] = p.NAME_CONTRACT_STATUS.eq("Approved")
    p["refused"] = p.NAME_CONTRACT_STATUS.eq("Refused")
    p["refused_2y"] = p.refused & (p.DAYS_DECISION > -730)
    p["got_less"] = div(p.AMT_CREDIT, p.AMT_APPLICATION)
    g = p.groupby("SK_ID_CURR")
    return pd.DataFrame({
        "prev_applications": g.size(),
        "prev_approved_share": g.approved.mean(),
        "prev_refused_share": g.refused.mean(),
        "prev_refused_last_2y": g.refused_2y.sum(),
        "prev_credit_to_asked": g.got_less.mean().clip(0, 3),
        "prev_down_payment_rate": g.RATE_DOWN_PAYMENT.mean(),
        "prev_days_since_last": -g.DAYS_DECISION.max(),
        "prev_mean_term_months": g.CNT_PAYMENT.mean(),
    })


def pos_features():
    p = raw("POS_CASH_balance.csv", ["SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "NAME_CONTRACT_STATUS", "SK_DPD_DEF"],
            dtype={"SK_ID_CURR": np.int32, "SK_ID_PREV": np.int32, "MONTHS_BALANCE": np.int16,
                   "NAME_CONTRACT_STATUS": "category", "SK_DPD_DEF": np.int32})
    p["late"] = p.SK_DPD_DEF > 0
    p["done"] = p.NAME_CONTRACT_STATUS.astype(str).eq("Completed")
    g = p.groupby("SK_ID_CURR")
    return pd.DataFrame({
        "pos_loans": g.SK_ID_PREV.nunique(),
        "pos_late_month_share": g.late.mean(),
        "pos_max_days_late": g.SK_DPD_DEF.max(),
        "pos_completed_loans": p[p.done].groupby("SK_ID_CURR").SK_ID_PREV.nunique(),
    })


def card_features():
    c = raw("credit_card_balance.csv", ["SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
                                        "AMT_INST_MIN_REGULARITY", "AMT_PAYMENT_TOTAL_CURRENT", "SK_DPD_DEF"])
    c["use"] = div(c.AMT_BALANCE, c.AMT_CREDIT_LIMIT_ACTUAL).clip(0, 3)
    c["paid_vs_min"] = div(c.AMT_PAYMENT_TOTAL_CURRENT, c.AMT_INST_MIN_REGULARITY).clip(0, 10)
    c["late"] = c.SK_DPD_DEF > 0
    recent = c[c.MONTHS_BALANCE >= -12].groupby("SK_ID_CURR").use.mean()
    g = c.groupby("SK_ID_CURR")
    return pd.DataFrame({
        "card_months": g.size(),
        "card_mean_limit_use": g.use.mean(),
        "card_max_limit_use": g.use.max(),
        "card_recent_limit_use": recent,
        "card_paid_vs_min": g.paid_vs_min.mean(),
        "card_late_month_share": g.late.mean(),
    })


def instalment_features():
    i = raw("installments_payments.csv", ["SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
                                          "AMT_INSTALMENT", "AMT_PAYMENT"],
            dtype={"SK_ID_CURR": np.int32, "DAYS_INSTALMENT": np.float32, "DAYS_ENTRY_PAYMENT": np.float32,
                   "AMT_INSTALMENT": np.float32, "AMT_PAYMENT": np.float32})
    i["days_late"] = (i.DAYS_ENTRY_PAYMENT - i.DAYS_INSTALMENT).clip(lower=0)
    i["underpaid"] = i.AMT_PAYMENT < 0.99 * i.AMT_INSTALMENT
    i["recent"] = i.DAYS_INSTALMENT > -365
    i["recent_late"] = i.recent & (i.days_late > 0)
    g = i.groupby("SK_ID_CURR")
    return pd.DataFrame({
        "inst_mean_days_late": g.days_late.mean(),
        "inst_max_days_late": g.days_late.max(),
        "inst_underpaid_share": g.underpaid.mean(),
        "inst_recent_late_share": div(g.recent_late.sum(), g.recent.sum()),
    })


def main():
    t0 = time.time()
    ids = pd.read_csv(BORROWERS, usecols=["SK_ID_CURR"]).SK_ID_CURR
    out = pd.DataFrame(index=pd.Index(ids, name="SK_ID_CURR"))
    for fn in [bureau_features, previous_features, pos_features, card_features, instalment_features]:
        print(fn.__name__, flush=True)
        out = out.join(fn(), how="left")
    for c in ["pos_completed_loans"]:
        out[c] = out[c].fillna(0).where(out.pos_loans.notna())
    out.reset_index().to_csv(OUT, index=False, float_format="%.6g")
    print(f"wrote {OUT}: {out.shape}, {time.time() - t0:.0f}s")
    print(out.notna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
