"""Credit part: FCS / ATS features for Home Credit and Lending Club."""
import numpy as np
import pandas as pd

from .config import data_file

# ---------------------------------------------------------------- Home Credit

HC_FCS_GOOD = ["income", "emp_years", "repay_ratio", "history_days"]
HC_FCS_BAD = ["dti", "past_defaults"]
HC_ATS_GOOD = ["contact_info", "phone_stability", "id_stability", "documents", "income", "emp_years"]
HC_ATS_BAD = ["region_rating"]


def load_homecredit(history=True):
    """One row per borrower with FCS, ATS and FRS features.

    Returns (df, y). df['existing'] is True for borrowers with a bureau record
    (they get FCS); the rest are new-to-credit (they get ATS).
    history=True adds the past-credit history features (prep/make_homecredit_history.py):
    bureau monthly records, previous applications, POS and card balances, instalment timing.
    """
    h = pd.read_csv(data_file("homecredit_borrowers.csv.gz"))
    d = pd.DataFrame({"SK_ID_CURR": h.SK_ID_CURR})
    d["existing"] = h.HAS_BUREAU_RECORD.astype(bool)
    emp = h.DAYS_EMPLOYED.where(h.DAYS_EMPLOYED != 365243)  # 365243 = not employed / pensioner code
    # FCS features
    d["income"] = h.AMT_INCOME_TOTAL
    d["emp_years"] = -emp / 365.25
    d["repay_ratio"] = (h.INST_AMT_PAID / h.INST_AMT_DUE.replace(0, np.nan)).clip(0, 1.5)
    d["history_days"] = h.BUREAU_OLDEST_DAYS
    d["dti"] = h.AMT_ANNUITY / h.AMT_INCOME_TOTAL
    d["past_defaults"] = h.BUREAU_N_BAD
    # ATS features
    d["contact_info"] = h[["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_PHONE", "FLAG_EMAIL"]].sum(axis=1)
    d["phone_stability"] = -h.DAYS_LAST_PHONE_CHANGE
    d["id_stability"] = -h.DAYS_ID_PUBLISH
    d["documents"] = h.N_DOCUMENTS
    d["region_rating"] = h.REGION_RATING_CLIENT
    # extra FRS features
    d["age_years"] = -h.DAYS_BIRTH / 365.25
    d["loan_amount"] = h.AMT_CREDIT
    d["goods_price"] = h.AMT_GOODS_PRICE
    d["annuity"] = h.AMT_ANNUITY
    d["credit_to_income"] = h.AMT_CREDIT / h.AMT_INCOME_TOTAL
    d["late_share"] = h.INST_LATE_SHARE
    d["n_instalments"] = h.INST_N
    d["bureau_n_credits"] = h.BUREAU_N_CREDITS
    d["social_def30_ratio"] = h.DEF_30_CNT_SOCIAL_CIRCLE / h.OBS_30_CNT_SOCIAL_CIRCLE.replace(0, np.nan)
    d["social_def60_ratio"] = h.DEF_60_CNT_SOCIAL_CIRCLE / h.OBS_60_CNT_SOCIAL_CIRCLE.replace(0, np.nan)
    d["social_obs30"] = h.OBS_30_CNT_SOCIAL_CIRCLE
    d["income_type"] = h.NAME_INCOME_TYPE.astype("category")
    if history:
        hist = pd.read_csv(data_file("homecredit_history.csv.gz"))
        d = d.merge(hist, on="SK_ID_CURR", how="left")
        assert len(d) == len(h)
    return d, h.TARGET.values.astype(int)


# past-credit history features (homecredit_history.csv.gz)
HC_HIST_FCS_BAD = ["bureau_debt_ratio", "bureau_monthly_late_share", "prev_refused_share",
                   "inst_mean_days_late", "pos_late_month_share"]
HC_HIST_ATS_GOOD = ["prev_approved_share"]
HC_HIST_ATS_BAD = ["prev_refused_share", "inst_mean_days_late", "inst_underpaid_share", "pos_late_month_share"]
HC_HIST_COLS = ["bureau_active_credits", "bureau_debt_ratio", "bureau_overdue_amount", "bureau_max_overdue_days",
                "bureau_prolonged", "bureau_days_since_last_credit", "bureau_monthly_late_share",
                "bureau_worst_late_status", "bureau_months_recorded", "prev_applications", "prev_approved_share",
                "prev_refused_share", "prev_refused_last_2y", "prev_credit_to_asked", "prev_down_payment_rate",
                "prev_days_since_last", "prev_mean_term_months", "pos_loans", "pos_late_month_share",
                "pos_max_days_late", "pos_completed_loans", "card_months", "card_mean_limit_use",
                "card_max_limit_use", "card_recent_limit_use", "card_paid_vs_min", "card_late_month_share",
                "inst_mean_days_late", "inst_max_days_late", "inst_underpaid_share", "inst_recent_late_share"]

HC_FRS_COLS = (HC_FCS_GOOD + HC_FCS_BAD + ["contact_info", "phone_stability", "id_stability", "documents",
               "region_rating", "age_years", "loan_amount", "goods_price", "annuity", "credit_to_income",
               "late_share", "n_instalments", "bureau_n_credits", "social_def30_ratio", "social_def60_ratio",
               "social_obs30", "income_type", "existing"])

# ---------------------------------------------------------------- Lending Club

LC_FCS_GOOD = ["income", "emp_years", "repay_record", "history_months"]
LC_FCS_BAD = ["dti", "past_defaults"]


def _emp_years(s):
    s = s.astype("string").str.strip()
    out = s.str.extract(r"(\d+)")[0].astype(float)
    out[s.str.startswith("<", na=False)] = 0.5
    return out


def load_lendingclub():
    """One row per finished loan with FCS and FRS features, plus FICO and grade baselines."""
    lc = pd.read_csv(data_file("lendingclub_loans.csv.gz"), low_memory=False)
    issue = pd.to_datetime(lc.issue_d, format="%b-%Y", errors="coerce")
    first = pd.to_datetime(lc.earliest_cr_line, format="%b-%Y", errors="coerce")
    d = pd.DataFrame({"id": lc.id})
    d["issue_date"] = issue
    d["income"] = lc.annual_inc
    d["emp_years"] = _emp_years(lc.emp_length)
    d["repay_record"] = lc.pct_tl_nvr_dlq
    d["history_months"] = (issue.dt.year - first.dt.year) * 12 + (issue.dt.month - first.dt.month)
    d["dti"] = lc.dti.clip(lower=0)
    d["past_defaults"] = lc[["delinq_2yrs", "pub_rec", "num_accts_ever_120_pd"]].sum(axis=1, min_count=1)
    # extra FRS features
    d["loan_amount"] = lc.loan_amnt
    d["term_months"] = lc.term.astype("string").str.extract(r"(\d+)")[0].astype(float)
    # The monthly instalment is left out: it is computed from Lending Club's own interest rate,
    # which is set from their grade, so it would leak the lender's risk assessment into FRS.
    d["loan_to_income"] = lc.loan_amnt / lc.annual_inc.replace(0, np.nan)
    for c in ["revol_util", "open_acc", "total_acc", "inq_last_6mths", "mort_acc", "pub_rec_bankruptcies"]:
        d[c] = lc[c]
    for c in ["home_ownership", "verification_status", "purpose"]:
        d[c] = lc[c].astype("category")
    # baselines (never used inside FCG-Net)
    d["fico"] = (lc.fico_range_low + lc.fico_range_high) / 2
    d["grade"] = lc.grade
    return d, lc.DEFAULT.values.astype(int)


LC_FRS_COLS = (LC_FCS_GOOD + LC_FCS_BAD + ["loan_amount", "term_months", "loan_to_income",
               "revol_util", "open_acc", "total_acc", "inq_last_6mths", "mort_acc", "pub_rec_bankruptcies",
               "home_ownership", "verification_status", "purpose"])
