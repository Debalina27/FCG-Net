"""Build the trimmed real datasets that the FCG-Net model will use.

Only columns the model needs are kept. Merges are done only inside one source,
on that source's own ID (Home Credit: SK_ID_CURR, IEEE-CIS: TransactionID).
No rows from different sources are ever joined.
"""
import os
import shutil
import zipfile

import numpy as np
import pandas as pd

RAW = "/home/claude/FCG-Net-Real/data"
OUT = "/home/claude/FCG-Net-Real/dataset_out/FCG-Net_Real_Datasets"
os.makedirs(OUT, exist_ok=True)
info = {}

# ------------------------------------------------------------ Home Credit
hc = f"{RAW}/homecredit"
app_cols = ["SK_ID_CURR", "TARGET", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
            "NAME_INCOME_TYPE", "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE",
            "FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_PHONE", "FLAG_EMAIL", "REGION_RATING_CLIENT",
            "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE",
            "DEF_60_CNT_SOCIAL_CIRCLE"]
a = pd.read_csv(f"{hc}/application_train.csv")
a["N_DOCUMENTS"] = a.filter(like="FLAG_DOCUMENT_").sum(axis=1)
a = a[app_cols + ["N_DOCUMENTS"]]
b = pd.read_csv(f"{hc}/bureau.csv", usecols=["SK_ID_CURR", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
                                              "AMT_CREDIT_MAX_OVERDUE", "CREDIT_ACTIVE"])
b["bad"] = ((b.CREDIT_DAY_OVERDUE > 0) | (b.AMT_CREDIT_MAX_OVERDUE.fillna(0) > 0)
            | b.CREDIT_ACTIVE.isin(["Bad debt", "Sold"])).astype(int)
bg = b.groupby("SK_ID_CURR").agg(BUREAU_N_CREDITS=("DAYS_CREDIT", "size"),
                                 BUREAU_OLDEST_DAYS=("DAYS_CREDIT", lambda x: -x.min()),
                                 BUREAU_N_BAD=("bad", "sum"))
i = pd.read_csv(f"{hc}/installments_payments.csv",
                usecols=["SK_ID_CURR", "AMT_INSTALMENT", "AMT_PAYMENT", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"])
i["AMT_PAYMENT"] = i.AMT_PAYMENT.fillna(0)
i["late"] = (i.DAYS_ENTRY_PAYMENT > i.DAYS_INSTALMENT).astype(float)
ig = i.groupby("SK_ID_CURR").agg(INST_AMT_DUE=("AMT_INSTALMENT", "sum"), INST_AMT_PAID=("AMT_PAYMENT", "sum"),
                                 INST_LATE_SHARE=("late", "mean"), INST_N=("late", "size"))
del i
h = a.merge(bg, on="SK_ID_CURR", how="left").merge(ig, on="SK_ID_CURR", how="left")
h["HAS_BUREAU_RECORD"] = h.BUREAU_N_CREDITS.notna().astype(int)
h.to_csv(f"{OUT}/homecredit_borrowers.csv.gz", index=False, compression="gzip")
info["homecredit"] = dict(rows=len(h), cols=h.shape[1], default_rate=round(h.TARGET.mean(), 4),
                          existing=int(h.HAS_BUREAU_RECORD.sum()), ntc=int((1 - h.HAS_BUREAU_RECORD).sum()))
print("homecredit", info["homecredit"], flush=True)

# ------------------------------------------------------------ Lending Club
lc_cols = ["id", "loan_status", "issue_d", "loan_amnt", "term", "installment", "annual_inc", "emp_length",
           "home_ownership", "verification_status", "purpose", "dti", "delinq_2yrs", "pub_rec",
           "num_accts_ever_120_pd", "pct_tl_nvr_dlq", "earliest_cr_line", "revol_util", "open_acc", "total_acc",
           "inq_last_6mths", "mort_acc", "pub_rec_bankruptcies", "fico_range_low", "fico_range_high", "grade"]
done = {"Fully Paid": 0, "Charged Off": 1, "Default": 1,
        "Does not meet the credit policy. Status:Fully Paid": 0,
        "Does not meet the credit policy. Status:Charged Off": 1}
z = zipfile.ZipFile(f"{RAW}/lendingclub/accepted_2007_to_2018Q4.zip")
parts, total = [], 0
for c in pd.read_csv(z.open("accepted_2007_to_2018Q4.csv"), usecols=lc_cols, chunksize=300000, low_memory=False):
    total += len(c)
    c = c[c.loan_status.isin(done)].copy()
    c["DEFAULT"] = c.loan_status.map(done).astype(int)
    parts.append(c)
lc = pd.concat(parts, ignore_index=True)
lc.to_csv(f"{OUT}/lendingclub_loans.csv.gz", index=False, compression="gzip")
info["lendingclub"] = dict(rows_raw=total, rows=len(lc), cols=lc.shape[1], default_rate=round(lc.DEFAULT.mean(), 4))
print("lendingclub", info["lendingclub"], flush=True)
del lc, parts

# ------------------------------------------------------------ IEEE-CIS
tx_cols = (["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
            "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2", "dist1",
            "P_emaildomain", "R_emaildomain"] + [f"C{k}" for k in range(1, 15)]
           + ["D1", "D2", "D3", "D4", "D10", "D11", "D15"] + [f"M{k}" for k in range(1, 10)])
t = pd.read_csv(f"{RAW}/ieeecis/train_transaction.csv", usecols=tx_cols)
idn = pd.read_csv(f"{RAW}/ieeecis/train_identity.csv",
                  usecols=["TransactionID", "DeviceType", "DeviceInfo", "id_30", "id_31", "id_33"])
ie = t.merge(idn, on="TransactionID", how="left")
ie.to_csv(f"{OUT}/ieeecis_transactions.csv.gz", index=False, compression="gzip")
info["ieeecis"] = dict(rows=len(ie), cols=ie.shape[1], fraud_rate=round(ie.isFraud.mean(), 4),
                       with_identity=int(ie.TransactionID.isin(idn.TransactionID).sum()))
print("ieeecis", info["ieeecis"], flush=True)
del t, ie

# ------------------------------------------------------------ DGraphFin and Bitcoin (copied as they are)
shutil.copy("/home/claude/realdata/dgraph/dgraphfin.npz", f"{OUT}/dgraphfin.npz")
shutil.copy(f"{RAW}/bitcoin/soc-sign-bitcoinotc.csv.gz", f"{OUT}/bitcoin_otc_ratings.csv.gz")
shutil.copy(f"{RAW}/bitcoin/soc-sign-bitcoinalpha.csv.gz", f"{OUT}/bitcoin_alpha_ratings.csv.gz")
pd.Series(info).to_json(f"{OUT}/_summary.json", indent=1)
print("done")
