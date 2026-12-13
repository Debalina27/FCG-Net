"""Build the Freddie Mac loan table (single-family sample, loans originated 2006-2008).

Reads Freddie Mac's sample origination and performance files from data/freddie/
(sample_orig_YYYY.txt, sample_perf_YYYY.txt) and writes
data/FCG-Net_Real_Datasets/freddie_loans.csv.gz, one row per loan.

Label: default within 36 months of the first payment = at least 90 days late
(delinquency status 3 or more, or RA) or the loan ended in a third-party sale,
short sale / charge-off, REO or note sale (zero-balance codes 02, 03, 09, 15).

Run:  python prep/make_freddie.py
"""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from fcgnet.config import data_file  # noqa: E402

RAW = os.path.join(ROOT, "data", "freddie")
OUT = os.path.join(os.path.dirname(data_file("homecredit_borrowers.csv.gz")), "freddie_loans.csv.gz")

ORIG = {0: "credit_score", 1: "first_payment", 2: "first_time_buyer", 5: "mi_pct", 6: "units", 7: "occupancy",
        8: "cltv", 9: "dti", 10: "upb", 11: "ltv", 12: "interest_rate", 13: "channel", 16: "state",
        17: "property_type", 18: "zip3", 19: "loan_id", 20: "purpose", 21: "term", 22: "n_borrowers"}
BAD_ZB = {"02", "03", "09", "15"}


def defaults(year, horizon=36):
    bad = set()
    path = os.path.join(RAW, f"sample_perf_{year}.txt")
    for ch in pd.read_csv(path, sep="|", header=None, usecols=[0, 3, 4, 8], dtype=str, chunksize=2_000_000):
        ch.columns = ["loan_id", "dq", "age", "zb"]
        ch = ch[pd.to_numeric(ch.age, errors="coerce") <= horizon]
        dq = pd.to_numeric(ch.dq, errors="coerce")
        hit = (dq >= 3) | ch.dq.eq("RA") | ch.zb.isin(BAD_ZB)
        bad.update(ch.loan_id[hit].values)
    return bad


def main():
    rows = []
    for year in [2006, 2007, 2008]:
        o = pd.read_csv(os.path.join(RAW, f"sample_orig_{year}.txt"), sep="|", header=None,
                        usecols=list(ORIG), dtype=str)
        o.columns = [ORIG[k] for k in sorted(ORIG)]
        bad = defaults(year)
        o["default_36m"] = o.loan_id.isin(bad).astype(int)
        o["orig_year"] = year
        rows.append(o)
        print(year, len(o), "default rate", round(o.default_36m.mean(), 4), flush=True)
    d = pd.concat(rows, ignore_index=True)
    for c, miss in [("credit_score", "9999"), ("dti", "999"), ("ltv", "999"), ("cltv", "999"), ("mi_pct", "999"),
                    ("units", "99"), ("n_borrowers", "99")]:
        d[c] = pd.to_numeric(d[c].where(d[c] != miss), errors="coerce")
    for c in ["upb", "interest_rate", "term"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["first_time_buyer"] = d.first_time_buyer.map({"Y": 1, "N": 0})
    d.to_csv(OUT, index=False)
    print("wrote", OUT, d.shape)


if __name__ == "__main__":
    main()
