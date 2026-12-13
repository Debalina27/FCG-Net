"""Freddie Mac single-family loans (2006-2008): out-of-time check of the credit part.

Train on loans originated in 2006, test on 2007 and 2008 loans (the financial crisis).
The interest rate is not used: the lender sets it from its own risk view (as with the
Lending Club grade), so it would carry the lender's score into ours.
"""
import numpy as np
import pandas as pd

from .config import data_file

FCS_GOOD = ["credit_score", "n_borrowers"]
FCS_BAD = ["dti", "ltv", "cltv"]
CATS = ["occupancy", "channel", "property_type", "purpose", "state"]
NUM = ["credit_score", "dti", "ltv", "cltv", "mi_pct", "units", "upb", "term", "n_borrowers", "first_time_buyer"]
AREA = ["zip3_default_rate", "zip3_loans"]


def load():
    d = pd.read_csv(data_file("freddie_loans.csv.gz"), dtype={"zip3": str})
    for c in CATS:
        d[c] = d[c].astype("category")
    return d, d.default_36m.values.astype(int)


def split_by_year(d, seed=42, val_share=0.15):
    """2006 loans: train / validation (stratified); 2007 and 2008 loans: test sets."""
    rng = np.random.RandomState(seed)
    split = np.where(d.orig_year == 2006, "train", np.where(d.orig_year == 2007, "test_2007", "test_2008")).astype(object)
    y = d.default_36m.values
    for k in [0, 1]:
        idx = np.where((d.orig_year.values == 2006) & (y == k))[0]
        split[rng.choice(idx, int(round(val_share * len(idx))), replace=False)] = "validation"
    return split


def add_area_features(d, train_mask, prior_weight=50):
    """Neighbourhood features from training loans only: smoothed default rate of the 3-digit
    ZIP area and the number of training loans there (like the NFR of the network part)."""
    tr = d[train_mask]
    g = tr.groupby("zip3").default_36m.agg(["sum", "count"])
    base = tr.default_36m.mean()
    rate = (g["sum"] + prior_weight * base) / (g["count"] + prior_weight)
    d = d.copy()
    d["zip3_default_rate"] = d.zip3.map(rate).fillna(base).astype(float)
    d["zip3_loans"] = d.zip3.map(g["count"]).fillna(0).astype(float)
    return d
