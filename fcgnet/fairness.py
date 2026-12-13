"""Group fairness of a lending rule, and two ways to reduce an approval gap."""
import numpy as np
import pandas as pd


def rule_table(pd_risk, y, groups, test, cuts):
    """Apply a reject rule on the test set. cuts: one number (same cut for all) or dict group -> cut.

    Returns one row per group plus an 'all' row: approval rate, default rate among approved,
    share of defaulters caught (rejected) and share of good borrowers rejected.
    """
    reject = np.zeros(len(y), bool)
    for g, m in groups.items():
        c = cuts[g] if isinstance(cuts, dict) else cuts
        reject[m] = pd_risk[m] >= c
    rows = []
    for g, m in list(groups.items()) + [("all", np.ones(len(y), bool))]:
        m = m & test
        r, yy = reject[m], y[m]
        rows.append(dict(group=g, borrowers=int(m.sum()), approval_rate=1 - r.mean(),
                         default_among_approved=yy[~r].mean(), defaulters_caught=r[yy == 1].mean(),
                         good_rejected=r[yy == 0].mean()))
    return pd.DataFrame(rows)


def single_cut(pd_risk, valid, reject_share=0.20):
    return float(np.quantile(pd_risk[valid], 1 - reject_share))


def equal_opportunity_cuts(pd_risk, y, groups, valid, target_good_rejected):
    """One cut per group, set on validation so that each group rejects the same share of
    good (non-defaulting) borrowers."""
    cuts = {}
    for g, m in groups.items():
        good = pd_risk[m & valid & (y == 0)]
        cuts[g] = float(np.quantile(good, 1 - target_good_rejected))
    return cuts


def equal_approval_cuts(pd_risk, groups, valid, reject_share=0.20):
    """One cut per group, set on validation so that each group has the same approval rate."""
    return {g: float(np.quantile(pd_risk[m & valid], 1 - reject_share)) for g, m in groups.items()}
