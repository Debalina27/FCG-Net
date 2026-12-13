"""Home Credit FCG model in one call (used by the Part B notebook)."""
import numpy as np
import pandas as pd

from . import common as C, credit as K


def build(df, y, split, seed=42, drop=()):
    """FCS (existing) / ATS (NTC) learned scores, FRS, and FCG (grid weights and stacked).

    Returns a dict with every score, the fitted models and the scaled feature tables.
    seed: random seed of the FRS model; drop: FRS columns to leave out (e.g. ["age_years"]).
    """
    tr, va, te = C.masks(split)
    ex = df.existing.values
    credit = np.zeros(len(df))
    fcs_cols = (K.HC_FCS_GOOD, K.HC_FCS_BAD + K.HC_HIST_FCS_BAD)
    ats_cols = (K.HC_ATS_GOOD + K.HC_HIST_ATS_GOOD, K.HC_ATS_BAD + K.HC_HIST_ATS_BAD)
    Xf = C.oriented_minmax(df[ex], *fcs_cols, tr[ex])
    credit[ex], w_fcs, _ = C.learned_score(Xf.values, y[ex], tr[ex], va[ex])
    Xa = C.oriented_minmax(df[~ex], *ats_cols, tr[~ex])
    credit[~ex], w_ats, _ = C.learned_score(Xa.values, y[~ex], tr[~ex], va[~ex])
    frs_cols = [c for c in K.HC_FRS_COLS + K.HC_HIST_COLS if c not in drop]
    frs, frs_model, _ = C.fit_frs(df[frs_cols], y, tr, va, seed=seed)
    parts = {"credit": credit, "safe": 1 - frs}
    w = C.select_weights(parts, y, va, min_w=0.1)
    fcg = C.fcg_score(parts, w)
    fcg_st, w_st = C.stack_fcg(parts, y, va)
    return dict(credit=credit, frs=frs, fcg=fcg, fcg_stacked=fcg_st, weights=w, weights_stacked=w_st,
                w_fcs=pd.Series(w_fcs.values, Xf.columns), w_ats=pd.Series(w_ats.values, Xa.columns),
                Xf=Xf, Xa=Xa, frs_model=frs_model, frs_cols=frs_cols, existing=ex)
