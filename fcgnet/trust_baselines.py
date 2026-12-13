"""Published trust baselines for signed rating networks, run on the training ratings only.

- Fairness-Goodness (FG): Kumar, Spezzano, Subrahmanian, Faloutsos, ICDM 2016.
  goodness g(v) = mean over raters u of f(u) * w(u, v)
  fairness f(u) = 1 - mean over rated v of |w(u, v) - g(v)| / 2
- REV2: Kumar, Hooi, Makhija, Kumar, Subrahmanian, Faloutsos, WSDM 2018.
  Fairness F of raters, goodness G of the rated user, reliability R of each rating,
  with Laplace smoothing toward priors. The behaviour (BIRDNest) term is left out,
  because it needs rating-time behaviour features that are not part of our pipeline.

Ratings w are scaled to -1..1 (rating / 10). Users with no outgoing rating get the
mean fairness; users with no incoming rating get goodness 0.
"""
import numpy as np


def _arrays(tr):
    return tr.i.values.astype(int), tr.j.values.astype(int), (tr.rating.values / 10.0).astype(float)


def fairness_goodness(tr, n, max_it=100, tol=1e-6):
    s, t, w = _arrays(tr)
    out_deg = np.bincount(s, minlength=n)
    in_deg = np.bincount(t, minlength=n)
    f, g = np.ones(n), np.ones(n)
    for _ in range(max_it):
        g_new = np.bincount(t, weights=f[s] * w, minlength=n) / np.maximum(in_deg, 1)
        f_new = 1 - np.bincount(s, weights=np.abs(w - g_new[t]) / 2, minlength=n) / np.maximum(out_deg, 1)
        f_new[out_deg == 0] = 1.0
        done = max(np.abs(f_new - f).max(), np.abs(g_new - g).max()) < tol
        f, g = f_new, g_new
        if done:
            break
    f = np.where(out_deg > 0, f, f[out_deg > 0].mean())
    g = np.where(in_deg > 0, g, 0.0)
    return f, g


def rev2(tr, n, alpha=1.0, beta=1.0, gamma1=1.0, gamma2=1.0, mu_f=0.5, mu_g=0.0, max_it=100, tol=1e-6):
    s, t, w = _arrays(tr)
    out_deg = np.bincount(s, minlength=n)
    in_deg = np.bincount(t, minlength=n)
    F, G, R = np.ones(n), np.ones(n), np.ones(len(w))
    for _ in range(max_it):
        G_new = (beta * mu_g + np.bincount(t, weights=R * w, minlength=n)) / (beta + in_deg)
        G_new = np.clip(G_new, -1, 1)
        R_new = (gamma1 * F[s] + gamma2 * (1 - np.abs(w - G_new[t]) / 2)) / (gamma1 + gamma2)
        F_new = (alpha * mu_f + np.bincount(s, weights=R_new, minlength=n)) / (alpha + out_deg)
        done = max(np.abs(F_new - F).max(), np.abs(G_new - G).max(), np.abs(R_new - R).max()) < tol
        F, G, R = F_new, G_new, R_new
        if done:
            break
    return F, G


def baseline_table(d, n):
    """Per-user baseline scores (higher = more trustworthy) from training ratings."""
    import pandas as pd
    tr = d[d.split == "train"]
    f, g = fairness_goodness(tr, n)
    F, G = rev2(tr, n)
    return pd.DataFrame({"fg_fairness": f, "fg_goodness": g, "rev2_fairness": F, "rev2_goodness": G})
