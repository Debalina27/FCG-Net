"""Task 1: Trust Completion under sparser trust.
Keep a random fraction of the TRAINING ratings (validation and test ratings unchanged),
rebuild the network features and Trust Completion with the main settings, and compare test RMSE.
Design fixed before running: fractions 0.10, 0.25, 0.50, 1.00; seeds 0, 1, 2; lambda = (1, 0.1, 1); max 300 steps."""
import sys, time, numpy as np, pandas as pd
from fcgnet import trust as T
from fcgnet.config import out_path

FRACS = (0.10, 0.25, 0.50, 1.00)
SEEDS = (0, 1, 2)

def one(name, frac, seed):
    d, users = T.load_bitcoin(name)
    n = len(users)
    if frac < 1:
        rng = np.random.default_rng(seed)
        tr_idx = np.flatnonzero(d.split.values == "train")
        drop = rng.choice(tr_idx, size=int(round((1 - frac) * len(tr_idx))), replace=False)
        d = d.drop(index=drop).reset_index(drop=True)
    U, A = T.user_table(d, n)
    X = np.column_stack([T.minmax(np.log1p(U[c].values)) for c in ["degree", "clustering", "pagerank", "density"]])
    tc = T.TrustCompletion(d, A, X, signed=True).fit_bias().fit(((1.0, 0.1, 1.0),), max_it=300, verbose=False)
    r = tc.evaluate("test")
    r["model"] = r.model.replace({"Trust Completion": "Trust Completion (not blended)"})
    r["model"] = r.model.str.replace(r"Trust Completion blended.*", "Trust Completion", regex=True)
    r["network"], r["fraction"], r["seed"] = name, frac, seed
    r["train_ratings"] = int((d.split == "train").sum())
    r["alphas"] = tc.alpha
    return r

if __name__ == "__main__":
    nets = sys.argv[1:] or ["alpha", "otc"]
    rows = []
    for name in nets:
        for frac in FRACS:
            for seed in (SEEDS if frac < 1 else (0,)):
                t0 = time.time()
                r = one(name, frac, seed)
                rows.append(r)
                pd.concat(rows).to_csv(out_path(f"sparsity_{'_'.join(nets)}.csv"), index=False)
                print(name, frac, seed, f"{time.time()-t0:.0f}s", flush=True)
