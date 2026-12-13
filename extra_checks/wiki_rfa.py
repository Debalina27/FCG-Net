"""Trust Completion on a signed network with many negative votes: Wikipedia RfA (SNAP wiki-RfA).

Design fixed before running, the same as on Bitcoin:
- keep support (+1) and oppose (-1) votes with a readable date; drop neutral votes (0); if a voter voted on the
  same candidate more than once, keep the last vote;
- trust = (vote + 1) / 2, so 1 = support, 0 = oppose; rating = 10 * vote, so the Bitcoin code reads it unchanged;
- time split of the votes: oldest 70% train, next 15% validation, newest 15% test;
- Trust Completion with the main settings (lambda = 1, 0.1, 1; up to 300 steps), compared with the bias prior,
  the user mean and the training mean: test RMSE by number of training votes and ROC-AUC/AP for oppose votes."""
import gzip, re, time, numpy as np, pandas as pd
from fcgnet import trust as T
from fcgnet.config import out_path, data_file

def load(path=data_file("wiki-RfA.txt.gz")):
    rows, cur = [], {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if cur: rows.append(cur); cur = {}
                continue
            k, _, v = line.partition(":")
            cur[k] = v
    if cur: rows.append(cur)
    d = pd.DataFrame(rows)
    d["vote"] = pd.to_numeric(d.VOT, errors="coerce")
    d["time"] = pd.to_datetime(d.DAT.str.strip(), format="%H:%M, %d %B %Y", errors="coerce")
    d = d[d.vote.isin([1, -1]) & d.time.notna() & (d.SRC.str.len() > 0) & (d.TGT.str.len() > 0)]
    d = d.sort_values("time", kind="stable").drop_duplicates(["SRC", "TGT"], keep="last")
    d = pd.DataFrame({"source": d.SRC.values, "target": d.TGT.values, "rating": 10 * d.vote.values,
                      "time": d.time.astype("int64").values // 10**9})
    d = d.sort_values("time", kind="stable").reset_index(drop=True)
    d["trust"] = (d.rating + 10) / 20
    n = len(d); a, b = int(0.70 * n), int(0.85 * n)
    d["split"] = np.where(d.index < a, "train", np.where(d.index < b, "validation", "test"))
    users = np.unique(d[["source", "target"]].values)
    uid = {u: k for k, u in enumerate(users)}
    d["i"], d["j"] = d.source.map(uid), d.target.map(uid)
    return d, users

if __name__ == "__main__":
    t0 = time.time()
    d, users = load()
    n = len(users)
    s = {f"{k}_share_positive": round(float((d[d.split == k].rating > 0).mean()), 4) for k in ["train", "validation", "test"]}
    print("votes", len(d), "users", n, s, flush=True)
    U, A = T.user_table(d, n)
    X = np.column_stack([T.minmax(np.log1p(U[c].values)) for c in ["degree", "clustering", "pagerank", "density"]])
    tc = T.TrustCompletion(d, A, X, signed=True).fit_bias().fit(((1.0, 0.1, 1.0),), max_it=300, verbose=False)
    r = tc.evaluate("test")
    r["model"] = r.model.replace({"Trust Completion": "Trust Completion (not blended)"})
    r["model"] = r.model.str.replace(r"Trust Completion blended.*", "Trust Completion", regex=True)
    r["alphas"] = str(tc.alpha)
    r.to_csv(out_path("wiki_rfa_trust_completion.csv"), index=False)
    pd.Series({"votes": len(d), "users": n, **s}).to_csv(out_path("wiki_rfa_summary.csv"), header=False)
    print(r.round(4).to_string()); print(f"time {time.time()-t0:.0f}s")
