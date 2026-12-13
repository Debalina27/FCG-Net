"""Builds notebooks/09_Extra_Checks.ipynb: trust sparsity, negative ratings, sparse-trust fraud test,
boosting baselines with equal-budget and validation-chosen FRS, published DGraphFin results."""
import nbformat as nbf
nb = nbf.v4.new_notebook()
M, Cc = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
M("""# 09 — Extra checks for the paper

Checks that answer common reviewer questions. Their designs were fixed before running.

1. **Trust Completion under sparser trust** (Bitcoin Alpha and OTC): keep 10%, 25%, 50% or 100% of the
   training ratings at random (seeds 0, 1, 2), keep validation and test ratings unchanged, refit with the main
   settings (λ = 1, 0.1, 1; up to 300 steps) and compare test RMSE.
2. **Strong boosting baselines** (Home Credit, Lending Club, Freddie Mac): LightGBM, XGBoost and CatBoost on the
   same features and splits as the FRS, early stopping on validation average precision, DeLong test against FCG-Net.
3. **Published DGraphFin results** from the DGraph paper (same official split).
4. **Negative-rating detection**: does predicted trust rank negative test ratings (ROC-AUC, AP)?
5. **Fraud gain under sparser trust**: keep 10%, 25% or 50% of training ratings (seed 0), rebuild FCG with completed
   and with observed trust, compare over 200 validation/test splits, future and REV2 labels.
6. **Equal-budget FRS (A)**: HistGB with up to 1000 trees, leaves (15, 31, 63) and trees picked on validation AP.
   **Validation-chosen learner (B)**: the FRS learner picked on validation AP among HistGB, LightGBM, XGBoost and
   CatBoost. Rule B was set after the boosting table was seen, so it is a check, not a main result.

Set `RUN = True` to run the experiments again (from 10 minutes to about 1 hour each). With `RUN = False` the notebook reads the
saved results in `outputs/`."""),
Cc("""import os, sys
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)
os.environ.setdefault("FCG_PROJECT", ROOT)
import pandas as pd
from fcgnet.config import out_path
from IPython.display import Image, display
RUN = False"""),
M("## 1. Trust Completion under sparser trust"),
Cc("""if RUN:
    import subprocess
    for net in ["alpha", "otc"]:
        subprocess.run([sys.executable, "-m", "extra_checks.sparsity", net], cwd=ROOT, check=True)
keep = ["Trust Completion", "Bias prior only", "User mean", "Training mean"]
for net in ["alpha", "otc"]:
    r = pd.read_csv(out_path(f"sparsity_{net}.csv"))
    r = r[r.model.isin(keep)]
    for grp in ["all", "target with 1-4 training ratings"]:
        t = r[r.group == grp].groupby(["fraction", "model"]).rmse.mean().unstack()[keep]
        t["Completion minus prior"] = t["Trust Completion"] - t["Bias prior only"]
        print(f"Bitcoin {net.upper()}, {grp} (mean test RMSE over seeds)")
        display(t.round(4))"""),
Cc("""from fcgnet import figures as F
display(Image(F.fig_trust_sparsity(), width=700))"""),
M("""**Reading.** At every sparsity level, Trust Completion and the bias prior differ by about 0.001 RMSE or less.
For users with 1–4 ratings, the bias prior is clearly better than the user mean. So the robust gain for sparse
users comes from the bias-prior step; the low-rank, graph-smooth residual adds little to trust error.
The group of users with 1–4 ratings changes with the fraction kept, so compare methods within one fraction."""),
M("## 2. Strong boosting baselines"),
Cc("""if RUN:
    import subprocess
    for ds in ["freddie", "homecredit", "lendingclub"]:
        subprocess.run([sys.executable, "-m", "extra_checks.boosting", ds], cwd=ROOT, check=True)
b = pd.concat([pd.read_csv(out_path(f"boosting_baselines_{ds}.csv")) for ds in ["homecredit", "lendingclub", "freddie"]])
b["column"] = b.dataset + " " + b.test
display(b.pivot(index="model", columns="column", values="roc_auc").round(4))
display(b[b.model != "FCG-Net"][["dataset", "test", "model", "roc_auc", "ap", "diff", "p", "setting"]].round(4))"""),
M("""`diff` = ROC-AUC of FCG-Net minus the model (DeLong test, `p`). A negative `diff` means the model is better."""),
M("""## 3. Published DGraphFin results

DGraph paper (Huang et al., NeurIPS 2022, Table 2; official 70/15/15 split): the best of nine supervised
baselines is TGAT with test ROC-AUC 0.792 and AP 0.044 (GraphSAGE 0.778 / 0.043, GCN 0.751 / 0.037,
MLP on node features 0.723 / 0.027).
Our FRS on own features reaches 0.722 / 0.027, the same as their MLP, so the two setups agree.
Our hybrid FRS (CNA + SIGN features) reaches 0.825 / 0.061.
GEARSage, a later model built only for this dataset, reports 0.846 on its code page
(https://github.com/storyandwine/GEARSage-DGraphFin)."""),
Cc("""d = pd.read_csv(out_path("dgraphfin_results.csv")) if os.path.exists(out_path("dgraphfin_results.csv")) else None
display(d.round(4) if d is not None else "dgraphfin_results.csv not found")"""),
M("## 4. Negative-rating detection"),
Cc("""keep = ["Trust Completion", "Bias prior only", "User mean", "Training mean"]
for net in ["alpha", "otc"]:
    r = pd.read_csv(out_path(f"sparsity_{net}.csv"))
    r = r[(r.group == "all") & r.model.isin(keep)]
    print(f"Bitcoin {net.upper()}: ROC-AUC of ranking negative test ratings (mean over seeds)")
    display(r.groupby(["fraction", "model"]).neg_auc.mean().unstack()[keep].round(4))"""),
M("""**Reading.** With all ratings, the bias prior ranks negative ratings best (Alpha 0.633, OTC 0.666). In training,
94-96% of ratings are positive and three in four are +1 or +2, so there is little left beyond each user's and rater's
average for the low-rank part to learn."""),
M("## 5. Fraud gain of completed trust under sparser trust"),
Cc("""if RUN:
    import subprocess
    for net in ["alpha", "otc"]:
        subprocess.run([sys.executable, "-m", "extra_checks.sparsity_fraud", net], cwd=ROOT, check=True)
s = pd.concat([pd.read_csv(out_path(f"sparsity_fraud_{net}.csv")) for net in ["alpha", "otc"]])
display(s.round(4))"""),
M("""`gain` = ROC-AUC of FCG with completed trust minus FCG with observed trust (mean over 200 splits, 95% range,
share of splits won). With all ratings this reproduces the main result (OTC REV2 +0.019 [0.003, 0.040]).
With 10-50% of the ratings, the gain ranges from -0.039 to +0.052 and every range crosses zero: the gain does
not grow as trust gets sparser."""),
M("## 6. Equal-budget FRS (A) and validation-chosen learner (B)"),
Cc("""if RUN:
    import subprocess
    for ds in ["freddie", "homecredit", "lendingclub"]:
        subprocess.run([sys.executable, "-m", "extra_checks.fair_frs", ds], cwd=ROOT, check=True)
f = pd.concat([pd.read_csv(out_path(f"fair_frs_{ds}.csv")) for ds in ["homecredit", "lendingclub", "freddie"]])
f["column"] = f.dataset + " " + f.test
display(f.pivot(index="model", columns="column", values="roc_auc").round(4))
for ds in ["homecredit", "lendingclub", "freddie"]:
    print(ds); display(pd.read_csv(out_path(f"fair_frs_{ds}_settings.csv"), header=None, names=["setting", "value"]))"""),
M("""**Reading.** With the same budget, FCG-Net reaches 0.739 (Home Credit) and 0.700 (Lending Club); XGBoost stays
higher (p < 0.01). With the validation-chosen learner the gap to the best boosting model is at most 0.004, and
FCG-Net leads in Freddie Mac 2008 (0.833, p < 0.001). `p_vs_FCG-A` and `p_vs_FCG-B` are DeLong tests."""),
M("## 7. Lending Club out-of-time test"),
Cc("""if RUN:
    import subprocess
    subprocess.run([sys.executable, "-m", "extra_checks.lendingclub_oot"], cwd=ROOT, check=True)
o = pd.read_csv(out_path("lendingclub_out_of_time.csv"))
display(o.pivot(index="score", columns="set", values="roc_auc").round(4))
display(o[["set", "score", "roc_auc", "ap", "fcg_minus_score", "p"]].round(4))"""),
M("""Design fixed before running: train on 2007-2013 loans (15% held for validation), test on 2014, 2015 and 2016.
`fcg_minus_score` = ROC-AUC of FCG (grid) minus the score (DeLong `p`). FCG beats FICO by 0.08-0.11 each year, beats
the grade in 2014, ties it in 2015 and trails it by 0.004 in 2016. The credit part adds at most 0.0003 over the FRS,
so its gain on Freddie Mac comes with the 2008 crisis, not with every time shift."""),
M("## 8. Trust Completion on Wikipedia adminship votes (wiki-RfA)"),
Cc("""if RUN:   # needs data/wiki-RfA.txt.gz from https://snap.stanford.edu/data/wiki-RfA.html
    import subprocess
    subprocess.run([sys.executable, "-m", "extra_checks.wiki_rfa"], cwd=ROOT, check=True)
print(pd.read_csv(out_path("wiki_rfa_summary.csv"), header=None, names=["item", "value"]).to_string(index=False))
display(pd.read_csv(out_path("wiki_rfa_trust_completion.csv")).round(4))"""),
M("""Design fixed before running, the same as on Bitcoin (time split 70/15/15, main settings). About 22% of votes oppose,
against 4-6% of Bitcoin ratings. Trust Completion and the bias prior tie (test RMSE 0.4198; training mean 0.4231).
Most test votes are on candidates with no training vote, where every method can use only the voter's bias."""),
M("## 9. DGraphFin: trained GraphSAGE GNN fused into the FRS, and risky communities"),
Cc("""if RUN:   # GraphSAGE in NumPy, about 1 hour on 2 CPU cores; communities about 15 minutes
    import subprocess
    subprocess.run([sys.executable, "-m", "extra_checks.dgraph_gnn"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "extra_checks.dgraph_communities"], cwd=ROOT, check=True)
display(pd.read_csv(out_path("dgraphfin_gnn_results.csv")).round(4))
print(pd.read_csv(out_path("dgraphfin_gnn_settings.csv"), header=None, names=["item", "value"]).to_string(index=False))
display(pd.read_csv(out_path("dgraphfin_communities.csv")))"""),
M("""Design fixed before running. GraphSAGE alone reaches 0.779 ROC-AUC / 0.042 AP (DGraph paper: 0.778 / 0.043).
Its cross-fitted score does not lift the hybrid FRS (AP change -0.001 [-0.003, 0.003]): the SIGN features already
carry the neighbour signal. The ten Leiden communities with the highest mean risk hold 2.9% fraud among test users
(2.3x the base rate); test users above the validation cut-off are 7.3% fraud (5.8x). The community ranking uses the
hybrid FRS: the planned fusion FRS equals it in test AP, and its all-user scores were lost to an out-of-memory stop."""),
M("## 10. Shapley explanation of the Home Credit case-study borrowers"),
Cc("""if RUN:
    import subprocess
    subprocess.run([sys.executable, "-m", "extra_checks.case_shap"], cwd=ROOT, check=True)
display(pd.read_csv(out_path("homecredit_case_shap.csv")))"""),
M("""Permutation Shapley values on the FRS log-odds (200 training borrowers as background); `base + sum = log_odds`
for every borrower. TreeSHAP is not used because the FRS's categorical split breaks its additivity."""),
M("## 11. Cold-start (inductive) trust for users with no training rating"),
Cc("""if RUN:   # about 1 minute
    import subprocess
    subprocess.run([sys.executable, "-m", "extra_checks.cold_start"], cwd=ROOT, check=True)
display(pd.read_csv(out_path("cold_start_trust_summary.csv")))
display(pd.read_csv(out_path("cold_start_trust.csv")))"""),
M("""Design fixed before running (`extra_checks/PREREG_cold_start.md`). The receiver bias of a new user is predicted
from what they did as a rater. It does not beat the bias prior: RMSE change -0.0001 (Alpha), -0.0010 (OTC), +0.0010 (RfA).
Over 99% of new Bitcoin targets and 90% of new RfA candidates had given no rating either, so there is nothing to learn from."""),
M("## 12. Fake-rating (sybil) attack on Bitcoin"),
Cc("""if RUN:   # about 35 minutes (Alpha) and 60 minutes (OTC) on 2 CPU cores
    import subprocess
    for name in ["alpha", "otc"]:
        subprocess.run([sys.executable, "-m", "extra_checks.sybil_attack", name], cwd=ROOT, check=True)
display(pd.concat([pd.read_csv(out_path(f"sybil_attack_{n}.csv")) for n in ["alpha", "otc"]]))"""),
M("""Design fixed before running (`extra_checks/PREREG_sybil.md`). Each fraud user gets k fake accounts that rate them +10.
Models are trained on clean data. FG and REV2 goodness fall below 0.5 on both networks. GTS holds up (Alpha 0.69 to 0.91,
OTC 0.72 to 0.77 at k = 5), because fake praise makes completed trust less consistent. The FRS is the weak point on OTC
(0.70 to 0.50), pulling the FCG Score to 0.64 (k = 5) and 0.55 (k = 10)."""),
M("## 13. Adaptive (camouflage) attack and FRS hardening"),
Cc("""if RUN:   # about 25 minutes (Alpha) and 45 minutes (OTC) on 2 CPU cores
    import subprocess
    for name in ["alpha", "otc"]:
        subprocess.run([sys.executable, "-m", "extra_checks.sybil_adaptive", name], cwd=ROOT, check=True)
A = pd.concat([pd.read_csv(out_path(f"sybil_adaptive_{n}.csv")) for n in ["alpha", "otc"]])
display(A[A.scenario == "adaptive5"][["dataset", "score", "auc_clean", "auc_attacked", "auc_drop", "auc_drop_low", "auc_drop_high"]])"""),
M("""Design and thresholds fixed before running (`extra_checks/PREREG_sybil_adaptive.md`). Fake accounts copy honest users:
they rate the victim like well-rated users are rated and rate five other users. GTS loses 0.016 (Alpha) and 0.020 (OTC) ROC-AUC
at k = 5, inside the 0.05 rule. Training the FRS on clean plus naively attacked copies (FRS-aug) met the pre-set rule
(FCG attacked 0.692 vs 0.683 on Alpha, 0.772 vs 0.756 on OTC; clean cost 0.025 and 0.007). The gain is small, and the
naive-attack gain is in-family. Only fraud users get fake accounts, so the added links can themselves signal fraud.
Dropping the trust features (FRS-notrust) was not useful on OTC."""),
]
nbf.write(nb, "notebooks/09_Extra_Checks.ipynb")
print("written")
