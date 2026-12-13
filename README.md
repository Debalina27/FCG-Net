# FCG-Net on real data

FCG-Net gives each borrower one score from three parts:

- **FCS / ATS** – credit score (FCS for borrowers with credit history, ATS for new-to-credit borrowers)
- **GTS** – trust score, after **Trust Completion** fills the missing trust
- **FRS** – fraud risk from a gradient-boosted model that also uses the borrower's network

`FCG = w1·(FCS or ATS) + w2·GTS + w3·(1 − FRS)`, shown as `300 + 600·FCG` (CIBIL range).

Each part learns from the real dataset that has its data. Rows from different datasets are never joined.

**Everything in one notebook:** `notebooks/FCG-Net_Full.ipynb` runs Part A (all datasets), Part B (fairness, explainability, sensitivity) and ends with the two summary tables (`outputs/summary_partA.csv`, `outputs/summary_partB.csv`). It also has the Freddie Mac out-of-time check, the age-gap fix, DeLong tests, calibration and 5 random seeds. It takes about 1–1.5 hours on a 2-core CPU; switches at the top skip the slow parts. The separate notebooks below hold the same work split by part, for running one part on its own.

| Notebook | Dataset | What it builds and tests |
|---|---|---|
| `01_HomeCredit_credit.ipynb` | Home Credit | FCS (existing), ATS (new-to-credit), FRS, FCG (grid and stacking); effect of the past-credit history tables |
| `02_LendingClub_credit.ipynb` | Lending Club | FCS, FRS, FCG (grid and stacking); comparison with FICO and Lending Club grade |
| `03_DGraphFin_network.ipynb` | DGraphFin | network features, SIGN graph features, FRS ablation, GNN baseline |
| `04_IEEECIS_network.ipynb` | IEEE-CIS | shared-item network, network features, FRS ablation, GNN baseline, network variants and low-history accounts |
| `05_Bitcoin_full_FCG.ipynb` | Bitcoin OTC, Alpha | Trust Completion (signed Laplacian), ATS, GTS, FRS and the full FCG on the same users; trust-feature ablation; two labels (future bad ratings, REV2 ground truth); hard cases; trust baselines (Fairness-Goodness, REV2); 200 repeated splits |
| `06_PartB_fairness_explainability_sensitivity.ipynb` | Home Credit, Bitcoin | fairness (NTC/existing, women/men, age) and closing the age gap, explanations (weights, FRS importance, per-borrower reasons), sensitivity (FCG weights, minimum weight, Trust Completion settings), statistics (DeLong, calibration, 5 seeds); run after 02, 05 and 07 |
| `07_FreddieMac_out_of_time.ipynb` | Freddie Mac | out-of-time check: train on 2006 loans, test on 2007 and 2008 |
| `08_Figures.ipynb` | all | draws the paper figures into `paper_figures/` (PNG and PDF); run last |
| `09_Extra_Checks.ipynb` | Bitcoin, Home Credit, Lending Club, Freddie Mac | reviewer checks: Trust Completion with sparser trust (10–100% of ratings), negative-rating detection, fraud gain of completed trust under sparser trust, LightGBM / XGBoost / CatBoost baselines, equal-budget FRS and validation-chosen FRS learner, Lending Club out-of-time test, Trust Completion on Wikipedia adminship votes (needs `data/wiki-RfA.txt.gz` from https://snap.stanford.edu/data/wiki-RfA.html to rerun), a trained GraphSAGE fused into the FRS and risky Leiden communities on DGraphFin, Shapley explanations of the case-study borrowers, cold-start trust for new users, a fake-rating (sybil) attack on Bitcoin, an adaptive (camouflage) attack with a hardened FRS, published DGraphFin results; reads saved results, set `RUN = True` to rerun (10 minutes to about 1 hour each) |

## Folder layout

```
FCG-Net_Final_Model/
  README.md            this file
  requirements.txt     Python packages
  fcgnet/              shared code (features, network, Trust Completion, scores, metrics, figures)
  notebooks/           FCG-Net_Full.ipynb and the nine notebooks above (already run, with outputs)
  extra_checks/      scripts for the notebook 09 checks (sparsity.py, sparsity_fraud.py, boosting.py, fair_frs.py, lendingclub_oot.py, wiki_rfa.py, dgraph_gnn.py, dgraph_communities.py, case_shap.py, cold_start.py, sybil_attack.py, sybil_adaptive.py; PREREG_*.md hold the designs fixed before running)
  prep/                scripts that built the dataset files from the raw public data
  data/                put the dataset files here (see "Data")
  outputs/             result tables and saved scores written by the notebooks
  paper_figures/       every figure used in the paper (PNG 300 dpi and PDF)
```

`outputs/` keeps every result table and the scores that notebooks 06 and 08 read.
The large per-user score files of DGraphFin and IEEE-CIS are left out; notebooks 03 and 04 write them again.

## Paper figures

All figures are in `paper_figures/`. Notebook `08_Figures.ipynb` redraws them from the saved results.
The architecture figure is drawn in LaTeX (TikZ) by `fcg_architecture.tex`.

| Paper figure | File in `paper_figures/` | Shows |
|---|---|---|
| Fig. 1 | drawn inside the paper (pgfplots) | Retail credit access in India (TransUnion CIBIL) |
| Fig. 2 | `fcg_architecture` (.pdf, .png, .tex) | FCG-Net architecture |
| Fig. 3 | `fig11_cna_example` | The five CNA features for one borrower |
| Fig. 4 | `fig10_network_example_dgraphfin` | A real DGraphFin neighbourhood |
| Fig. 5 | `fig1_partA_auc_vs_baseline` | FCG-Net vs the strongest baseline on each dataset |
| Fig. 6 | `fig3_freddie_out_of_time` | Freddie Mac out-of-time test |
| Fig. 7 | `fig2_network_ablation` | Network features on DGraphFin and IEEE-CIS |
| Fig. 8 | `fig4_bitcoin_repeated_splits` | Bitcoin fraud ROC-AUC over 200 splits |
| Fig. 9 | `fig5_trust_completion_rmse` | Trust Completion error by number of ratings |
| Fig. 10 | `fig12_trust_sparsity` | Trust Completion when only 10-100% of training ratings are kept (notebook 09) |
| Fig. 11 | `fig9_calibration` | Calibration of the stacked FCG PD |
| Fig. 12 | `fig6_fairness` | Approval rates and the age-gap fix |
| Fig. 13 | `fig8_frs_importance` | FRS feature importance (Home Credit) |
| Fig. 14 | `fig7_sensitivity` | Sensitivity of FCG weights and Trust Completion settings |

## Data

The data comes as a separate file, `FCG-Net_Real_Datasets.zip` (14 data files, about 240 MB).
Unzip it into `data/`, so the files sit in `data/FCG-Net_Real_Datasets/`:

```
data/FCG-Net_Real_Datasets/
  homecredit_borrowers.csv.gz   homecredit_history.csv.gz   homecredit_groups.csv.gz
  lendingclub_loans.csv.gz      freddie_loans.csv.gz
  dgraphfin.npz                 ieeecis_transactions.csv.gz
  bitcoin_alpha_ratings.csv.gz  bitcoin_otc_ratings.csv.gz
  bitcoin_alpha_rev2_labels.csv bitcoin_otc_rev2_labels.csv
  README.txt   data_dictionary.csv   SHA256SUMS.txt
```

The README and data dictionary inside that zip explain every file and column.
The scripts in `prep/` show how the files were built from the raw public downloads:
`make_datasets.py` (Home Credit, Lending Club, IEEE-CIS, DGraphFin, Bitcoin),
`make_homecredit_history.py` (Home Credit history tables) and `make_freddie.py` (Freddie Mac sample files).
They are not needed to run the notebooks.

## Run in Jupyter

```
pip install -r requirements.txt
cd notebooks
jupyter notebook
```
Open a notebook and run all cells. Notebooks 01–05 and 07 are independent; 06 uses the scores saved by 01, 02, 05 and 07; 08 draws the paper figures from all saved results into `paper_figures/`.

## Run in Google Colab

1. Upload the whole folder to Google Drive as `MyDrive/FCG-Net-Real` (with the data in `data/`).
2. Open a notebook from Drive in Colab and run all cells. The first cell mounts Drive and finds the project.
   If you put the folder elsewhere, change `PROJECT` in the first cell.

## Running time (2-core CPU, 7 GB RAM)

Home Credit about 1 min, Lending Club about 4 min, DGraphFin about 10 min, IEEE-CIS about 4 min,
Bitcoin about 25–30 min (Trust Completion), Part B about 25 min. No GPU is needed.

## Rules the code follows

- Train / validation / test splits (70 / 15 / 15); DGraphFin uses its official split; IEEE-CIS and Bitcoin are split by time.
- Every setting is chosen on validation; results are reported on test.
- Bitcoin FCG weights are chosen on a validation half of the labelled users and tested on the other half, repeated 200 times (mean and 95% range).
- NFR uses training labels only. On Bitcoin, all features come from the oldest 70% of ratings and the label from the newest 30%.
- Lending Club: only finished loans; columns known only after the loan starts are not used; the monthly instalment is not used because it is computed from Lending Club's own interest rate.

## Note on one large result file

`outputs/lendingclub_scores.csv` (161 MB) is not in this repository because it is too large for GitHub.
Notebook 02 (`02_LendingClub_credit.ipynb`) writes it again when you run it with the Lending Club data in `data/`.
Notebook 06 reads it, so run notebook 02 first.
