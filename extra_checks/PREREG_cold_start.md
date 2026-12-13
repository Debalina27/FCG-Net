# Pre-registration: cold-start (inductive) trust for new users

Written on 2026-12-12, before any code for this test was run.

## Question
Can we predict the trust that a user will receive, when that user received no rating in training
("cold" target), better than the bias prior, which can only use the rater's bias for them?

## Data and split
Bitcoin OTC, Bitcoin Alpha and Wiki-RfA. The same time split as in the paper (70 / 15 / 15).
All features are built from training ratings only.

## Method (inductive receiver bias)
- The bias prior is M_ij = g + b_i + c_j. For a cold target, c_j = 0.
- We predict c_j from what the user did as a **rater** in training, which is known for cold users too:
  number of ratings given, mean trust given, spread of trust given, share of negative ratings given,
  rater bias b_i, days active, number of months active, mean c_k of the users they rated,
  mean trust those users received, PageRank on the out-graph only, and a flag for "gave no rating".
  No feature uses ratings the user received.
- The model is fitted on warm users (1 or more training ratings received), with target c_j and
  weight = number of training ratings received. Model: HistGradientBoostingRegressor
  (max_iter 200, learning_rate 0.05, max_leaf_nodes 15, min_samples_leaf 20, l2 1.0, random_state 42).
- A shrink factor s in {0, 0.1, ..., 1} for the predicted c_j is chosen on **validation ratings to
  cold targets** (lowest RMSE). s = 0 gives back the bias prior.
- Warm targets keep the paper's model unchanged; only cold targets change.

## Evaluation (fixed)
- Primary: test RMSE on ratings to cold targets, inductive vs bias prior.
  1,000 bootstrap resamples of cold **targets** (clustered), 95% interval of the difference.
  A win means the whole interval is below 0.
- Secondary: ROC-AUC and AP for negative ratings in the cold group; same split into
  "cold target who gave ratings in training" vs "fully new".
- Also shown: training mean and the rater-only prior.
- All three datasets are reported, whatever the result.
