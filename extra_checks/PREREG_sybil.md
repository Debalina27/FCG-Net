# Pre-registration: fake-rating (sybil) attack

Written on 2026-12-12, before any code for this test was run.

## Question
If each fraud user makes fake accounts that give them top ratings, how much does each score lose
in finding fraud users? Scores: FCG, FRS, GTS, ATS, FG goodness, REV2 goodness.

## Data and labels
Bitcoin OTC and Bitcoin Alpha, the paper's "future bad ratings" label and the same eligible users.
The label uses later ratings only, so the attack does not change it.

## Attack (fixed)
- Attacked users: every labelled fraud user.
- Each gets k new fake accounts, k in {2, 5, 10}. Each fake gives the fraud user a +10 rating.
  The fakes also rate each other +10 in a ring (k >= 2), so they look active.
- Fake ratings are placed in the training period, at random times in its last 10%
  (seed 42). Nothing else changes.

## Defender (fixed)
- The defender's models are fitted on clean data before the attack (an evasion attack).
- FRS: same model and 5x5 cross-validation as the paper. In each fold the model is fitted on clean
  features and scores the test fold's attacked features.
- Trust Completion, GTS, ATS, FG and REV2 are recomputed on the attacked ratings (they are
  unsupervised and run again on new data). Scaling uses original users only.
- FCG: 200 repeated 50/50 splits as in the paper. Weights are chosen on the clean validation half
  and applied to the attacked test half.

## Evaluation (fixed)
- Primary: ROC-AUC drop (clean minus attacked) at k = 5, per score, mean and 95% range over the
  200 paired splits.
- Also: k = 2 and k = 10, and AP. Both datasets are reported, whatever the result.
