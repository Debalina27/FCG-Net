# Pre-registration: adaptive fake-rating attack and FRS hardening

Written on 2026-12-13, before any code for this test was run.
It extends PREREG_sybil.md (naive attack). The naive results stay in the paper unchanged.

## Why
In the naive attack (fakes give +10), GTS got *better* (Alpha 0.692 to 0.908). A reviewer can say the attack was too easy.
The FRS also fell on OTC (0.70 to 0.50). This test asks (1) whether GTS survives an attacker who copies honest
behaviour, and (2) whether the FRS can be hardened, with a defence fixed before looking at attacked results.

## Data, labels, splits
Bitcoin OTC and Alpha, the paper's future-bad-ratings label, same eligible users, same 200 repeated 50/50 splits
(seed 0 as in sybil_attack.py), same 5x5 cross-validated FRS, same weight search on the validation half.
Victims: every labelled fraud user. Fakes are placed at random times in the last 10% of the training period (seed 42).

## Adaptive attacker "camouflage" (no labels, no model access)
- k fake accounts per victim, k in {5, 10} (k = 5 is primary).
- Each fake rates the victim with a value drawn at random from the ratings received in training by
  "well-rated" users (at least 5 training ratings received and mean received rating in the top quartile).
  So the victim looks like a well-rated honest user, not like a +10 outlier.
- Each fake also rates m = 5 other users (not the victim; users with at least one training rating received),
  with values drawn from all training ratings, so the fake looks like a normal rater.
- The fakes of one victim rate each other in a ring with values drawn from all training ratings.

## Scores evaluated
- GTS and ATS (computed again on the attacked ratings), FCG.
- FRS variants (all computed in the same 5x5 CV; test-fold rows are scored on the scenario's features):
  - FRS-std: trained on clean features (as in the paper).
  - FRS-aug (defence 1, attack-augmented training): each training-fold row is used twice, with clean features
    and with features from a naive attack (k = 5, seed 7, +10 fakes). The naive evaluation attack is the
    same family (only the timing seed differs), so it is an in-family test. The adaptive attacker is a
    different family, so it is the out-of-family test and the primary one.
  - FRS-notrust (defence 2): drops all received-trust features (trust_mean, trust_spread, trusted_share and their
    neighbour averages), keeps network and activity features.
- FCG-std, FCG-aug, FCG-notrust: weights chosen on the clean validation half with the matching FRS, applied unchanged
  to attacked test halves.
- FG and REV2 are not re-run (they already fall below 0.5 under the naive attack).

## Scenarios
clean; naive k = 5 (seed 42); adaptive k = 5; adaptive k = 10.

## Outcome and thresholds (fixed now)
- Primary: mean ROC-AUC drop (clean minus attacked) at adaptive k = 5, per score and dataset, with the 2.5 and
  97.5 percentiles over 200 splits. AP drop is reported as well.
- A score is called robust if its mean drop is at most 0.05, and broken if its attacked ROC-AUC is below 0.5
  or its drop is at least 0.15. Anything between is reported as a partial loss.
- GTS is only called robust if it meets this rule on both datasets under the adaptive attack at k = 5.
- Defence 1 or 2 is called useful only if the attacked ROC-AUC of its FCG is higher than that of FCG-std on
  both datasets, at adaptive k = 5, and its clean ROC-AUC drops by no more than 0.03.
  Otherwise it is reported as not useful, and the paper keeps the FRS weakness as a stated limit.
- Both datasets and all variants are reported whatever the result. No threshold, defence or seed is changed after
  seeing attacked results.
