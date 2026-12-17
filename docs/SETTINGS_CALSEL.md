# Frozen: good performers selected on calibration data, and a refit reference for prediction change
(written 17 Dec 2026, committed before the run)

Code: tools/v2_calsel.py. Data: EEGMMIDB 80 test participants and Cho 2017, 52 participants; caches unchanged.
Decoders: tangent space and CSP + LDA, settings unchanged, all 64 channels.

## 1. Selection of good performers without test data
The earlier subgroup (all-channel TEST accuracy above 70%) is selected on the outcome. Replacement:
- Stratified 5-fold cross-validation on the CALIBRATION trials only (sklearn StratifiedKFold, shuffle, random_state
  20261219), decoder refitted in each fold, balanced accuracy averaged over the 5 folds.
- A participant is a good performer for a decoder when this value is above 0.70. The threshold is the same as before
  and is not tuned. No test trial is used for the selection.
- For the selected participants the existing whole-session results (results/v2_test/persist_riem.json,
  results/v2_cho/riem.json, results/v2_csp/*.json) are summarised exactly as in the earlier subgroup table: accuracy
  after loss minus all-channel accuracy with 95% bootstrap interval, prediction change, and Wilcoxon tests of drop and
  refit against calibration fill with correction and against spline (balanced accuracy), with Holm over the 16 rows of
  each comparison. If a subgroup has fewer than 10 participants it is reported but not tested.
Expectation stated before the run: drop and refit has the smallest mean loss of balanced accuracy in the subgroup
rows. Everything is reported whatever the outcome. The earlier test-selected table moves to the supplement.

## 2. Reference for prediction change after refitting
Drop and refit changes the decoder, so some predictions change for that reason alone. Reference: the decoder is
refitted with ALL channels on a bootstrap resample of the calibration trials (drawn with replacement within each
class, same number per class; default_rng([20261220, participant, draw]), 10 draws) and applied to the unaltered test
trials. Reported: prediction change against the original all-channel decoder and balanced accuracy, per participant,
mean over draws. This is a description of refit variability, with no claim and no test.
