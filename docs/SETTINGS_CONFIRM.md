# Frozen: single confirmatory run on the 80 test participants (committed 13 Dec 2026, before the run)

Code: tools/v2_confirm.py. Nothing is tuned on these participants; every method and setting is the one used on the
24 development participants (tools/v2_lostcal_dev2.py, v2_dropfit.py, v2_deep.py). Masks: 8 or 16 of 64 channels lost
per test trial (run 12), default_rng([20261215, participant, k, draw, trial]).

## Claims tested (paired Wilcoxon over participants; Holm correction over the six tests; confirmed if adjusted p < 0.05 at both 8 and 16)
- C1. Deep decoder (EEGNet trained on the 24 development participants, no augmentation): filling from the person's
  calibration covariance gives a lower prediction-change rate than spherical spline.
  This was seen on development data after the pre-written rule of tools/v2_deep.py failed; it is tested here for the first time as a claim.
- C2. Covariance decoder (per person, fixed after calibration): calibration fill + covariance correction gives a
  lower prediction-change rate than spherical spline.
- C3. Error on the lost samples (MAE): calibration fill lower than spherical spline.

## Reported without a claim
Drop the lost channels and refit (covariance decoder): on development data it is better than C2's method; reported
beside it. EEGNet trained with channel dropout; fills with the residual added; zero fill; balanced accuracy.

## Limits known before the run
- 24 of the 80 were already used once for C2 with the preprint's masks (results/v2_ref); C2 is also reported on the
  56 never-used participants alone. For C1 all 80 are unused.
- One dataset, simulated loss, random channels per trial, one session.
- After this run the test participants are used; no further method choice may rest on them.
