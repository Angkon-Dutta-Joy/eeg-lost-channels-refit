# Frozen: two-session data set (BCI Competition IV 2a), written 17 Dec 2026 and committed before any run of our methods

Code: tools/v2_bci2a.py. Reason: all earlier data are from one session, and
the benchmark (arXiv 2612.12584) has a two-session data set that we had not used.

## Data and decoder (the benchmark's protocol, from its code at commit c0efa23)
- 9 participants, 22 EEG channels, 250 Hz, 4 classes (left hand, right hand, feet, tongue), 288 trials per session.
- 1 to 40 Hz zero-phase FIR on the continuous data, trials 2 to 6 s after trial start (1000 samples), mean removed per
  trial and channel, no re-referencing, artefact-marked trials kept.
- Tangent-space decoder as before (8 to 30 Hz Butterworth 4, OAS, tangent space, logistic regression C = 1), fitted on
  all 288 trials of session T (first day) and tested on all 288 trials of session E (second day). Four classes.
- Stated difference: we read the BNCI Horizon .mat files run by run; the benchmark reads the competition's GDF files.
- Calibration covariance for the fill: continuous session-T runs, 1 to 40 Hz. Correction: 8 to 30 Hz session-T trials.
  Ridge 0.01 as before. Nothing is tuned on this data set. CSP + LDA is not run (our implementation is two-class).

## Order
1. `check`: spline only, with the benchmark's per-trial channel sets (seed 20260719, 3 or 6 of 22 lost), compared with
   its published per-participant values. This is read first and only tests that data and decoder match. Reported
   whatever the agreement.
2. `ref`: all methods with the benchmark's per-trial channel sets (reference values beside the published ones; per-trial
   refitting; no claim).
3. `persist`: whole-session loss, random and neighbouring, k = 3 and 6, 10 draws,
   default_rng([20261221, participant, k, draw, kind]). This is the confirmatory analysis.

## Claims (whole-session loss, 9 participants, two-sided Wilcoxon signed-rank over participants)
- B1 (primary): balanced accuracy of drop and refit is higher than that of spherical spline in each of the four
  conditions; Holm over the four tests; the claim holds if all four adjusted p are below 0.05. (With 9 participants
  the smallest possible two-sided p is 0.0039, so this needs the same direction in all 9 for each condition or close.)
- B2 (secondary, no significance required): the mean balanced accuracy of drop and refit is not below that of
  calibration fill with correction in any of the four conditions. Reported with paired differences and 95% bootstrap
  intervals; the Wilcoxon p is given, and with n = 9 a non-significant result is not evidence of equivalence.
- B3 (secondary): calibration fill with correction changes fewer predictions than spline (C2 on a second session);
  Holm over four tests.
Everything is reported whatever the outcome, including the loss of each method against the all-channel decoder.

## Limits known before the run
Nine participants. The decoder and data are those of the benchmark; four classes instead of two; 22 channels, so 3 and
6 lost channels are 14% and 27% of the montage (8 and 16 of 64 are 12.5% and 25%).
