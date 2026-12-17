# Frozen: second dataset, Cho et al. 2017 (committed 16 Dec 2026, before any result on this dataset)

Code: tools/v2_cho.py. Reason: the earlier results rest on one data set with 15 test trials per person.
No result of any method on this dataset has been seen; nothing is tuned here.

## Data
GigaDB 100295, 52 participants, 64 EEG channels (BioSemi), 512 Hz, left/right hand motor imagery, 100 trials per class.
All participants and all trials are used (no exclusion of the dataset's marked bad trials).
Preparation as for EEGMMIDB: 1-40 Hz FIR, resample to 128 Hz, microvolts, per-trial per-channel mean removed.
Epoch: 0-3 s after the cue (the imagery instruction lasts 3 s). Electrode positions: standard biosemi64 montage.

## Split (per participant, chronological)
First 60 trials of each class = calibration (120), last 40 of each class = test (80).
The covariance used for the calibration fill comes from the continuous recording of the calibration part only.

## Loss
One set of 8 or 16 lost channels per participant and draw for the whole test part; random, or one random channel
with its nearest electrodes (cluster); 10 draws each; default_rng([20261217, participant, k, draw, kind]).

## Methods (unchanged from docs/SETTINGS_PERSIST.md)
Covariance decoder per person (OAS covariance, 8-30 Hz, tangent space, logistic regression) fitted on all channels
of the calibration part. Spline, calibration fill (ridge 0.01), each with and without covariance correction,
drop-and-refit.

## Claims (paired Wilcoxon over the 52 participants; both kinds, 8 and 16 lost)
- C2. Calibration fill + covariance correction: lower prediction-change rate than spherical spline.
- C3. Calibration fill: lower error on the lost samples than spherical spline.
Reported beside them without a claim: drop-and-refit against fill + correction; calibration fill without correction.

## Not in this run
C1 (deep decoder) needs networks trained on this dataset; it is a separate, later step with its own frozen file.
Every result is reported, including any claim that fails.

## Amendment, 16 Dec 2026, before any result
While preparing the data, participant 7 was found to have 120 trials per class, not 100. The split is therefore
stated as a fraction: the first 60% of each class = calibration, the last 40% = test (60/40 trials, or 72/48).
No result of any method had been computed when this was changed.
