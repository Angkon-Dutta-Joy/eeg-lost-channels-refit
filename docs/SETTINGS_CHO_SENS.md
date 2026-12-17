# Frozen: sensitivity run on Cho 2017 (committed 16 Dec 2026, before the run)

Code: tools/v2_cho_sens.py. Reason: the main run on this dataset (docs/SETTINGS_CHO.md)
used the recording reference of the BioSemi amplifier and kept the dataset's marked bad trials.
This is a sensitivity analysis of an already-seen result, not a new confirmation; the main run stays the main run.

## What changes
1. Bad trials: every trial listed by the dataset (voltage criterion or EMG criterion) is removed from calibration
   and test. A participant is excluded if fewer than 20 calibration trials or 10 test trials per class remain;
   excluded participants are listed in the report. (Lists extracted to results/v2_cho/bad_trials.json before this
   file was written; no method result was computed from them.)
2. Average reference, applied so that no lost channel is used:
   - decoder: fitted on calibration data referenced to the average of all 64 channels;
   - test trial with lost channels: observed channels referenced to their own average; lost channels filled in that
     reference (calibration statistics transformed into the same reference); the filled trial is then referenced
     to the average of all 64 channels and classified;
   - covariance correction: the conditional covariance of the lost channels in the observed-average reference,
     carried into the all-channel average reference;
   - drop-and-refit: calibration and test referenced to the average of the observed channels;
   - error: against the true trial in the all-channel average reference.

## What does not change
Split (60% / 40%, chronological), masks, loss patterns, decoder, ridge 0.01, 10 draws, the tests.
The continuous-recording covariance still includes the segments of removed trials.

## Reported
The same comparisons as the main run (C2, C3, drop-and-refit against fill + correction), plus fill + correction
with calibration fill against the same correction with spline. Error is reported as a ratio, because the unit of
the stored values is not verified. Every result is reported.
