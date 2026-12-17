# Frozen: corrupted channels with a detector (written 16 Dec 2026, committed before the run)

Code: tools/v2_corrupt.py. Reason: in all earlier runs the lost channels were
deleted from clean data and their identity was given to every method. A failing electrode gives a flat line or
noise and has to be detected first.

## Data, decoder, channel sets
- EEGMMIDB, the 80 test participants, and Cho 2017, all 52 participants; caches and splits unchanged.
- Tangent-space decoder only, settings unchanged (tools/v2_persist.py, tools/v2_cho.py).
- Whole-session loss, random and cluster, k = 8 and 16, the SAME channel sets as the earlier runs
  (seeds 20261216 and 20261217), draws 0 to 4 only (5 of the 10 draws, to limit run time).

## Corruption (test part only; calibration data stay clean)
- flat: the k channels are set to zero in every test trial.
- noise: the k channels are replaced in every test trial by independent Gaussian white noise with standard deviation
  3 times that channel's standard deviation over the calibration trials (1 to 40 Hz data).
  Noise generator: default_rng([20261218, participant, k, draw, kind index, 1]).

## Detector (fixed here, not tuned)
For each channel, variance over all test trials divided by variance over all calibration trials (1 to 40 Hz data).
A channel is flagged when the ratio is below 1/4 or above 4. No labels are used.
If fewer than 16 channels remain unflagged, nothing is handled (counted and reported).

## Arms (prediction change against the all-channel decoder on the clean test data; balanced accuracy)
- none: the fixed decoder is applied to the corrupted trials.
- spline, cal+cc, dropfit with the FLAGGED channels treated as lost (false alarms are also treated as lost; missed
  channels stay corrupted in the data). Settings as before (lambda 0.01; correction from 8 to 30 Hz calibration trials).
- For reference, from the earlier result files: the same methods with the true set given and clean deletion.
Also reported: fraction of corrupted channels flagged, number of clean channels flagged per draw, and the number of
channels flagged when nothing is corrupted.

## What is expected (stated before the run; everything is reported whatever the outcome)
E1. Doing nothing changes more predictions than each of the three handling methods, in every condition.
E2. With the detector, drop-and-refit has the smallest mean loss of balanced accuracy of the three methods.
Tests: two-sided Wilcoxon over participants, Holm over the conditions of each expectation within a data set.

## Limits known before the run
The corruption is strong and the detector simple; mild corruption (for example a noisy channel with normal variance)
is not covered. Participants were all scored before with the same decoder. This is a robustness check, not a
confirmation. A change of variance between calibration and test that is not caused by the simulated corruption will
be flagged as well; this is part of what the run measures.
