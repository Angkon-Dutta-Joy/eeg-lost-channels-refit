# Frozen: channels lost for the whole test session (committed 14 Dec 2026, before the run)

Code: tools/v2_persist.py. Reason: a new random set of lost channels per trial is
unrealistic; real failures persist and are often neighbouring electrodes.

## What changes
Only the loss pattern. One set of 8 or 16 lost channels per participant and draw, kept for every trial of run 12.
- random: channels drawn at random.
- cluster: one random channel and its nearest electrodes (Euclidean distance between standard positions).
Masks: default_rng([20261216, participant, k, draw, kind]), 10 draws per kind.

## What does not change
Methods, settings and the four trained EEGNet models of the confirmatory run (docs/SETTINGS_CONFIRM.md,
tools/v2_confirm.py). Nothing is tuned. Drop-and-refit is now one refit per draw.

## Claims tested (paired Wilcoxon over the 80 participants, both kinds, 8 and 16 lost)
The same C1, C2, C3 as the confirmatory run. Reported beside them without a claim: drop-and-refit against
fill + correction (prediction change and balanced accuracy), EEGNet trained with channel dropout, plain network +
calibration fill against dropout-trained network + spline.

## Limit stated before the run
The 80 test participants were already used once (confirmatory run, per-trial random loss). This is a second test
condition on the same people with unchanged methods, not an independent confirmation. Every result is reported,
including any claim that fails here.
