# Frozen: deep decoder on Cho 2017 (committed 16 Dec 2026, before any network was trained on this dataset)

Code: tools/v2_cho_deep.py. Data, split, loss patterns and masks as in docs/SETTINGS_CHO.md.
What is already known on this dataset: the covariance-decoder results of results/v2_cho/report.txt. No deep-decoder
result on this dataset has been seen.

## Networks
EEGNet-8,2 and training exactly as in tools/v2_confirm.py (Adam 1e-3, batch 64, 80 epochs, dropout 0.25, max-norm);
only the window length differs (384 samples). Two variants: plain, and trained with 0/8/16 random channels zeroed.
Two folds over participants (odd / even participant number); a participant is scored only by networks trained on
the other fold. Training uses all trials of the training participants. Input scaling: per channel, by the standard
deviation over the person's calibration trials. One training seed per network (7000 + fold).

## Scoring
Each participant's test part (last 40% of each class); fills computed from the calibration part (first 60%):
zero, spherical spline, calibration fill (ridge 0.01), and both with a calibration residual added.

## Claim (paired Wilcoxon over the 52 participants; random and cluster, 8 and 16 lost)
- C1. Plain network: calibration fill gives a lower prediction-change rate than spherical spline.
Reported beside it without a claim: balanced accuracy; the dropout-trained network; plain network + calibration fill
against dropout-trained network + spline; fills with the residual added; zero fill.
Every result is reported, including a failure of C1.
