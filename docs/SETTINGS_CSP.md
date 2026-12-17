# Frozen: second classical decoder, CSP + LDA (committed 16 Dec 2026, before the run)

Code: tools/v2_csp.py. Reason: all covariance-decoder results rest on one decoder
(tangent space + logistic regression), which is weak on these data. No CSP result has been computed.

## Decoder (fixed here, nothing tuned)
8-30 Hz; OAS covariance per trial; class covariance = mean of the class's calibration trial covariances;
CSP filters = generalised eigenvectors of (C_left, C_left + C_right), 3 from each end; feature = log(w' C w);
LDA, lsqr solver, automatic shrinkage. Fitted per person on all channels of the calibration data.

## Everything else unchanged
Participants, splits, whole-session loss (random and cluster, 8 and 16, 10 draws) and the same masks as
tools/v2_persist.py (EEGMMIDB, 80 test participants) and tools/v2_cho.py (Cho 2017, 52 participants, main-run
preparation); spline, calibration fill (ridge 0.01), covariance correction, drop-and-refit.

## What is asked (robustness analysis on already-used participants, not a new confirmation)
Do the two orderings seen with the first decoder hold with this one, in all four conditions on both datasets?
- fill + correction below spline in prediction change;
- drop-and-refit below fill + correction.
Paired Wilcoxon over participants. Every result is reported, including any ordering that does not hold.
