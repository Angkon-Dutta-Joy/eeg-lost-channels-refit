# Settings: dimension-matched all-channel reference (written 17 Dec 2026, before the run)

Reason. The result that the refitted decoder loses almost nothing may only reflect an all-channel
decoder with too many channels for the number of calibration trials (30 trials, 64 channels on EEGMMIDB).
Drop and refit is a decoder with fewer inputs, so it should also be compared with an all-channel decoder of
the same dimension.

Method (tangent-space decoder only; no channels are lost in this analysis).
- Trials filtered 8 to 30 Hz (Butterworth order 4, zero phase), OAS covariance per trial, as in the main analyses.
- W = the d eigenvectors with the largest eigenvalues of the arithmetic mean of the calibration OAS covariances
  (calibration trials only, labels not used).
- Every trial covariance C is replaced by W' C W (d x d). The decoder (tangent space at the Riemannian mean,
  logistic regression C=1, random_state 20260816) is fitted on the calibration trials and applied to the
  unaltered test trials.
- d: EEGMMIDB (80 test participants) and Cho 2017 (52): 56, 48, 32, 16 (64 = existing all-channel decoder).
  BCI IV 2a (9; fit on session T, test on session E): 19, 16, 11 (22 = existing).
- Measure: balanced accuracy on the test trials. Deterministic; no draws.

Reported.
- Mean balanced accuracy for each d beside the all-channel decoder, with paired difference, 95% bootstrap
  interval (10,000 resamples, seed 0) and two-sided Wilcoxon test (PCA-d minus all-channel).
- Drop and refit (existing whole-session results, mean over 10 draws) minus the PCA reference of the same
  dimension (56 and 48; 19 and 16), same statistics, for random and neighbouring loss.

Reading fixed in advance (no directional claim).
- If the PCA reference of the matched dimension is more accurate than the all-channel decoder, the all-channel
  decoder was over-parameterised and the loss of drop and refit must be stated against the matched reference.
- If it is not, the dimension explanation is not supported for that data set.
Either result is reported. Holm adjustment over the d values within a data set.
