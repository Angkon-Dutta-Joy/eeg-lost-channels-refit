# Settings: Riemannian imputation of Rodrigues, Congedo and Jutten (2019) as a comparator (written 17 Dec 2026, before the run)

Reason. A Riemannian method for missing channels is a natural comparator. The two papers already
cited do not apply to a complete calibration set with channels absent from every test trial: the masked mean of
Yger et al. (2020) equals the ordinary mean when the training matrices are complete, and the EM of
Hippert-Ferrer et al. (2022) leaves the lost block at its initial value when a channel is absent for a whole
trial. Rodrigues, Congedo and Jutten, "A data imputation method for matrices in the symmetric positive definite
manifold" (GRETSI 2019, hal-02321587) treats exactly this setting. Read in full before this file was written.

Method (their equations 5, 7, 9, 11 and section 3.4), arm name `rcj`.
- X_i: OAS covariances of the 8 to 30 Hz calibration trials with all n channels. M_X: their Riemannian
  (affine-invariant) mean. d_X: sum of squared Riemannian distances of the X_i to M_X.
- For a lost set of p channels: the same quantities M_Y, d_Y from the OAS covariances of the calibration trials
  with those channels removed (m = n - p channels).
- For a test trial with OAS covariance Y of the m observed channels:
  Y_rct = M_Y^{-1/2} Y M_Y^{-1/2};  Y_str = Y_rct^s with s = d_X / d_Y;
  Y_exp = blockdiag(Y_str, I_p), channels ordered (observed, lost);
  Y_imp = M_X^{1/2} Y_exp M_X^{1/2} (M_X in the same order), then returned to the original channel order.
- The fixed all-channel tangent-space decoder is applied to Y_imp. (The authors used Ledoit-Wolf covariances and
  an MDM classifier; we keep our covariance estimator and decoder so that only the handling of the lost
  channels differs between arms. This is stated in the paper.)

Data and channel sets: identical to the existing whole-session analyses (same participants, same 10 draws per
condition, same seeds): EEGMMIDB 80 test participants and Cho 2017 52 participants (8 or 16 of 64, random or
neighbouring), BCI IV 2a 9 participants (3 or 6 of 22; fit on session T, test on session E).
Check of the channel sets: for the first participant of each data set the script recomputes drop and refit
for all 10 draws of every condition and asserts that the mean prediction change equals the stored value; it also
asserts for every participant that the all-channel accuracy equals the stored value.

Measures: prediction change against the all-channel decoder and balanced accuracy, mean over draws.

Comparisons (two-sided Wilcoxon over participants, bootstrap intervals, Holm over the four conditions within
each data set and comparison):
- R1 drop and refit minus rcj (balanced accuracy).
- R2 rcj minus spline (balanced accuracy).
- R3 calibration fill with correction minus rcj (balanced accuracy).
No directional claim is made; all three are reported whatever the outcome. Status: robustness check
(participants reused).
