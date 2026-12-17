# Settings: CSP + LDA on BCI Competition IV 2a (written 18 Dec 2026, before the run)

Reason. The two-session test used one decoder, the tangent-space decoder. CSP + LDA was run on the two
single-session data sets and not on this one. This analysis adds it.

Status: exploratory. No claim. The nine participants were scored before with the tangent-space decoder, and the
results of that decoder on this data set are known.

Decoder (fixed here, nothing tuned). The data set has four classes, so the two-class CSP of
docs/SETTINGS_CSP.md is used one class against the rest.
- 8 to 30 Hz (Butterworth order 4, zero phase), OAS covariance per trial, as in the main analyses.
- Class covariance = mean of the class's calibration trial covariances (session T).
- For each of the four classes: generalised eigenvectors of (C_class, sum of the four class covariances); the
  2 with the largest eigenvalues are kept. 8 filters, feature = log(w' C w).
- LDA, lsqr solver, automatic shrinkage, four classes. Fitted on session T, tested on session E.

Everything else as in docs/SETTINGS_BCI2A.md (whole-session analysis): 3 and 6 lost channels, random and
neighbouring, 10 draws, the same lost-channel sets (seed 20261221), spline, calibration fill (ridge 0.01), the
covariance correction added to the trial covariance before the features are taken, drop and refit.

Measures: balanced accuracy on session E; prediction change against the all-channel CSP + LDA decoder.

Reported: mean balanced accuracy and prediction change of every method in the four conditions; drop and refit
minus spline and minus calibration fill with correction, and drop and refit minus the all-channel decoder, as
paired differences with 95% bootstrap intervals and two-sided Wilcoxon tests, Holm adjustment over the four
conditions of each comparison. Every result is reported, including any order that differs from the one seen
with the tangent-space decoder.
