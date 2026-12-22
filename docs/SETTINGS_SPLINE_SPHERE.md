# Settings: spherical spline with the standard sphere fit (written 22 Dec 2026, before the run)

Reason. In all analyses so far the spline fill uses the interpolation matrix of MNE-Python directly on the
montage positions, as the code of the benchmark does. The public method `interpolate_bads` of MNE-Python
first fits a sphere to the electrode positions and subtracts its origin. This analysis checks whether the
spline results depend on that step.

Status: sensitivity analysis, added after all other runs, when the manuscript was complete. No claim.
All participants below were scored before with the same decoder and the same lost-channel sets.

Data, decoder, loss patterns.
- EEGMMIDB (80 test participants; 8 and 16 lost), Cho 2017 (52; 8 and 16), BCI IV 2a (9; fit on session T,
  test on session E; 3 and 6 lost). Tangent-space decoder only, fitted once per participant on all channels
  (fixed decoder), settings of the whole-session analyses.
- The lost-channel sets are those of the whole-session analyses (same seeds, 10 draws, random and
  neighbouring), plus the ten sensorimotor channels of docs/SETTINGS_FILLFIT.md as one fixed set.
- The script recomputes the benchmark spline for every draw and stops if its mean balanced accuracy differs
  from the stored whole-session result (tolerance 1e-9).

Arms.
- spline: the benchmark spline, as before (`_make_interpolation_matrix` on the montage positions,
  regularisation 1e-5).
- spline_std: the standard path. The interpolation matrix is taken from the public method
  `Raw.interpolate_bads()` of MNE-Python 1.9.0 with its defaults (spline, origin 'auto', i.e. sphere fitted
  to the digitised EEG positions of the montage), by applying the method to an identity matrix. The montage
  is the one used before for each data set (standard_1005; biosemi64 for Cho 2017). Fill, then band-pass,
  as in the whole-session scripts; single-precision fill on BCI IV 2a as in tools/v2_bci2a.py.
- spline_std+cc: spline_std with the covariance correction of the main analyses (stored, reported only in
  the supplement if at all).

Measure: balanced accuracy on the test trials, mean over the 10 draws per participant.

Reported.
- Mean balanced accuracy of spline_std beside spline for the 12 conditions and the sensorimotor set, and the
  paired difference spline_std minus spline with a 95% bootstrap interval (10,000 resamples, seed 0).
- Drop and refit minus spline_std (drop and refit from the stored whole-session results): paired difference,
  95% bootstrap interval, two-sided Wilcoxon test, Holm adjustment over the four conditions within a data set.
  The same for spline, from the stored results, for comparison.
- The largest absolute difference between the two interpolation matrices, as a check that the two paths differ.
- The benchmark spline stays in the main tables and figures. The result of this analysis is reported
  whichever way it goes.

Script: tools/v2_spline_sphere.py. Output: results/v2_spline_sphere/<data set>.json.
