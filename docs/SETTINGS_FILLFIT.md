# Settings: fill then refit, and loss of the sensorimotor channels (written 17 Dec 2026, before the run)

Reason. In the main comparison every fill is passed to the decoder fitted on all channels, and drop and refit
uses a decoder fitted on the remaining channels. Two things differ at once: whether the lost channels are
filled, and whether the decoder is refitted. This analysis adds the missing arm, a fill followed by a refit.
It also looks at the case that an average over channel sets can hide: loss of the channels over the
sensorimotor cortex.

Status: exploratory. No claim. All participants below were scored before with the same decoder.

Data, decoder, loss patterns.
- EEGMMIDB (80 test participants; 8 and 16 lost), Cho 2017 (52; 8 and 16), BCI IV 2a (9; fit on session T,
  test on session E; 3 and 6 lost). Tangent-space decoder only, settings of the whole-session analyses.
- The lost-channel sets are those of the whole-session analyses (same seeds, 10 draws, random and
  neighbouring), so drop and refit and spline with the fixed decoder must reproduce the stored results; the
  script stops if they do not (tolerance 1e-9).

Arms.
- spline+refit, cal+refit: the interpolation matrix A of the fill (spherical spline; calibration fill with ridge
  0.01) is applied to the calibration trials as well as to the test trials. The decoder is fitted on the filled
  calibration trials and applied to the filled test trials. The filled covariance has rank C minus k; the OAS
  shrinkage of the main analyses makes it invertible. No covariance correction (the correction exists to match
  a decoder fitted on real channels).
- dropfit: as in the main analyses.

Sensorimotor channels. S = {C3, C4, FC3, C5, C1, CP3, FC4, C6, C2, CP4} (C3, C4 and their four neighbours in
the 10-10 layout; all ten exist in the three montages).
- Targeted condition: exactly the ten channels of S are lost for the whole test session. Arms: spline, cal+cc
  (both with the fixed decoder), dropfit, spline+refit, cal+refit. One deterministic set.
- Stratification of the existing draws: a draw is "central" if its lost set contains C3 or C4. For each
  participant and condition, the mean loss of drop and refit against the all-channel decoder over the central
  draws and over the other draws; participants with no draw in one group are left out of that comparison.

Measure: balanced accuracy on the test trials.

Reported.
- Mean balanced accuracy of spline+refit and cal+refit beside dropfit; paired difference (fill+refit minus
  dropfit), 95% bootstrap interval (10,000 resamples of participants, seed 0), two-sided Wilcoxon test,
  Holm adjustment over the four conditions within a data set and arm.
- Targeted condition: mean balanced accuracy of the five arms and of the all-channel decoder; dropfit minus
  spline and dropfit minus all-channel with the same statistics (unadjusted, one condition per data set).
- Stratification: mean loss in the two groups and their paired difference, same statistics, unadjusted.

Reading fixed in advance.
- If fill then refit does not differ from drop and refit, the gap in the main tables comes from refitting, and
  the answer to the title question is that filling adds nothing once the decoder is refitted.
- If fill then refit is more accurate, filling has value together with refitting and the paper must say so.
- If drop and refit loses clearly more accuracy when the sensorimotor channels are lost, the stated loss of 0
  to 4 points holds for random and neighbouring sets only and the paper must say so.
Every result is reported.
