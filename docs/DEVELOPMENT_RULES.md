# Rules written before the development runs

Two rules were written before runs on the 24 development participants. Neither was met in full. S1 Text of the paper
(Note A) reports both outcomes.

## Calibration fill against spline (tangent-space decoder)

From a planning note of the authors dated 13 Dec 2026, which is not part of this release. The rule, quoted:

> GO if prediction change is at least 20% lower than spline (relative, median over participants) and error is lower
> for at least 18 of 24. NO-GO: the paper becomes the gap-filling comparison of PROTOCOL_v2.md

Script: `tools/v2_lostcal_dev.py` (arm `cal_lam0.01`). Result file: `results/v2_dev/lostcal.json`. Outcome as computed
by `tools/make_paper_assets.py`: error lower for 24 of 24; prediction change lower by 16.9% and 15.4% (means), 28.0%
and 5.2% (medians), 12.8% and 13.8% (median of the per-participant reductions) with 8 and 16 lost channels.

## Fill with residual against spline (EEGNet)

The rule is in the docstring of `tools/v2_deep.py`, unchanged. Result file: `results/v2_dev/deep.json`. Outcome:
relative reduction 17.4% and 12.1% where 20% was required; the second condition of the rule was met.
