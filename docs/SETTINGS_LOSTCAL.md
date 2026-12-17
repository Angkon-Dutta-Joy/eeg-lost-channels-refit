# Frozen settings: channels lost after calibration (committed 13 Dec 2026, before any run on non-development participants)

Chosen on the 24 development participants only (results/v2_dev/lostcal.json, lostcal_cc.json). No change after this commit.

- Setting: arXiv 2612.12584, PhysioNet part, as in tools/v2_lostcal_dev.py. Masks: the preprint's own
  (SeedSequence([20260719, trial_index, k]), trial_index from its physionet_score_manifest.csv), k = 8 and 16, run 12.
- Fill ("cal"): x_m = A x_o, A from the covariance of the person's calibration runs 4 and 8 (continuous, 1-40 Hz),
  ridge 0.01 x trace / 64.
- Correction ("+cc"): D = [-A, I] S_b [-A, I]', S_b = covariance of the 8-30 Hz calibration epochs; D is added to the
  lost-channel block of the trial's OAS covariance before the tangent-space step. Classifier weights unchanged.
  This changes the decoder's covariance step, not the signal; it is reported as such.
- Compared: spherical spline (alpha 1e-5), spline+cc, cal, cal+cc; published per-participant figures of SAITS,
  DDPM-HDC, MCFM-HDC and ZUNA 1.1 from the preprint's released tables (same participants, trials and masks).
- Primary endpoint: prediction-change rate per participant, cal+cc against spline, at k = 8 and k = 16
  (paired Wilcoxon over participants). Secondary: balanced accuracy, error (MAE on lost samples; cal against spline).
- Check before reading any new number: our spline must reproduce the preprint's published spline figures.
- Participants: the preprint's 30 held-out participants. 24 of them are in our test group, 5 in development
  (32, 44, 75, 85, 105), S100 is outside our 104 (kept here to match the preprint). This run is therefore the
  one confirmatory run of this analysis for these participants.
