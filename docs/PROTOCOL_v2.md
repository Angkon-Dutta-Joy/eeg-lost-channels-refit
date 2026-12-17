# Test protocol v2 (13 Dec 2026), written before any v2 number exists

> Note added for the public release. This protocol concerned missing entries in general: short gaps in time, channels
> never recorded and channels lost after calibration (section 4), scored by reconstruction error, with an estimator of
> the authors (section 5) and a criterion for calling it ahead (section 6). Under it, reference methods were run on
> four development participants (`tools/v2_dev_baselines.py 4`, `tools/v2_lib.py`,
> `results/v2_dev/baselines.json`). `tools/v2_st.py` is a development version of the authors' own estimator; no
> result of it is reported or stored. It was then set aside for the question of the paper. Its criterion, which refers
> to test participants, was never evaluated, and no test participant was scored under it. The study keeps two things
> from it: the exclusion rule of section 1 and the split into development and test participants of section 3. The
> rule of section 3 that the test group is run once was not kept; S1 Text of the paper lists which analyses reused
> test participants. "The first paper" and "the pilot" in this file refer to earlier unpublished work of the authors
> on filling gaps, whose scripts (`tools/headroom_*.py`) are not part of this release.

Replaces the pilot protocol of `tools/headroom_*.py`. Reason: the
pilot numbers are biased (average reference over all channels, filtering before gaps, clipping, settings picked on
scored windows, a time model that does not match the channels available inside the gap). No pilot number goes into
the paper.

## 1. Data
- EEGMMIDB as recorded: 64 channels, 160 Hz, native reference, microvolts, no filter, no resampling, no
  re-referencing, no mean removal, no clipping (`tools/prep_eegmmidb_raw.py` -> `data/eegmmidb_raw/`).
- Same exclusion rule as before (data properties only).
- Methods receive the raw run with the missing entries removed. They never see a filtered version of the truth.

## 2. Scoring
- The filled run and the true run are band-pass filtered in the same way (zero-phase Butterworth, order 4, 1-45 Hz;
  4-45 Hz reported as a second column because the first paper used it). Error is counted on the missing entries only.
- Error per participant = sum of squared error / sum of squared truth on the missing entries (normalised error).
  Reported: median over participants, and the per-participant ratio between two methods with an exact Wilcoxon
  signed-rank test, Holm-corrected over the cases.
- Band-power error (theta, alpha, beta) on the same entries as a second measure.

## 3. Participants
- Development group: the 11 participants already used in the pilot (23, 29, 31, 32, 35, 43, 44, 60, 73, 89, 96) plus
  13 more drawn once with numpy default_rng(2026) from the remaining included participants. Every setting is chosen
  here.
- Test group: all other included participants. Run once, after the settings file is committed.
- Statistics of other people (population covariance) for a participant always exclude that participant.

## 4. Cases (simulated; masks from fixed seeds, one event per 5-second block of every run)
- Gaps: length 0.1, 0.2, 0.6 or 2 s, hitting 1, 4, 16 or all 64 channels at the same time (16 cases).
- Legacy case of the first paper: 0.6-s gaps, each channel hit independently with probability 0.7.
- Channel never recorded: 1, 4 or 16 channels absent in the whole recording.
- Channel lost after calibration: 1, 4 or 16 channels absent in runs R03-R14, present in R01-R02.

## 5. Methods compared
- Mean; per-channel time interpolation (linear, autoregressive); spherical spline; low-rank completion.
- Covariance of the person's recording, channel on channels (the published STAR idea; our earlier "kriging").
- Multichannel autoregressive fill (Kanemura et al. 2018), if it can be run on 64 channels on the laptop; otherwise
  stated as not run.
- Ours: one estimator that uses the person's covariance across channels and across time lags, fitted for the set of
  channels actually available inside the gap; population covariance where the person has no data for a channel;
  intervals with guaranteed coverage (split conformal, calibrated on development participants).
- ZUNA 1.1 as released, on a subset of test participants fixed in advance.

## 6. What counts as "ahead" (fixed now)
In a case, our method is ahead of the best other method if the median normalised error is at least 10% lower and it
is lower for at least three quarters of the test participants. Otherwise the case is reported as level or behind.

## 7. Limits to be written in the paper
Simulated gaps; one dataset unless Cho 2017 is finished; ZUNA on a subset; no real-artifact data.
