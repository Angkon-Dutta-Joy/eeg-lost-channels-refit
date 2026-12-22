# Do lost EEG channels need to be reconstructed?

Code, settings files and result files for the study "Do lost EEG channels need to be reconstructed? Dropping and
refitting as a baseline for per-participant motor imagery decoders".

The study compares three ways of handling EEG channels that are lost after a decoder was calibrated: filling them in
(spherical spline, or a fill from the participant's calibration covariance), filling with a covariance correction, and
dropping the channels and refitting the decoder on the calibration trials.

## Contents

| Folder | What it holds |
|---|---|
| `tools/` | One script per analysis (`v2_*.py`), data preparation, and `make_paper_assets.py`, which builds the tables, the figures and the quoted numbers from the result files |
| `docs/` | The settings files (`SETTINGS_*.md`), each written and committed before the run it describes (analyses without a settings file are named in Note A and Table A of S1 Text of the paper), `DEVELOPMENT_RULES.md`, and `PROTOCOL_v2.md` (see the note at its top) |
| `results/` | Per-participant result files (JSON) of every analysis |
| `results/ref_preprint/` | Place of the result tables of the benchmark of Lee et al., which are downloaded by `tools/fetch_benchmark_tables.py` and are not included |
| `models/` | Trained EEGNet weights of the runs on the EEGMMIDB test participants and on Cho 2017 |
| `src/gapfill/` | Library code used only by the scripts of the earlier protocol |

The settings files were committed in the authors' working repository, which was not registered with a third party, so
the order of settings and runs cannot be verified independently. For this release, notes on the authors' working
process were removed from comments, docstrings and the opening lines of the settings files, and the reason given at
the top of several settings files was reworded. The settings, the claims and the pre-written rules are unchanged.
The following have no settings file: the development scripts, drop and refit on the benchmark participants
(`v2_dropfit.py <root> ref`), the covariance measures (`v2_variance.py`), `v2_equiv.py`, the timing, the amplitude
check, the square-root variant of the imputation, and the paired accuracy tests (among them the Holm adjustment of the second comparison of Table 1, the
per-trial accuracy tests and the tests with the sensorimotor channels lost) and the table of good performers
selected on test accuracy that `make_paper_assets.py` computes. Table A of S1 Text marks these analyses as not frozen.
Five settings files do not name their script; the table under "Rerunning the analyses" gives the script of each
analysis.

`docs/PROTOCOL_v2.md` is an earlier protocol on missing entries in general (short gaps in time, channels never
recorded, channels lost after calibration), scored by reconstruction error. It was set aside for the question of the
paper; its criterion was never evaluated and no test participant was scored under it. The study keeps its exclusion
rule and its split into development and test participants. What was run under it (reference methods on four
development participants, `python -P tools/v2_dev_baselines.py 4`) is included: `tools/v2_dev_baselines.py`,
`tools/v2_lib.py`, `src/gapfill/` and `results/v2_dev/baselines.json`. `tools/v2_st.py` is a development version of
the authors' own estimator for that protocol; no result of it is reported or stored. S1 Text of the paper (Note A)
gives the history of the analyses, including two pre-written development rules that were not met in full; the rules
are in `docs/DEVELOPMENT_RULES.md`.

The seeds in the scripts and settings files are arbitrary integers.

## Software

Python 3.13. The package versions used are pinned in `requirements.txt`:

    pip install -r requirements.txt

The figures use the Arial font. Some scripts call a private function of MNE-Python
(`mne.channels.interpolation._make_interpolation_matrix`), so the pinned MNE version matters.

## Rebuilding the tables, figures and numbers

This needs no EEG data and reruns no analysis. The first command downloads six result tables of the benchmark of
Lee et al. from its public repository (about 0.2 MB) and checks them against the copies used for the paper:

    python -P tools/fetch_benchmark_tables.py
    python -P tools/make_paper_assets.py

It reads `results/` and writes the tables to `paper/tables/`, the figures to `paper/figures/` and the quoted numbers
to `paper/facts.txt`. The folder `paper/` is created by the script and is ignored by git.

## Data

The data are public and are not included here.

| Data set | Source | Place the files in |
|---|---|---|
| EEG Motor Movement/Imagery Dataset 1.0.0 | PhysioNet, https://doi.org/10.13026/C28G6P | any folder; scripts take it as `<EEGMMIDB extracted root>` |
| Cho et al. 2017 | GigaDB, https://doi.org/10.5524/100295 (described in doi:10.1093/gigascience/gix034) | `data/cho2017/raw/s01.mat` to `s52.mat` |
| BCI Competition IV 2a | BNCI Horizon 2020, data set 001-2014, https://bnci-horizon-2020.eu/database/data-sets | `data/bci2a/raw/A01T.mat`, `A01E.mat`, and so on |

The 30 benchmark participants and their lost-channel sets are those of the benchmark of Lee et al.
(arXiv 2612.12584), code at https://github.com/jiwoonl/eeg-reconstruction-benchmark, commit c0efa23.

`docs/SETTINGS_CHO.md` notes that participant 7 has 120 trials per class. Participants 9 and 46 do as well; the
split rule in that file (first 60% of each class for calibration) covers all three.

## Rerunning the analyses

All scripts are run from the repository root as `python -P tools/<script>.py`. The first lines of each script give
its arguments, its settings file and the file it writes. Long runs take an optional time budget in seconds and resume
where they stopped. A script skips participants that are already in its result file, and all result files are included
here, so to recompute an analysis first move or delete its result file in `results/`. `v2_fillfit.py`, `v2_rcj.py` and
`v2_spline_sphere.py` compare their output with the stored whole-session files, which must stay in place.

Step 1, prepared data (written to `data/v2_cache/`):

    python -P tools/v2_deep.py cache <EEGMMIDB extracted root>      # 24 development participants
    python -P tools/v2_confirm.py cache <EEGMMIDB extracted root>   # 80 test participants
    python -P tools/v2_cho.py cache
    python -P tools/v2_bci2a.py cache

The participant groups are fixed in `results/protocol_v2_groups.json`. `tools/prep_eegmmidb_raw.py` and
`tools/make_groups_v2.py` are the scripts that produced it (`prep_eegmmidb_raw.py <EEGMMIDB extracted root> data/eegmmidb_raw`);
`make_groups_v2.py` refuses to overwrite the file.

Step 2, the analyses:

| Analysis | Script and arguments | Result files |
|---|---|---|
| Development tests (24 participants) | `v2_lostcal_dev.py <root>`, `v2_lostcal_dev2.py <root>`, `v2_dropfit.py <root> dev`, `v2_deep.py run` | `results/v2_dev/` |
| Benchmark participants (30), its channel sets | `v2_lostcal_ref.py <root>`, `v2_dropfit.py <root> ref` | `results/v2_ref/` |
| EEGMMIDB confirmatory run (80 test participants) | `v2_confirm.py riem`, then `train`, then `deep` | `results/v2_test/riem.json`, `deep.json` |
| EEGMMIDB, channels lost for the whole session | `v2_persist.py riem`, `v2_persist.py deep` | `results/v2_test/persist_riem.json`, `persist_deep.json` |
| Cho 2017, tangent-space decoder | `v2_cho.py riem` | `results/v2_cho/riem.json` |
| Cho 2017, EEGNet | `v2_cho_deep.py train`, then `deep` | `results/v2_cho/deep.json` |
| Cho 2017, sensitivity analysis | `v2_cho_bad.py <seconds>`, then `v2_cho_sens.py riem` | `results/v2_cho/bad_trials.json`, `sens_riem.json` |
| CSP + LDA | `v2_csp.py eegmmidb`, `v2_csp.py cho` | `results/v2_csp/` |
| BCI IV 2a, two sessions | `v2_bci2a.py check`, `ref`, `persist` | `results/v2_bci2a/` |
| Riemannian imputation | `v2_rcj.py eegmmidb`, `cho`, `bci2a`; square-root variant: `v2_rcj.py <set> <seconds> sqrt` | `results/v2_rcj/` |
| All-channel reference of matched dimension | `v2_dimref.py` | `results/v2_dimref/` |
| CSP + LDA on BCI IV 2a | `v2_bci2a_csp.py` | `results/v2_bci2a/csp.json` |
| Fill then refit; loss of the sensorimotor channels | `v2_fillfit.py eegmmidb`, `cho`, `bci2a` | `results/v2_fillfit/` |
| Spline with the standard sphere fit | `v2_spline_sphere.py eegmmidb`, `cho`, `bci2a` | `results/v2_spline_sphere/` |
| Good performers selected on calibration data | `v2_calsel.py eegmmidb`, `v2_calsel.py cho` | `results/v2_calsel/` |
| Corrupted channels and detection | `v2_corrupt.py eegmmidb`, `v2_corrupt.py cho` | `results/v2_corrupt/` |
| Variance of filled channels | `v2_variance.py` | `results/v2_variance.json` |
| Refit timing | `v2_timing.py` | `results/v2_timing.txt` (depends on the machine) |
| Stored amplitudes of the two single-session data sets | `v2_amplitude.py` | `results/v2_amplitude.json` |

The trained EEGNet weights of the runs on the EEGMMIDB test participants and on Cho 2017 are in `models/`. To score
with them, copy the files to `data/v2_cache/models/` and run the `deep` step; the `train` step fits the networks
again. The networks of the development folds (`v2_deep.py run`) were not saved, so the development numbers need
retraining.

Several scripts have a `report` argument that prints a summary of their result file. `tools/v2_equiv.py` and the text
files in `results/` (`report.txt`, `persist_report.txt`, `deep_report.txt`, `sens_report.txt`, `v2_equiv.txt`,
`v2_variance.txt`, `v2_ref/lostcal_ref30_summary.txt`) are such summaries or console output (the last line of
`results/v2_cho/report.txt` is a note added by hand). The p-values and the counts of participants in these text files
were computed on unrounded differences. They differ slightly from those of the paper, which rounds the differences so
that equal accuracies count as ties (`wp` in `make_paper_assets.py`). The paper's
numbers come through `make_paper_assets.py` from the JSON files, the downloaded benchmark tables, `results/v2_timing.txt`
and the last line of `results/v2_bci2a/check.txt`. `paper/tables/tab_paired.tex` is written by the script and is
not used in the manuscript. The table numbers in the headings of `facts.txt` are internal and differ from those of
the manuscript. Scripts in the lower rows of the table above read result files of the rows above them.

## Names used in the code and result files

| Name | Meaning in the paper |
|---|---|
| `spline` | spherical spline |
| `spline_std` | spherical spline with the sphere fit of `interpolate_bads` |
| `cal` | calibration fill |
| `cal+cc`, `spline+cc` | fill with covariance correction |
| `dropfit` | drop and refit |
| `rcj` | Riemannian imputation of Rodrigues, Congedo and Jutten |
| `random`, `cluster` | random or neighbouring lost channels |
| `k8`, `k16`, `k3`, `k6` | number of lost channels |
| `chg`, `bacc` | prediction change, balanced accuracy |
| `plain`, `chdrop` | EEGNet with standard or channel-dropout training |
| `riem`, `deep` | tangent-space decoder, EEGNet |
| `preprint`, `ref` | the benchmark of Lee et al. and its 30 participants |
| `lostcal` | channels lost after calibration |
| `v2_test` | the 80 EEGMMIDB test participants |

Other keys: `zero` (zero fill), `none` (corrupted channels left in), `flat` and `noise` (kind of corruption), `+res`
(fill plus a calibration residual), `mae` (mean absolute error of the fill), `acc_full` (all-channel accuracy).

The development result files (`results/v2_dev/`) hold method arms that the paper does not report, for example `zero`
and `prev_lam*` in `lostcal.json`; they were run on development participants only.

## Licence

The code is released under the MIT licence (`LICENSE`). The result files in `results/`, the weights in `models/` and
the documents in `docs/` are released under CC BY 4.0 (`LICENSE-DATA`). The benchmark's tables that `tools/fetch_benchmark_tables.py` downloads to
`results/ref_preprint/` are third-party, are not part of this repository and are covered by neither licence. The data sets keep the licences of their
sources (EEG Motor Movement/Imagery Dataset: Open Data Commons Attribution License v1.0; BCI Competition IV 2a:
CC BY-ND 4.0; Cho et al. 2017: the terms of GigaDB). The weights in `models/` were trained on the EEG Motor
Movement/Imagery Dataset and on Cho et al. 2017; none was trained on BCI Competition IV 2a.

## Citation

If you use this material, please cite the paper: Angkon Dutta Joy, Anindita Dutta, Plabon Mondal, Humayra Anjum
Nisha, Md. Golam Rabiul Alam and Swakkhar Shatabda, "Do lost EEG channels need to be reconstructed? Dropping and
refitting as a baseline for per-participant motor imagery decoders" (Department of Computer Science and Engineering,
BRAC University, Dhaka, Bangladesh). Contact: angkon.dutta.joy@g.bracu.ac.bd

This repository is archived at Zenodo. All versions: https://doi.org/10.5281/zenodo.25454843 (version 1.0: https://doi.org/10.5281/zenodo.25454844).
