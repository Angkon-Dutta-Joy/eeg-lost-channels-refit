# Do lost EEG channels need to be reconstructed?

Code, settings files and result files for the study "Do lost EEG channels need to be reconstructed? Dropping and
refitting as a baseline for per-participant motor imagery decoders".

The study compares three ways of handling EEG channels that are lost after a decoder was calibrated: filling them in
(spherical spline, or a fill from the participant's calibration covariance), filling with a covariance correction, and
dropping the channels and refitting the decoder on the calibration trials.

## Contents

| Folder | What it holds |
|---|---|
| `tools/` | One script per analysis (`v2_*.py`), data preparation, and `make_paper_assets.py`, which builds every table, figure and quoted number from the result files |
| `docs/` | The settings files (`SETTINGS_*.md`), each written and committed before the run it describes, and `PROTOCOL_v2.md` (see the note at its top) |
| `results/` | Per-participant result files (JSON) of every analysis |
| `results/ref_preprint/` | Third-party files of the benchmark of Lee et al., with their own licence and a note on their source |

The settings files were committed in the authors' working repository, which was not registered with a third party, so
the order of settings and runs cannot be verified independently. For this release, notes on the authors' working
process were removed from comments and from the opening lines of the settings files. The settings, claims and code
are unchanged.

`docs/PROTOCOL_v2.md` was written for an earlier question, the filling of short gaps in time, which was stopped at the
development stage. The study keeps its exclusion rule and its split into development and test participants. The
scripts of that earlier work are not part of this release.

## Software

Python 3.13. The package versions used are pinned in `requirements.txt`:

    pip install -r requirements.txt

The figures use the Arial font. Some scripts call a private function of MNE-Python
(`mne.channels.interpolation._make_interpolation_matrix`), so the pinned MNE version matters.

## Rebuilding the tables, figures and numbers

This needs no data and reruns no analysis:

    python -P tools/make_paper_assets.py

It reads `results/` and writes the tables to `paper/tables/`, the figures to `paper/figures/` and every quoted number
to `paper/facts.txt`.

## Data

The data are public and are not included here.

| Data set | Source | Place the files in |
|---|---|---|
| EEG Motor Movement/Imagery Dataset 1.0.0 | PhysioNet, https://physionet.org/content/eegmmidb/1.0.0/ | any folder; scripts take it as `<EEGMMIDB extracted root>` |
| Cho et al. 2017 | GigaDB, data set 100295 (described in doi:10.1093/gigascience/gix034) | `data/cho2017/raw/s01.mat` to `s52.mat` |
| BCI Competition IV 2a | BNCI Horizon 2020, data set 001-2014, https://bnci-horizon-2020.eu/database/data-sets | `data/bci2a/raw/A01T.mat`, `A01E.mat`, and so on |

The split of participants and the lost-channel sets of the benchmark participants follow the benchmark of Lee et al.
(arXiv 2612.12584), code at https://github.com/jiwoonl/eeg-reconstruction-benchmark, commit c0efa23.

## Rerunning the analyses

All scripts are run from the repository root as `python -P tools/<script>.py`. The first lines of each script give
its arguments, its settings file and the file it writes. Long runs take an optional time budget in seconds and resume
where they stopped.

Step 1, prepared data (written to `data/v2_cache/`):

    python -P tools/v2_deep.py cache <EEGMMIDB extracted root>      # 24 development participants
    python -P tools/v2_confirm.py cache <EEGMMIDB extracted root>   # 80 test participants
    python -P tools/v2_cho.py cache
    python -P tools/v2_bci2a.py cache

The participant groups are fixed in `results/protocol_v2_groups.json`. `tools/prep_eegmmidb_raw.py` and
`tools/make_groups_v2.py` are the scripts that produced it; `make_groups_v2.py` refuses to overwrite the file.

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
| Good performers selected on calibration data | `v2_calsel.py eegmmidb`, `v2_calsel.py cho` | `results/v2_calsel/` |
| Corrupted channels and detection | `v2_corrupt.py eegmmidb`, `v2_corrupt.py cho` | `results/v2_corrupt/` |
| Variance of filled channels | `v2_variance.py` | `results/v2_variance.json` |
| Refit timing | `v2_timing.py` | `results/v2_timing.txt` (depends on the machine) |

The trained EEGNet weights are not included. The `deep` steps need the `train` step of the same script first, and
retrained networks may not reproduce the EEGNet numbers exactly.

## Names used in the code and result files

| Name | Meaning in the paper |
|---|---|
| `spline` | spherical spline |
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

Some result files hold method arms that the paper does not report (for example `zero` and `prev_lam*` in
`results/v2_dev/lostcal.json`); they were run on development participants only.

## Licence

The code is released under the MIT licence (`LICENSE`). The files in `results/ref_preprint/` are third-party and keep
the licence in that folder. The data sets keep the licences of their sources.
