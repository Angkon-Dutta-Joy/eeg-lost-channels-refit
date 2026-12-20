# Benchmark tables (not included)

The scripts of this repository read six CSV files of the benchmark of Lee et al. (arXiv 2612.12584): per-participant
results and the score manifest, from the folder `data/source_data/` of its public code repository,
https://github.com/jiwoonl/eeg-reconstruction-benchmark, at commit c0efa23. They are the work of the benchmark's
authors and are not redistributed here. To get them, run from the repository root:

    python -P tools/fetch_benchmark_tables.py

The script writes them to this folder and checks each against the SHA-256 value of the copy used for the paper. Three
files get the prefix `bci_` here (names in the benchmark repository: `downstream_clean_participant_performance.csv`,
`downstream_restored_participant_seed_metrics.csv`, `figure2bc_absolute_participant_units.csv`); the contents are
unchanged. For the terms of these files, see the benchmark repository.
