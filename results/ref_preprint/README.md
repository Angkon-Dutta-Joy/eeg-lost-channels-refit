# Third-party files

The CSV files in this folder are per-participant results and the score manifest of the benchmark of Lee et al.
(arXiv 2612.12584). They come from the folder `data/source_data/` of its public code repository,
https://github.com/jiwoonl/eeg-reconstruction-benchmark, at commit c0efa23. Three files were renamed here with the
prefix `bci_` (upstream names: `downstream_clean_participant_performance.csv`,
`downstream_restored_participant_seed_metrics.csv`, `figure2bc_absolute_participant_units.csv`); the contents are
unchanged.

They are not the work of the authors of this repository and are not covered by its licences. `LICENSE` and
`NOTICE.md` in this folder are copies of the benchmark repository's files. Its notice says that its MIT licence covers
its software and that the source tables "are provided for review and reproduction of the reported analyses". They are
included here for that purpose only: the scripts of this repository read them to set its results beside the
benchmark's published ones. For any other use, refer to the benchmark repository.
