"""Download the six result tables of the benchmark of Lee et al. (arXiv 2612.12584) that the scripts here read.

  python -P tools/fetch_benchmark_tables.py

The tables are third-party files and are not redistributed in this repository. They are taken from the folder
data/source_data/ of https://github.com/jiwoonl/eeg-reconstruction-benchmark at the commit named below and written to
results/ref_preprint/. Three of them get the prefix bci_ here, because the benchmark uses the same file names for both
of its data sets in different contexts. Each file is checked against the SHA-256 value of the copy that was used for
the paper (computed with Unix line endings); a file that differs is not written. Files already in place and matching
are left alone.
"""
import hashlib
import os
import sys
import urllib.request

COMMIT = 'c0efa230e979f45787896f98f97b9ae85f183643'
BASE = f'https://raw.githubusercontent.com/jiwoonl/eeg-reconstruction-benchmark/{COMMIT}/data/source_data/'
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'ref_preprint')

# local name: (name in the benchmark repository, SHA-256 of the file used for the paper, with Unix line endings)
FILES = {
    'physionet_downstream_participant_units.csv':
        ('physionet_downstream_participant_units.csv', '16e850dd6e87d773d751e02541ee029b362949e83ff7d7cc930562ce32dda68c'),
    'physionet_downstream_clean_participant_performance.csv':
        ('physionet_downstream_clean_participant_performance.csv', '1b854db4090e3a56db961926cb2f3e97a35b8a6e1d63901ed6d13074a7b05fcb'),
    'physionet_score_manifest.csv':
        ('physionet_score_manifest.csv', 'fc8fd0af25755aa1a098d2c24f75e7af7f9d601ef698d1901dc4b3657a1a7713'),
    'bci_downstream_clean_participant_performance.csv':
        ('downstream_clean_participant_performance.csv', '6c08d01ebbc4e5b194681ec3bef5c8a711dafca1c7c6eae0041479dcd2488206'),
    'bci_downstream_restored_participant_seed_metrics.csv':
        ('downstream_restored_participant_seed_metrics.csv', 'd136facb882b9830d3c53904492e17d55fb5c7824928a32877ca2c7828dcc1e4'),
    'bci_figure2bc_absolute_participant_units.csv':
        ('figure2bc_absolute_participant_units.csv', '86d58a3b9189b3f116af22710021deb1e5060ee8f1e472f46c7c2ac4f2a287bd'),
}


def sha(b):
    return hashlib.sha256(b.replace(b'\r\n', b'\n')).hexdigest()


os.makedirs(OUT, exist_ok=True)
bad = 0
for local, (remote, want) in FILES.items():
    path = os.path.join(OUT, local)
    if os.path.exists(path) and sha(open(path, 'rb').read()) == want:
        print('in place  ', local)
        continue
    data = urllib.request.urlopen(BASE + remote, timeout=60).read()
    if sha(data) != want:
        print('DIFFERS   ', local, '(not written; the file at the source is not the one used for the paper)')
        bad += 1
        continue
    open(path, 'wb').write(data)
    print('downloaded', local)
sys.exit(1 if bad else 0)
