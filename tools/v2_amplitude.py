"""Descriptive check added when the paper was written (no claim): how much larger the amplitudes stored in the Cho 2017
files are than those of EEGMMIDB, from the prepared trials of both data sets (data/v2_cache, calibration and test
trials, 1-40 Hz). Per participant: standard deviation, median absolute value, and median peak-to-peak range per trial
and channel. Usage: python -P tools/v2_amplitude.py        Writes results/v2_amplitude.json"""
import os, glob, json
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); CACHE = os.path.join(ROOT, 'data', 'v2_cache')
out = {}
for name, pat in (('cho', 'cho_S*.npz'), ('eegmmidb', 'test_S*.npz')):
    r = {'sd': [], 'median_abs': [], 'peak_to_peak': []}
    for f in sorted(glob.glob(os.path.join(CACHE, pat))):
        d = np.load(f); X = np.concatenate([d['Xc'], d['Xt']]).astype(float)
        r['sd'].append(float(X.std())); r['median_abs'].append(float(np.median(np.abs(X)))); r['peak_to_peak'].append(float(np.median(X.max(-1) - X.min(-1))))
    out[name] = r; print(name, len(r['sd']), 'participants')
out['ratio_of_medians'] = {k: float(np.median(out['cho'][k]) / np.median(out['eegmmidb'][k])) for k in ('sd', 'median_abs', 'peak_to_peak')}
print(out['ratio_of_medians'])
json.dump(out, open(os.path.join(ROOT, 'results', 'v2_amplitude.json'), 'w'), indent=1)
