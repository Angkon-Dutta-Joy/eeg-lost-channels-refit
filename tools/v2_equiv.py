"""Accuracy after channel loss against accuracy with all channels: mean difference over participants with a 95%
bootstrap interval (10,000 resamples of participants, seed 0). Reads existing result files only; nothing is re-run.
Usage: python -P tools/v2_equiv.py     Writes results/v2_equiv.txt"""
import os, json
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); g = np.random.default_rng(0); out = []
for name, path in (('EEGMMIDB, 80 test participants, whole-session loss', 'results/v2_test/persist_riem.json'),
                   ('Cho 2017, 52 participants', 'results/v2_cho/riem.json'),
                   ('Cho 2017 sensitivity, 49 participants', 'results/v2_cho/sens_riem.json')):
    r = json.load(open(os.path.join(ROOT, path))); S = [s for s in r if not r[s].get('excluded')]; out.append(name)
    for kind in ('random', 'cluster'):
        for k in ('k8', 'k16'):
            line = f'  {kind} {k}: balanced accuracy minus all-channel accuracy, percentage points [95% interval]:'
            for m in ('spline', 'cal+cc', 'dropfit'):
                d = 100 * np.array([r[s][kind][k][m]['bacc'] - r[s]['acc_full'] for s in S])
                g = np.random.default_rng(0); b = d[g.integers(len(d), size=(10000, len(d)))].mean(1)  # one seed per cell, as in make_paper_assets.py
                line += f'  {m} {d.mean():+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]'
            out.append(line)
open(os.path.join(ROOT, 'results', 'v2_equiv.txt'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
