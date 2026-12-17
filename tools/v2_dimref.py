"""Dimension-matched all-channel reference (docs/SETTINGS_DIMREF.md, frozen before the run).
Usage: python -P tools/v2_dimref.py   -> results/v2_dimref/{eegmmidb,cho,bci2a}.json : r[s] = {'acc_full', 'd56': acc, ...}"""
import os, json, warnings
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
warnings.filterwarnings('ignore')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_dimref'); os.makedirs(OUT, exist_ok=True)
cov = Covariances(estimator='oas')
mk = lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
SETS = {'eegmmidb': (json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['test'], 'test_S{:03d}.npz', 128.0, ('Xc', 'yc', 'Xt', 'yt'), (56, 48, 32, 16)),
        'cho': (list(range(1, 53)), 'cho_S{:02d}.npz', 128.0, ('Xc', 'yc', 'Xt', 'yt'), (56, 48, 32, 16)),
        'bci2a': (list(range(1, 10)), 'bci2a_S{}.npz', 250.0, ('XT', 'yT', 'XE', 'yE'), (19, 16, 11))}
for name, (subj, pat, fs, (kx, ky, kxt, kyt), dims) in SETS.items():
    sos = butter(4, [8.0, 30.0], btype='bandpass', fs=fs, output='sos'); res = {}
    for s in subj:
        d = np.load(os.path.join(CACHE, pat.format(s))); yc, yt = d[ky], d[kyt]
        Cc = cov.transform(sosfiltfilt(sos, d[kx].astype(np.float64), axis=-1)); Ct = cov.transform(sosfiltfilt(sos, d[kxt].astype(np.float64), axis=-1))
        r = {'acc_full': float(balanced_accuracy_score(yt, mk().fit(Cc, yc).predict(Ct)))}
        w, V = np.linalg.eigh(Cc.mean(0)); V = V[:, ::-1]
        for k in dims:
            W = V[:, :k]; P = lambda C: np.einsum('ia,nij,jb->nab', W, C, W)
            r[f'd{k}'] = float(balanced_accuracy_score(yt, mk().fit(P(Cc), yc).predict(P(Ct))))
        res[str(s)] = r
    json.dump(res, open(os.path.join(OUT, name + '.json'), 'w'), indent=0)
    print(name, 'full', round(100 * np.mean([v['acc_full'] for v in res.values()]), 1), {k: round(100 * np.mean([v[f'd{k}'] for v in res.values()]), 1) for k in dims}, flush=True)
