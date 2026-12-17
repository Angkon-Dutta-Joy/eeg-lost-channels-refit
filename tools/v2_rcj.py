"""Riemannian imputation of Rodrigues, Congedo, Jutten (GRETSI 2019) with the fixed tangent-space decoder
(docs/SETTINGS_RCJ.md, frozen before the run). Whole-session loss, channel sets of the existing analyses.
Usage: python -P tools/v2_rcj.py eegmmidb|cho|bci2a [seconds]   (resumes per participant)
Writes results/v2_rcj/<set>.json : r[s][kind]['k#'] = {'chg', 'bacc', 's'}"""
import os, sys, json, time, warnings
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance_riemann
from pyriemann.utils.base import sqrtm, invsqrtm, powm
warnings.filterwarnings('ignore')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_rcj'); os.makedirs(OUT, exist_ok=True)
KINDS, DRAWS = ('random', 'cluster'), 10
SETS = {'eegmmidb': (json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['test'], 'test_S{:03d}.npz', 128.0, ('Xc', 'yc', 'Xt', 'yt'), 64, (8, 16), 20261216, ('v2_test', 'persist_riem.json')),
        'cho': (list(range(1, 53)), 'cho_S{:02d}.npz', 128.0, ('Xc', 'yc', 'Xt', 'yt'), 64, (8, 16), 20261217, ('v2_cho', 'riem.json')),
        'bci2a': (list(range(1, 10)), 'bci2a_S{}.npz', 250.0, ('XT', 'yT', 'XE', 'yE'), 22, (3, 6), 20261221, ('v2_bci2a', 'persist.json'))}
mode = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()
SQRT = len(sys.argv) > 3 and sys.argv[3] == 'sqrt'        # sensitivity added after the frozen run (not pre-specified): exponent (d_X/d_Y)^(1/2)
SUBJ, pat, FS, (kx, ky, kxt, kyt), C, KS, SEED, old = SETS[mode]
OLD = json.load(open(os.path.join(ROOT, 'results', *old)))
sos = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos'); cov = Covariances(estimator='oas')
mk = lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))


def lost(s, k, d, kind, pos):                                   # as tools/v2_persist.py, v2_cho.py, v2_bci2a.py
    g = np.random.default_rng([SEED, s, k, d, KINDS.index(kind)])
    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
    mi = np.sort(mi); return mi, np.setdiff1d(np.arange(C), mi)


def disp(X, M):
    return float(sum(distance_riemann(x, M) ** 2 for x in X))


out_p = os.path.join(OUT, mode + ('_sqrt' if SQRT else '') + '.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for si, s in enumerate(SUBJ):
    if str(s) in res:
        continue
    if time.time() - t0 > BUDGET:
        break
    d = np.load(os.path.join(CACHE, pat.format(s))); yc, yt, pos = d[ky], d[kyt], d['pos']
    Bc = sosfiltfilt(sos, d[kx].astype(np.float64), axis=-1); Bt = sosfiltfilt(sos, d[kxt].astype(np.float64), axis=-1)
    Cc = cov.transform(Bc); clf = mk().fit(Cc, yc); p_full = clf.predict(cov.transform(Bt))
    MX = mean_riemann(Cc); dX = disp(Cc, MX); r_s = {'acc_full': float(balanced_accuracy_score(yt, p_full))}
    assert abs(r_s['acc_full'] - OLD[str(s)]['acc_full']) < 1e-12, (s, 'all-channel accuracy differs from the stored value')
    for kind in KINDS:
        r_s[kind] = {}
        for k in KS:
            chg, bacc, ss, dchg = [], [], [], []
            for dr in range(DRAWS):
                mi, ob = lost(s, k, dr, kind, pos); idx = np.concatenate([ob, mi]); inv = np.argsort(idx)
                CY = cov.transform(Bc[:, ob]); MY = mean_riemann(CY); sc = dX / disp(CY, MY); sc = sc ** 0.5 if SQRT else sc; W = invsqrtm(MY)
                Ystr = powm(W @ cov.transform(Bt[:, ob]) @ W, sc)
                Yexp = np.tile(np.eye(C), (len(Ystr), 1, 1)); Yexp[:, :C - k, :C - k] = Ystr
                R = sqrtm(MX[np.ix_(idx, idx)]); Yimp = (R @ Yexp @ R)[:, inv][:, :, inv]
                p = clf.predict(Yimp); chg.append(float((p != p_full).mean())); bacc.append(float(balanced_accuracy_score(yt, p))); ss.append(sc)
                if si == 0:                                     # channel-set check: drop and refit must equal the stored mean
                    dchg.append(float((mk().fit(CY, yc).predict(cov.transform(Bt[:, ob])) != p_full).mean()))
            if si == 0:
                assert abs(np.mean(dchg) - OLD[str(s)][kind][f'k{k}']['dropfit']['chg']) < 1e-12, (kind, k, np.mean(dchg), 'channel sets differ from the stored run')
            r_s[kind][f'k{k}'] = {'chg': float(np.mean(chg)), 'bacc': float(np.mean(bacc)), 's': float(np.mean(ss))}
    res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=0); print(f'S{s} done ({time.time()-t0:.0f}s)', flush=True)
print(f'{len(res)} of {len(SUBJ)} saved')
if len(res) == len(SUBJ):
    for kind in KINDS:
        for k in KS:
            print(kind, k, 'rcj change', round(100 * np.mean([res[str(s)][kind][f'k{k}']['chg'] for s in SUBJ]), 1), 'bacc', round(100 * np.mean([res[str(s)][kind][f'k{k}']['bacc'] for s in SUBJ]), 1), 's', round(np.mean([res[str(s)][kind][f'k{k}']['s'] for s in SUBJ]), 3))
