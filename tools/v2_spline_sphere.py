"""Spherical spline with the standard sphere fit of MNE-Python (docs/SETTINGS_SPLINE_SPHERE.md, written before this run).
Tangent-space decoder fitted on all channels (fixed), whole-session loss, the lost-channel sets of tools/v2_persist.py,
v2_cho.py and v2_bci2a.py, and the ten sensorimotor channels of tools/v2_fillfit.py.
  spline        : benchmark spline (_make_interpolation_matrix on the montage positions); must reproduce the stored results
  spline_std    : interpolation matrix of the public Raw.interpolate_bads() (sphere fitted to the electrode positions)
  spline_std+cc : spline_std with the covariance correction

Usage: python -P tools/v2_spline_sphere.py eegmmidb | cho | bci2a [seconds]     (resumes per participant)
Writes results/v2_spline_sphere/<data set>.json."""
import os, sys, json, time
import numpy as np
import mne
from scipy.signal import butter, sosfiltfilt
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from mne.channels.interpolation import _make_interpolation_matrix

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_spline_sphere'); os.makedirs(OUT, exist_ok=True)
name = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()
DRAWS, KINDS = 10, ('random', 'cluster')
SM = ['C3', 'C4', 'FC3', 'C5', 'C1', 'CP3', 'FC4', 'C6', 'C2', 'CP4']
CFG = {'eegmmidb': (128.0, 64, (8, 16), 20261216, 'standard_1005', ('v2_test', 'persist_riem.json')),
       'cho': (128.0, 64, (8, 16), 20261217, 'biosemi64', ('v2_cho', 'riem.json')),
       'bci2a': (250.0, 22, (3, 6), 20261221, 'standard_1005', ('v2_bci2a', 'persist.json'))}
FS, C, KS, SEED, MONT, OLD = CFG[name]
old = json.load(open(os.path.join(ROOT, 'results', *OLD)))
SUBJ = json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['test'] if name == 'eegmmidb' else list(range(1, 53)) if name == 'cho' else list(range(1, 10))
SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos')
cov = Covariances(estimator='oas')
mk = lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
bp = lambda X: sosfiltfilt(SOS, X, axis=-1)
F32 = (lambda a: a.astype(np.float32)) if name == 'bci2a' else (lambda a: a)      # tools/v2_bci2a.py stores the fill in single precision
montage = mne.channels.make_standard_montage(MONT); cp = montage.get_positions()['ch_pos']
CH = list(cp); CPOS = np.array([cp[c] for c in CH])


def load(s):
    if name == 'bci2a':
        d = np.load(os.path.join(CACHE, f'bci2a_S{s}.npz'))
        return d['XT'].astype(np.float64), d['yT'], d['XE'].astype(np.float64), d['yE'], d['pos']
    d = np.load(os.path.join(CACHE, f'test_S{s:03d}.npz' if name == 'eegmmidb' else f'cho_S{s:02d}.npz'))
    return d['Xc'].astype(np.float64), d['yc'], d['Xt'].astype(np.float64), d['yt'], d['pos']


def lost(s, k, d, kind, pos):                                   # identical to the whole-session scripts
    g = np.random.default_rng([SEED, s, k, d, KINDS.index(kind)])
    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
    return np.sort(mi)


def names_of(pos):                                              # montage channel name of every stored position
    out = []
    for p in pos:
        d = np.linalg.norm(CPOS - p, axis=1); i = int(d.argmin()); assert d[i] < 1e-9, d[i]
        out.append(CH[i])
    assert len(set(out)) == len(out)
    return out


def std_matrix(names, mi, ob):                                  # the linear map of the public interpolate_bads(), read off an identity matrix
    raw = mne.io.RawArray(np.eye(C), mne.create_info(names, FS, 'eeg'), verbose=False); raw.set_montage(montage, verbose=False)
    raw.info['bads'] = [names[i] for i in mi]; raw.interpolate_bads(reset_bads=True, verbose=False)
    M = raw.get_data(); assert np.allclose(M[ob], np.eye(C)[ob]) and np.abs(M[np.ix_(mi, mi)]).max() == 0.0
    return M[np.ix_(mi, ob)]


def arms(Xt, yt, pos, names, Sb, clf, mi):
    ob = np.setdiff1d(np.arange(C), mi); k = len(mi); r = {}
    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'spline_std': std_matrix(names, mi, ob)}
    for n, Am in A.items():
        Ft = Xt.copy(); Ft[:, mi] = F32(np.einsum('mo,not->nmt', Am, Xt[:, ob])); Cv = cov.transform(bp(Ft))
        r[n] = float(balanced_accuracy_score(yt, clf.predict(Cv)))
        if n == 'spline_std':
            E = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi])
            Cv[:, mi[:, None], mi[None, :]] += E @ Sb[np.ix_(idx, idx)] @ E.T; r[n + '+cc'] = float(balanced_accuracy_score(yt, clf.predict(Cv)))
    r['wdiff'] = float(np.abs(A['spline'] - A['spline_std']).max())
    return r


out_p = os.path.join(OUT, name + '.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for s in SUBJ:
    if str(s) in res:
        continue
    if time.time() - t0 > BUDGET:
        break
    Xc, yc, Xt, yt, pos = load(s); names = names_of(pos); Bc, Bt = bp(Xc), bp(Xt)
    Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2]); clf = mk().fit(cov.transform(Bc), yc)
    full = float(balanced_accuracy_score(yt, clf.predict(cov.transform(Bt)))); assert abs(full - old[str(s)]['acc_full']) < 1e-9, (s, full)
    sm = np.sort([names.index(ch) for ch in SM])
    r_s = {'acc_full': full, 'targeted': arms(Xt, yt, pos, names, Sb, clf, sm)}
    for kind in KINDS:
        r_s[kind] = {}
        for k in KS:
            D = [arms(Xt, yt, pos, names, Sb, clf, lost(s, k, dr, kind, pos)) for dr in range(DRAWS)]
            o = old[str(s)][kind][f'k{k}']                          # the benchmark spline must reproduce the stored whole-session result
            assert abs(np.mean([a['spline'] for a in D]) - o['spline']['bacc']) < 1e-9, (s, kind, k, np.mean([a['spline'] for a in D]), o['spline']['bacc'])
            r_s[kind][f'k{k}'] = D
    res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
    print(f'S{s} done ({time.time()-t0:.0f}s)', flush=True)
print(f'{len(res)} of {len(SUBJ)} participants saved')
