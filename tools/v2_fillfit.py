"""Fill then refit, and loss of the sensorimotor channels (docs/SETTINGS_FILLFIT.md, written before this run).
Tangent-space decoder, whole-session loss, the lost-channel sets of tools/v2_persist.py, v2_cho.py and v2_bci2a.py.
  spline+refit, cal+refit : the fill is applied to calibration and test trials; the decoder is fitted on the filled calibration trials
  targeted                : the ten sensorimotor channels are lost (spline, cal+cc with the fixed decoder; dropfit; both fill+refit arms)
Per draw the script stores the balanced accuracy of dropfit and of both fill+refit arms and whether the lost set contains C3 or C4.
It stops if dropfit or spline (fixed decoder) differ from the stored whole-session results.

Usage: python -P tools/v2_fillfit.py eegmmidb | cho | bci2a [seconds]     (resumes per participant)
Writes results/v2_fillfit/<data set>.json."""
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
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_fillfit'); os.makedirs(OUT, exist_ok=True)
name = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()
LAM, DRAWS, KINDS = 1e-2, 10, ('random', 'cluster')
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
cp = mne.channels.make_standard_montage(MONT).get_positions()['ch_pos']


def load(s):
    if name == 'bci2a':
        d = np.load(os.path.join(CACHE, f'bci2a_S{s}.npz'))
        return d['XT'].astype(np.float64), d['yT'], d['XE'].astype(np.float64), d['yE'], d['S'], d['pos']
    d = np.load(os.path.join(CACHE, f'test_S{s:03d}.npz' if name == 'eegmmidb' else f'cho_S{s:02d}.npz'))
    return d['Xc'].astype(np.float64), d['yc'], d['Xt'].astype(np.float64), d['yt'], d['S'], d['pos']


def lost(s, k, d, kind, pos):                                   # identical to the whole-session scripts
    g = np.random.default_rng([SEED, s, k, d, KINDS.index(kind)])
    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
    return np.sort(mi)


def index_of(pos, ch):                                          # channel index from its montage position
    d = np.linalg.norm(pos - cp[ch], axis=1); i = int(d.argmin()); assert d[i] < 1e-9, (ch, d[i])
    return i


def arms(Xc, Bc, yc, Xt, Bt, yt, pos, Rm, Sb, clf, mi, fixed):
    ob = np.setdiff1d(np.arange(C), mi); k = len(mi); P = {}
    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
    for n, Am in A.items():
        Ft = Xt.copy(); Ft[:, mi] = F32(np.einsum('mo,not->nmt', Am, Xt[:, ob])); Fc = Xc.copy(); Fc[:, mi] = F32(np.einsum('mo,not->nmt', Am, Xc[:, ob]))
        Cv = cov.transform(bp(Ft)); P[n + '+refit'] = mk().fit(cov.transform(bp(Fc)), yc).predict(Cv)      # fill, then band-pass, as in the whole-session scripts
        if fixed:
            P[n] = clf.predict(Cv)
            E = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi]); Cc = Cv.copy()
            Cc[:, mi[:, None], mi[None, :]] += E @ Sb[np.ix_(idx, idx)] @ E.T; P[n + '+cc'] = clf.predict(Cc)
    P['dropfit'] = mk().fit(cov.transform(Bc[:, ob]), yc).predict(cov.transform(Bt[:, ob]))
    return {n: float(balanced_accuracy_score(yt, p)) for n, p in P.items()}


out_p = os.path.join(OUT, name + '.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for s in SUBJ:
    if str(s) in res:
        continue
    if time.time() - t0 > BUDGET:
        break
    Xc, yc, Xt, yt, S, pos = load(s); Rm = S + LAM * np.trace(S) / C * np.eye(C); Bc, Bt = bp(Xc), bp(Xt)
    Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2]); clf = mk().fit(cov.transform(Bc), yc)
    full = float(balanced_accuracy_score(yt, clf.predict(cov.transform(Bt)))); assert abs(full - old[str(s)]['acc_full']) < 1e-9, (s, full)
    sm = np.sort([index_of(pos, ch) for ch in SM]); c34 = {index_of(pos, 'C3'), index_of(pos, 'C4')}
    r_s = {'acc_full': full, 'targeted': arms(Xc, Bc, yc, Xt, Bt, yt, pos, Rm, Sb, clf, sm, True)}
    for kind in KINDS:
        r_s[kind] = {}
        for k in KS:
            D = []
            for dr in range(DRAWS):
                mi = lost(s, k, dr, kind, pos); a = arms(Xc, Bc, yc, Xt, Bt, yt, pos, Rm, Sb, clf, mi, True)
                a['central'] = bool(c34 & set(mi.tolist())); a['n_sm'] = int(np.isin(mi, sm).sum()); D.append(a)
            o = old[str(s)][kind][f'k{k}']
            for n in ('dropfit', 'spline', 'cal+cc'):               # must reproduce the stored whole-session results
                assert abs(np.mean([a[n] for a in D]) - o[n]['bacc']) < 1e-9, (s, kind, k, n, np.mean([a[n] for a in D]), o[n]['bacc'])
            r_s[kind][f'k{k}'] = D
    res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
    print(f'S{s} done ({time.time()-t0:.0f}s)', flush=True)
print(f'{len(res)} of {len(SUBJ)} participants saved')
