"""CSP + LDA on BCI Competition IV 2a, whole-session loss (docs/SETTINGS_BCI2A_CSP.md, written before this run).
Data, lost-channel sets, fills and correction as in tools/v2_bci2a.py persist; only the decoder differs:
one-against-rest CSP (2 filters per class, 8 features, log variance from the trial's OAS covariance) and LDA with shrinkage.

Usage: python -P tools/v2_bci2a_csp.py [seconds]     (resumes per participant)
Writes results/v2_bci2a/csp.json."""
import os, sys, json, time
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from pyriemann.estimation import Covariances
from mne.channels.interpolation import _make_interpolation_matrix

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_bci2a')
FS, C, KS, LAM, SEED, DRAWS, KINDS, NF = 250.0, 22, (3, 6), 1e-2, 20261221, 10, ('random', 'cluster'), 2
METH = ['spline', 'cal', 'spline+cc', 'cal+cc', 'dropfit']
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9; t0 = time.time()
SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos'); cov = Covariances(estimator='oas'); bp = lambda X: sosfiltfilt(SOS, X, axis=-1)


class CSPLDA:
    def fit(self, Cc, y):
        cls = np.unique(y); M = [Cc[y == c].mean(0) for c in cls]; tot = sum(M)
        self.W = np.concatenate([eigh(m, tot)[1][:, -NF:] for m in M], axis=1).T
        self.lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(self.feat(Cc), y); return self

    def feat(self, Cv):
        return np.log(np.einsum('fi,nij,fj->nf', self.W, Cv, self.W))

    def predict(self, Cv):
        return self.lda.predict(self.feat(Cv))


def session_mask(s, k, d, kind, pos):                           # identical to tools/v2_bci2a.py
    g = np.random.default_rng([SEED, s, k, d, KINDS.index(kind)])
    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
    return np.sort(mi)


out_p = os.path.join(OUT, 'csp.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for s in range(1, 10):
    if str(s) in res:
        continue
    if time.time() - t0 > BUDGET:
        break
    d = np.load(os.path.join(CACHE, f'bci2a_S{s}.npz'))
    Xc, yc, Xe, ye, S, pos = d['XT'].astype(np.float64), d['yT'], d['XE'].astype(np.float64), d['yE'], d['S'], d['pos']
    Rm = S + LAM * np.trace(S) / C * np.eye(C); Bc = bp(Xc); Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2])
    clf = CSPLDA().fit(cov.transform(Bc), yc); p_full = clf.predict(cov.transform(bp(Xe)))
    r_s = {'acc_full': float(balanced_accuracy_score(ye, p_full))}
    for kind in KINDS:
        r_s[kind] = {}
        for k in KS:
            acc = {n: {'chg': [], 'bacc': []} for n in METH}
            for dr in range(DRAWS):
                mi = session_mask(s, k, dr, kind, pos); ob = np.setdiff1d(np.arange(C), mi); P = {}
                A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
                for n, Am in A.items():
                    X = Xe.copy(); X[:, mi] = np.einsum('mo,not->nmt', Am, Xe[:, ob]).astype(np.float32)
                    Cv = cov.transform(bp(X)); P[n] = clf.predict(Cv)
                    Em = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi]); Cv[:, mi[:, None], mi[None, :]] += Em @ Sb[np.ix_(idx, idx)] @ Em.T; P[n + '+cc'] = clf.predict(Cv)
                P['dropfit'] = CSPLDA().fit(cov.transform(Bc[:, ob]), yc).predict(cov.transform(bp(Xe[:, ob])))
                for n in METH:
                    acc[n]['chg'].append(float((P[n] != p_full).mean())); acc[n]['bacc'].append(float(balanced_accuracy_score(ye, P[n])))
            r_s[kind][f'k{k}'] = {n: {q: float(np.mean(v)) for q, v in a.items()} for n, a in acc.items()}
    res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
    print(f'S{s} done ({time.time()-t0:.0f}s)', flush=True)
print(f'{len(res)} of 9 participants saved')
