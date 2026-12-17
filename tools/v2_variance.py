"""Descriptive analysis added when the paper was written (no claim was frozen for it): how much 8-30 Hz variance
a filled channel has relative to the true channel. Whole-session loss, same masks as tools/v2_persist.py (EEGMMIDB,
80 test participants) and tools/v2_cho.py (Cho 2017, 52 participants). For every participant, loss kind, k and draw:
ratio = (variance of the filled lost channels over test trials and time) / (variance of the true lost channels),
per channel, then the median over lost channels; averaged over draws.
Second measure (first 3 draws): log-determinant of the trial's OAS covariance (8-30 Hz) after filling, with and
without the covariance correction, minus that of the true trial, divided by the number of lost channels; mean over
trials. A filled channel is an exact linear combination of the observed channels, so the independent part of the
lost channels is missing and the covariance is close to singular in those directions; this measure shows it.
Usage: python -P tools/v2_variance.py        Writes results/v2_variance.json"""
import os, json
import numpy as np
from scipy.signal import butter, sosfiltfilt
from mne.channels.interpolation import _make_interpolation_matrix
from pyriemann.estimation import Covariances

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); CACHE = os.path.join(ROOT, 'data', 'v2_cache')
FS, KS, LAM, C, DRAWS, KINDS = 128.0, (8, 16), 1e-2, 64, 10, ('random', 'cluster')
SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos')
SETS = {'eegmmidb': (20261216, json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['test'], 'test_S{:03d}.npz'),
        'cho': (20261217, list(range(1, 53)), 'cho_S{:02d}.npz')}
res = {}
for ds, (SEED, SUBJ, pat) in SETS.items():
    res[ds] = {}
    for s in SUBJ:
        d = dict(np.load(os.path.join(CACHE, pat.format(s)))); S, pos = d['S'], d['pos']
        Bt = sosfiltfilt(SOS, d['Xt'].astype(np.float64), axis=-1); Rm = S + LAM * np.trace(S) / C * np.eye(C); r_s = {}
        Bc = sosfiltfilt(SOS, d['Xc'].astype(np.float64), axis=-1); Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2])
        cov = Covariances(estimator='oas'); ld = lambda M: np.linalg.slogdet(M)[1]; ld_true = ld(cov.transform(Bt))
        for kind in KINDS:
            r_s[kind] = {}
            for k in KS:
                acc = {'spline': [], 'cal': []}; lg = {n: [] for n in ('spline', 'cal', 'spline+cc', 'cal+cc')}
                for dr in range(DRAWS):
                    g = np.random.default_rng([SEED, s, k, dr, KINDS.index(kind)])
                    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
                    mi = np.sort(mi); ob = np.setdiff1d(np.arange(C), mi); vt = Bt[:, mi].var(axis=(0, 2))
                    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
                    for n, Am in A.items():                       # filtering and filling commute (both linear)
                        F = np.einsum('mo,not->nmt', Am, Bt[:, ob]); acc[n].append(float(np.median(F.var(axis=(0, 2)) / vt)))
                        if dr < 3:
                            X = Bt.copy(); X[:, mi] = F; Cv = cov.transform(X); lg[n].append(float(np.mean(ld(Cv) - ld_true) / k))
                            E = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi])
                            Cv[:, mi[:, None], mi[None, :]] += E @ Sb[np.ix_(idx, idx)] @ E.T; lg[n + '+cc'].append(float(np.mean(ld(Cv) - ld_true) / k))
                r_s[kind][f'k{k}'] = {n: float(np.mean(v)) for n, v in acc.items()}; r_s[kind][f'k{k}']['logdet'] = {n: float(np.mean(v)) for n, v in lg.items()}
        res[ds][str(s)] = r_s
    for kind in KINDS:
        for k in ('k8', 'k16'):
            print(ds, kind, k, 'variance ratio:', ' '.join(f'{n} {np.mean([res[ds][s][kind][k][n] for s in res[ds]]):.2f}' for n in ('spline', 'cal')),
                  '| log-det difference per lost channel:', ' '.join(f'{n} {np.mean([res[ds][s][kind][k]["logdet"][n] for s in res[ds]]):+.2f}' for n in ('spline', 'cal', 'spline+cc', 'cal+cc')), flush=True)
json.dump(res, open(os.path.join(ROOT, 'results', 'v2_variance.json'), 'w'), indent=1)
