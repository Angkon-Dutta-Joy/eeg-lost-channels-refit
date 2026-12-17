"""Second classical decoder: CSP + LDA (docs/SETTINGS_CSP.md, frozen before the run).
Same data, splits, whole-session loss masks, fills and correction as tools/v2_persist.py (EEGMMIDB, 80 test
participants) and tools/v2_cho.py (Cho 2017, 52 participants). Only the decoder differs:
  8-30 Hz; OAS covariance per trial; class covariance = mean over the class's calibration trials;
  CSP filters = generalised eigenvectors of (C_left, C_left + C_right), 3 from each end (6 features);
  feature = log(w' C w) with C the trial's OAS covariance; LDA with automatic shrinkage (lsqr).
The covariance correction is added to the trial covariance before the features are taken, as for the first decoder.

Usage: python -P tools/v2_csp.py eegmmidb|cho [seconds]     (resumes per participant)
       python -P tools/v2_csp.py report
Writes results/v2_csp/eegmmidb.json, cho.json."""
import os, sys, json, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_csp'); os.makedirs(OUT, exist_ok=True)
FS, KS, LAM, C, DRAWS, KINDS, NF = 128.0, (8, 16), 1e-2, 64, 10, ('random', 'cluster'), 3
SETS = {'eegmmidb': (20261216, json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['test'], 'test_S{:03d}.npz'),
        'cho': (20261217, list(range(1, 53)), 'cho_S{:02d}.npz')}
mode = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()
names = ['spline', 'cal', 'spline+cc', 'cal+cc', 'dropfit']

if mode in SETS:
    from scipy.signal import butter, sosfiltfilt
    from scipy.linalg import eigh
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import balanced_accuracy_score
    from pyriemann.estimation import Covariances
    from mne.channels.interpolation import _make_interpolation_matrix
    SEED, SUBJ, pat = SETS[mode]; SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos'); cov = Covariances(estimator='oas')

    class CSPLDA:
        def fit(self, Cc, y):
            C0, C1 = Cc[y == 0].mean(0), Cc[y == 1].mean(0); _, V = eigh(C0, C0 + C1)
            self.W = np.concatenate([V[:, :NF], V[:, -NF:]], axis=1).T
            self.lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(self.feat(Cc), y); return self

        def feat(self, Cv):
            return np.log(np.einsum('fi,nij,fj->nf', self.W, Cv, self.W))

        def predict(self, Cv):
            return self.lda.predict(self.feat(Cv))

    def lost(s, k, d, kind, pos):
        g = np.random.default_rng([SEED, s, k, d, KINDS.index(kind)])
        mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
        mi = np.sort(mi)
        return mi, np.setdiff1d(np.arange(C), mi)

    out_p = os.path.join(OUT, f'{mode}.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for s in SUBJ:
        if str(s) in res:
            continue
        if time.time() - t0 > BUDGET:
            break
        d = dict(np.load(os.path.join(CACHE, pat.format(s))))
        Xc, yc, Xt, yt, S, pos = d['Xc'].astype(np.float64), d['yc'], d['Xt'].astype(np.float64), d['yt'], d['S'], d['pos']
        Rm = S + LAM * np.trace(S) / C * np.eye(C)
        Bc, Bt = sosfiltfilt(SOS, Xc, axis=-1), sosfiltfilt(SOS, Xt, axis=-1); Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2])
        Cc = cov.transform(Bc); clf = CSPLDA().fit(Cc, yc); p_full = clf.predict(cov.transform(Bt))
        r_s = {'acc_full': float(balanced_accuracy_score(yt, p_full)), 'n_test': int(len(yt))}
        for kind in KINDS:
            r_s[kind] = {}
            for k in KS:
                acc = {n: {'chg': [], 'bacc': []} for n in names}
                for dr in range(DRAWS):
                    mi, ob = lost(s, k, dr, kind, pos); P = {}
                    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
                    for n, Am in A.items():
                        X = Xt.copy(); X[:, mi] = np.einsum('mo,not->nmt', Am, Xt[:, ob])
                        Cv = cov.transform(sosfiltfilt(SOS, X, axis=-1)); P[n] = clf.predict(Cv)
                        E = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi])
                        Cv[:, mi[:, None], mi[None, :]] += E @ Sb[np.ix_(idx, idx)] @ E.T; P[n + '+cc'] = clf.predict(Cv)
                    P['dropfit'] = CSPLDA().fit(cov.transform(Bc[:, ob]), yc).predict(cov.transform(Bt[:, ob]))
                    for n in names:
                        acc[n]['chg'].append(float((P[n] != p_full).mean())); acc[n]['bacc'].append(float(balanced_accuracy_score(yt, P[n])))
                r_s[kind][f'k{k}'] = {n: {q: float(np.mean(v)) for q, v in a.items()} for n, a in acc.items()}
        res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
        print(f'S{s:03d} done ({time.time()-t0:.0f}s)', flush=True)
    print(f'{len(res)} of {len(SUBJ)} participants saved'); sys.exit()

if mode == 'report':
    from scipy.stats import wilcoxon

    def cmp(a, b):
        a, b = np.array(a), np.array(b)
        p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
        return f'{100*a.mean():5.1f} vs {100*b.mean():5.1f}  ({100*(1-a.mean()/b.mean()):+.0f}% rel.; lower for {int((a<b).sum())}, higher for {int((a>b).sum())} of {len(a)}; p {p:.2g})'

    for ds in SETS:
        p = os.path.join(OUT, f'{ds}.json')
        if not os.path.exists(p):
            continue
        r = json.load(open(p)); S_ = list(r); af = np.array([r[s]['acc_full'] for s in S_])
        print(f'CSP + LDA, {ds}, {len(S_)} participants; clean bal.acc {100*af.mean():.1f} ({int((af <= 0.55).sum())} at or below 55%)')
        for kind in KINDS:
            for k in ('k8', 'k16'):
                g = lambda n, q='chg': [r[s][kind][k][n][q] for s in S_]
                print(f' {kind} {k}: prediction change mean % (bal.acc %): ' + '  '.join(f'{n} {100*np.mean(g(n)):.1f} ({100*np.mean(g(n, "bacc")):.1f})' for n in names))
                print('   cal+cc vs spline         ', cmp(g('cal+cc'), g('spline')))
                print('   cal+cc vs spline+cc      ', cmp(g('cal+cc'), g('spline+cc')))
                print('   dropfit vs cal+cc        ', cmp(g('dropfit'), g('cal+cc')))
                print('   dropfit vs spline        ', cmp(g('dropfit'), g('spline')))
                d = 100 * (np.array(g('dropfit', 'bacc')) - af); print(f'   dropfit accuracy minus all-channel accuracy: {d.mean():+.1f} points')
        print()
