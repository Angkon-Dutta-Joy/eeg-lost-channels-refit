"""Corrupted channels with a simple detector (docs/SETTINGS_CORRUPT.md, frozen before this run).
Usage: python -P tools/v2_corrupt.py eegmmidb|cho [seconds]   (resumes per participant)
       python -P tools/v2_corrupt.py report
Writes results/v2_corrupt/eegmmidb.json, cho.json, report.txt."""
import os, sys, json, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_corrupt'); os.makedirs(OUT, exist_ok=True)
FS, KS, LAM, C, DRAWS, KINDS, TYPES = 128.0, (8, 16), 1e-2, 64, 5, ('random', 'cluster'), ('flat', 'noise')
NSEED, LO, HI, MINLEFT, NSD = 20261218, 0.25, 4.0, 16, 3.0
mode = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()
CFG = {'eegmmidb': (20261216, json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['test'], 'test_S{:03d}.npz'),
       'cho': (20261217, list(range(1, 53)), 'cho_S{:02d}.npz')}


def lost(seed, s, k, d, kind, pos):                           # identical draws to tools/v2_persist.py and tools/v2_cho.py
    g = np.random.default_rng([seed, s, k, d, KINDS.index(kind)])
    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
    return np.sort(mi)


if mode in CFG:
    from scipy.signal import butter, sosfiltfilt
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from mne.channels.interpolation import _make_interpolation_matrix
    SEED, SUBJ, PAT = CFG[mode]; SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos')
    out_p = os.path.join(OUT, mode + '.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    ARMS = ['none', 'spline', 'cal+cc', 'dropfit']
    for s in SUBJ:
        if str(s) in res:
            continue
        if time.time() - t0 > BUDGET:
            break
        d = dict(np.load(os.path.join(CACHE, PAT.format(s))))
        Xc, yc, Xt, yt, S, pos = d['Xc'].astype(np.float64), d['yc'], d['Xt'].astype(np.float64), d['yt'], d['S'], d['pos']
        Rm = S + LAM * np.trace(S) / C * np.eye(C); vc = Xc.var(axis=(0, 2)); sdc = np.sqrt(vc)
        Bc = sosfiltfilt(SOS, Xc, axis=-1); Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2])
        cov = Covariances(estimator='oas'); mk = lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
        ts_lr = mk().fit(cov.transform(Bc), yc); p_full = ts_lr.predict(cov.transform(sosfiltfilt(SOS, Xt, axis=-1)))
        flag = lambda X: np.flatnonzero((X.var(axis=(0, 2)) / vc < LO) | (X.var(axis=(0, 2)) / vc > HI))
        r_s = {'acc_full': float(balanced_accuracy_score(yt, p_full)), 'flag_clean': int(len(flag(Xt)))}
        for typ in TYPES:
            r_s[typ] = {}
            for kind in KINDS:
                r_s[typ][kind] = {}
                for k in KS:
                    acc = {n: {'chg': [], 'bacc': []} for n in ARMS}; sens, fa, skipped = [], [], 0
                    for dr in range(DRAWS):
                        mi = lost(SEED, s, k, dr, kind, pos); X = Xt.copy()
                        if typ == 'flat':
                            X[:, mi] = 0.0
                        else:
                            g = np.random.default_rng([NSEED, s, k, dr, KINDS.index(kind), 1]); X[:, mi] = g.standard_normal((X.shape[0], k, X.shape[2])) * (NSD * sdc[mi])[None, :, None]
                        fl = flag(X); sens.append(float(np.isin(mi, fl).mean())); fa.append(int((~np.isin(fl, mi)).sum()))
                        P = {'none': ts_lr.predict(cov.transform(sosfiltfilt(SOS, X, axis=-1)))}
                        if len(fl) == 0 or C - len(fl) < MINLEFT:
                            skipped += int(len(fl) > 0); P['spline'] = P['cal+cc'] = P['dropfit'] = P['none']
                        else:
                            ob = np.setdiff1d(np.arange(C), fl); idx = np.concatenate([ob, fl]); kf = len(fl)
                            A = {'spline': _make_interpolation_matrix(pos[ob], pos[fl], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, fl)]).T}
                            Xs = X.copy(); Xs[:, fl] = np.einsum('mo,not->nmt', A['spline'], X[:, ob]); P['spline'] = ts_lr.predict(cov.transform(sosfiltfilt(SOS, Xs, axis=-1)))
                            Xa = X.copy(); Xa[:, fl] = np.einsum('mo,not->nmt', A['cal'], X[:, ob]); Cv = cov.transform(sosfiltfilt(SOS, Xa, axis=-1))
                            E = np.concatenate([-A['cal'], np.eye(kf)], axis=1); Cv[:, fl[:, None], fl[None, :]] += E @ Sb[np.ix_(idx, idx)] @ E.T; P['cal+cc'] = ts_lr.predict(Cv)
                            P['dropfit'] = mk().fit(cov.transform(Bc[:, ob]), yc).predict(cov.transform(sosfiltfilt(SOS, X[:, ob], axis=-1)))
                        for n in ARMS:
                            acc[n]['chg'].append(float((P[n] != p_full).mean())); acc[n]['bacc'].append(float(balanced_accuracy_score(yt, P[n])))
                    r_s[typ][kind][f'k{k}'] = {n: {q: float(np.mean(v)) for q, v in a.items()} for n, a in acc.items()}
                    r_s[typ][kind][f'k{k}'].update(sens=float(np.mean(sens)), false_alarms=float(np.mean(fa)), skipped=skipped)
        res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1); print(f'S{s:03d} done ({time.time()-t0:.0f}s)', flush=True)
    print(f'{len(res)} of {len(SUBJ)} participants saved'); sys.exit()

if mode == 'report':
    from scipy.stats import wilcoxon
    out = []
    for name in ('eegmmidb', 'cho'):
        p = os.path.join(OUT, name + '.json')
        if not os.path.exists(p):
            continue
        r = json.load(open(p)); S_ = list(r); out.append(f'{name.upper()}: {len(S_)} participants; all-channel bal.acc {100*np.mean([r[s]["acc_full"] for s in S_]):.1f}; channels flagged with nothing corrupted: mean {np.mean([r[s]["flag_clean"] for s in S_]):.2f}, participants with at least one {sum(r[s]["flag_clean"] > 0 for s in S_)}')
        for typ in TYPES:
            for kind in KINDS:
                for k in ('k8', 'k16'):
                    g = lambda n, q: np.array([r[s][typ][kind][k][n][q] for s in S_]); h = lambda q: np.array([r[s][typ][kind][k][q] for s in S_])
                    out.append(f' {typ} {kind} {k}: detected {100*h("sens").mean():.1f}% of corrupted channels, false alarms per draw {h("false_alarms").mean():.2f}, draws not handled {int(h("skipped").sum())}')
                    out.append('   change % (bal.acc %): ' + '  '.join(f'{n} {100*g(n,"chg").mean():.1f} ({100*g(n,"bacc").mean():.1f})' for n in ('none', 'spline', 'cal+cc', 'dropfit')))
                    pv = lambda a, b: wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
                    out.append('   p: ' + '  '.join(f'none vs {n} (change) {pv(g("none","chg"), g(n,"chg")):.2g}' for n in ('spline', 'cal+cc', 'dropfit')) + f'  | acc dropfit vs cal+cc {pv(g("dropfit","bacc"), g("cal+cc","bacc")):.2g}, dropfit vs spline {pv(g("dropfit","bacc"), g("spline","bacc")):.2g}')
    open(os.path.join(OUT, 'report.txt'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
