"""Sensitivity run on Cho 2017 (docs/SETTINGS_CHO_SENS.md, frozen before the run): average reference and the
dataset's marked bad trials removed. Covariance decoder only. Same split, masks and methods as tools/v2_cho.py.

Average reference without using lost channels: the decoder is fitted on calibration data referenced to the average
of all 64 channels. For a test trial with lost channels only the observed channels exist, so they are referenced to
THEIR average, the lost channels are filled in that reference (fills estimated from calibration statistics expressed
in the same reference), and the filled trial is then referenced to the average of all 64 channels.
Drop-and-refit: calibration and test both referenced to the average of the observed channels.

Usage: python -P tools/v2_cho_sens.py riem [seconds] | report        Writes results/v2_cho/sens_riem.json."""
import os, sys, json, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_cho')
SUBJ = list(range(1, 53)); FS, KS, LAM, SEED, C, DRAWS, KINDS = 128.0, (8, 16), 1e-2, 20261217, 64, 10, ('random', 'cluster')
MIN_CAL, MIN_TEST = 20, 10                                      # per class, after removing bad trials; otherwise the participant is excluded
mode = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()
BAD = json.load(open(os.path.join(OUT, 'bad_trials.json')))


def keep_masks(s):
    v = BAD[str(s)]; n = v['n']; nc = round(0.6 * n); kc, kt = [], []
    for c in (0, 1):
        bad = set(v['bad_trial_idx_voltage'][c]) | set(v['bad_trial_idx_mi'][c])          # 1-based trial numbers within the class
        good = np.array([(i + 1) not in bad for i in range(n)]); kc.append(good[:nc]); kt.append(good[nc:])
    return np.concatenate(kc), np.concatenate(kt)                # cache order: left then right


def lost(s, k, d, kind, pos):
    g = np.random.default_rng([SEED, s, k, d, KINDS.index(kind)])
    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
    mi = np.sort(mi)
    return mi, np.setdiff1d(np.arange(C), mi)


if mode == 'riem':
    from scipy.signal import butter, sosfiltfilt
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from mne.channels.interpolation import _make_interpolation_matrix
    SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos'); H = np.eye(C) - 1.0 / C
    names = ['spline', 'cal', 'spline+cc', 'cal+cc', 'dropfit']
    out_p = os.path.join(OUT, 'sens_riem.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for s in SUBJ:
        if str(s) in res:
            continue
        if time.time() - t0 > BUDGET:
            break
        d = dict(np.load(os.path.join(CACHE, f'cho_S{s:02d}.npz'))); kc, kt = keep_masks(s)
        Xc, yc, Xt, yt, S, pos = d['Xc'].astype(np.float64)[kc], d['yc'][kc], d['Xt'].astype(np.float64)[kt], d['yt'][kt], d['S'], d['pos']
        if min(np.bincount(yc, minlength=2)) < MIN_CAL or min(np.bincount(yt, minlength=2)) < MIN_TEST:
            res[str(s)] = {'excluded': True, 'n_cal': np.bincount(yc, minlength=2).tolist(), 'n_test': np.bincount(yt, minlength=2).tolist()}
            json.dump(res, open(out_p, 'w'), indent=1); print(f'S{s:02d} excluded', flush=True); continue
        Bc, Bt = sosfiltfilt(SOS, Xc, axis=-1), sosfiltfilt(SOS, Xt, axis=-1)                  # band-passed, recording reference
        car = lambda X: X - X.mean(1, keepdims=True)
        Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2])
        cov = Covariances(estimator='oas'); mk = lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
        ts_lr = mk().fit(cov.transform(car(Bc)), yc); p_full = ts_lr.predict(cov.transform(car(Bt))); Xt_car = car(Xt)
        r_s = {'acc_full': float(balanced_accuracy_score(yt, p_full)), 'n_cal': int(len(yc)), 'n_test': int(len(yt))}
        for kind in KINDS:
            r_s[kind] = {}
            for k in KS:
                acc = {n: {'chg': [], 'bacc': []} for n in names}; err = {'spline': [], 'cal': []}
                for dr in range(DRAWS):
                    mi, ob = lost(s, k, dr, kind, pos); P = {}
                    R = np.eye(C); R[:, ob] -= 1.0 / len(ob)                                       # reference to the average of the observed channels
                    S1, Sb1 = R @ S @ R.T, R @ Sb @ R.T; Rm = S1 + LAM * np.trace(S1) / C * np.eye(C)
                    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
                    Xo = Xt[:, ob] - Xt[:, ob].mean(1, keepdims=True); G = H[:, mi]
                    for n, Am in A.items():
                        X = np.empty_like(Xt); X[:, ob] = Xo; X[:, mi] = np.einsum('mo,not->nmt', Am, Xo); X = car(X)
                        err[n].append(float(np.abs(X[:, mi] - Xt_car[:, mi]).mean()))
                        Cv = cov.transform(sosfiltfilt(SOS, X, axis=-1)); P[n] = ts_lr.predict(Cv)
                        E = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi])
                        P[n + '+cc'] = ts_lr.predict(Cv + G @ (E @ Sb1[np.ix_(idx, idx)] @ E.T) @ G.T)
                    co = lambda B: B[:, ob] - B[:, ob].mean(1, keepdims=True)
                    P['dropfit'] = mk().fit(cov.transform(co(Bc)), yc).predict(cov.transform(co(Bt)))
                    for n in names:
                        acc[n]['chg'].append(float((P[n] != p_full).mean())); acc[n]['bacc'].append(float(balanced_accuracy_score(yt, P[n])))
                r_s[kind][f'k{k}'] = {n: {q: float(np.mean(v)) for q, v in a.items()} for n, a in acc.items()}
                for n in err:
                    r_s[kind][f'k{k}'][n]['mae'] = float(np.mean(err[n]))
        res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
        print(f'S{s:02d} done ({time.time()-t0:.0f}s)', flush=True)
    print(f'{len(res)} of 52 participants saved'); sys.exit()

if mode == 'report':
    from scipy.stats import wilcoxon

    def cmp(a, b):
        a, b = np.array(a), np.array(b)
        p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
        return f'{100*a.mean():5.1f} vs {100*b.mean():5.1f}  ({100*(1-a.mean()/b.mean()):+.0f}% rel.; lower for {int((a<b).sum())}, higher for {int((a>b).sum())} of {len(a)}; p {p:.2g})'

    r = json.load(open(os.path.join(OUT, 'sens_riem.json'))); ex = [s for s in r if r[s].get('excluded')]; S_ = [s for s in r if s not in ex]
    af = np.array([r[s]['acc_full'] for s in S_])
    print(f'CHO 2017 SENSITIVITY (average reference, bad trials removed), {len(S_)} participants (excluded for too few trials: {", ".join(ex) or "none"}); '
          f'test trials per person median {int(np.median([r[s]["n_test"] for s in S_]))}; clean bal.acc {100*af.mean():.1f} ({int((af <= 0.55).sum())} at or below 55%)')
    for kind in KINDS:
        for k in ('k8', 'k16'):
            g = lambda n, q='chg': [r[s][kind][k][n][q] for s in S_]
            print(f' {kind} {k}: prediction change mean % (bal.acc %): ' + '  '.join(f'{n} {100*np.mean(g(n)):.1f} ({100*np.mean(g(n, "bacc")):.1f})' for n in r[S_[0]][kind][k]))
            print('   C2 cal+cc vs spline      ', cmp(g('cal+cc'), g('spline')))
            print('   cal+cc vs spline+cc      ', cmp(g('cal+cc'), g('spline+cc')))
            print('   cal (no correction) vs spline', cmp(g('cal'), g('spline')))
            print('   dropfit vs cal+cc        ', cmp(g('dropfit'), g('cal+cc')))
            print('   bal.acc dropfit vs cal+cc', cmp(g('dropfit', 'bacc'), g('cal+cc', 'bacc')))
            a, b = np.array(g('cal', 'mae')), np.array(g('spline', 'mae'))
            print(f'   C3 error cal / spline: mean ratio {np.mean(a/b):.2f}; lower for {int((a<b).sum())} of {len(a)}; p {wilcoxon(a, b).pvalue:.2g}')
