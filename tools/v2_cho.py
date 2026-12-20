"""Second dataset: Cho et al. 2017 (GigaDB 100295), 52 participants, 64 channels, left/right hand imagery.
Settings frozen in docs/SETTINGS_CHO.md before the run. Methods identical to tools/v2_persist.py; nothing is tuned.
Per participant: first 60% of the trials of each class = calibration, last 40% of each class = test (chronological).
Loss: one set of k = 8 or 16 channels for the whole test part; random or cluster; 10 draws;
masks default_rng([20261217, participant, k, draw, kind]).

Usage: python -P tools/v2_cho.py cache [seconds]    data/cho2017/raw/s##.mat -> data/v2_cache/cho_S##.npz
       python -P tools/v2_cho.py riem [seconds]     covariance decoder (resumes per participant)
       python -P tools/v2_cho.py report
Writes results/v2_cho/riem.json."""
import os, sys, json, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RAW = os.path.join(ROOT, 'data', 'cho2017', 'raw'); CACHE = os.path.join(ROOT, 'data', 'v2_cache'); os.makedirs(CACHE, exist_ok=True)
OUT = os.path.join(ROOT, 'results', 'v2_cho'); os.makedirs(OUT, exist_ok=True)
SUBJ = list(range(1, 53)); FS, WIN, NCAL = 128.0, 3.0, 60
KS, LAM, SEED, C, DRAWS, KINDS = (8, 16), 1e-2, 20261217, 64, 10, ('random', 'cluster')
mode = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()

if mode == 'cache':
    import mne, scipy.io as sio
    mont = mne.channels.make_standard_montage('biosemi64'); pos = np.array([mont.get_positions()['ch_pos'][c] for c in mont.ch_names])
    T = int(WIN * FS)
    for s in SUBJ:
        p = os.path.join(CACHE, f'cho_S{s:02d}.npz')
        if os.path.exists(p):
            continue
        if time.time() - t0 > BUDGET:
            break
        m = sio.loadmat(os.path.join(RAW, f's{s:02d}.mat'), squeeze_me=True, struct_as_record=False)['eeg']
        on = np.flatnonzero(np.asarray(m.imagery_event) == 1); assert len(on) in (100, 120) and int(m.srate) == 512, (s, len(on), m.srate)
        NCAL = round(0.6 * len(on))                             # first 60% of each class = calibration
        Xc, Xt, yc, yt, SS, n = [], [], [], [], 0.0, 0
        for lab, f in enumerate(('imagery_left', 'imagery_right')):
            raw = mne.io.RawArray(np.asarray(getattr(m, f)[:C], dtype=np.float64) * 1e-6, mne.create_info(mont.ch_names, 512.0, 'eeg'), verbose='ERROR')
            raw.filter(1.0, 40.0, fir_design='firwin', verbose='ERROR'); raw.resample(FS, verbose='ERROR')
            Y = raw.get_data() * 1e6; del raw
            o = np.round(on / 4).astype(int); X = np.stack([Y[:, a:a + T] for a in o]); X = (X - X.mean(-1, keepdims=True)).astype(np.float32)
            Xc.append(X[:NCAL]); Xt.append(X[NCAL:]); yc += [lab] * NCAL; yt += [lab] * (len(on) - NCAL)
            Yc = Y[:, :o[NCAL] - o[0]]; Yc = Yc - Yc.mean(1, keepdims=True); SS = SS + Yc @ Yc.T; n += Yc.shape[1]      # continuous calibration part only
        del m
        np.savez(p, Xc=np.concatenate(Xc), yc=np.array(yc), Xt=np.concatenate(Xt), yt=np.array(yt), S=SS / n, pos=pos)
        print(f'S{s:02d} cal {len(yc)} test {len(yt)} std {np.concatenate(Xc).std():.1f} uV ({time.time()-t0:.0f}s)', flush=True)
    print(f'{sum(os.path.exists(os.path.join(CACHE, f"cho_S{s:02d}.npz")) for s in SUBJ)} of 52 cached'); sys.exit()

from mne.channels.interpolation import _make_interpolation_matrix
from sklearn.metrics import balanced_accuracy_score


def lost(s, k, d, kind, pos):
    g = np.random.default_rng([SEED, s, k, d, KINDS.index(kind)])
    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
    mi = np.sort(mi)
    return mi, np.setdiff1d(np.arange(C), mi)


if mode == 'riem':
    from scipy.signal import butter, sosfiltfilt
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos')
    names = ['spline', 'cal', 'spline+cc', 'cal+cc', 'dropfit']
    out_p = os.path.join(OUT, 'riem.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for s in SUBJ:
        if str(s) in res:
            continue
        if time.time() - t0 > BUDGET:
            break
        d = dict(np.load(os.path.join(CACHE, f'cho_S{s:02d}.npz')))
        Xc, yc, Xt, yt, S, pos = d['Xc'].astype(np.float64), d['yc'], d['Xt'].astype(np.float64), d['yt'], d['S'], d['pos']
        Rm = S + LAM * np.trace(S) / C * np.eye(C)
        Bc, Bt = sosfiltfilt(SOS, Xc, axis=-1), sosfiltfilt(SOS, Xt, axis=-1); Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2])
        cov = Covariances(estimator='oas'); mk = lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
        ts_lr = mk().fit(cov.transform(Bc), yc); p_full = ts_lr.predict(cov.transform(Bt))
        r_s = {'acc_full': float(balanced_accuracy_score(yt, p_full)), 'n_test': int(len(yt))}
        for kind in KINDS:
            r_s[kind] = {}
            for k in KS:
                acc = {n: {'chg': [], 'bacc': []} for n in names}; err = {'spline': [], 'cal': []}
                for dr in range(DRAWS):
                    mi, ob = lost(s, k, dr, kind, pos); P = {}
                    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
                    for n, Am in A.items():
                        X = Xt.copy(); X[:, mi] = np.einsum('mo,not->nmt', Am, Xt[:, ob]); err[n].append(float(np.abs(X[:, mi] - Xt[:, mi]).mean()))
                        Cv = cov.transform(sosfiltfilt(SOS, X, axis=-1)); P[n] = ts_lr.predict(Cv)
                        E = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi])
                        Cv[:, mi[:, None], mi[None, :]] += E @ Sb[np.ix_(idx, idx)] @ E.T; P[n + '+cc'] = ts_lr.predict(Cv)
                    P['dropfit'] = mk().fit(cov.transform(Bc[:, ob]), yc).predict(cov.transform(Bt[:, ob]))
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

    r = json.load(open(os.path.join(OUT, 'riem.json'))); S_ = list(r); af = np.array([r[s]['acc_full'] for s in S_])
    print(f'CHO 2017, COVARIANCE DECODER, channels lost for the whole test part, {len(S_)} participants, {r[S_[0]]["n_test"]} test trials each (more where 120 trials per class were recorded); clean bal.acc {100*af.mean():.1f} ({int((af <= 0.55).sum())} participants at or below 55%)')
    for kind in KINDS:
        for k in ('k8', 'k16'):
            g = lambda n, q='chg': [r[s][kind][k][n][q] for s in S_]
            print(f' {kind} {k}: prediction change mean % (bal.acc %): ' + '  '.join(f'{n} {100*np.mean(g(n)):.1f} ({100*np.mean(g(n, "bacc")):.1f})' for n in r[S_[0]][kind][k]))
            print('   C2 cal+cc vs spline      ', cmp(g('cal+cc'), g('spline')))
            print('   cal (no correction) vs spline', cmp(g('cal'), g('spline')))
            print('   dropfit vs cal+cc        ', cmp(g('dropfit'), g('cal+cc')))
            print('   bal.acc dropfit vs cal+cc', cmp(g('dropfit', 'bacc'), g('cal+cc', 'bacc')))
            a, b = np.array(g('cal', 'mae')), np.array(g('spline', 'mae'))
            print(f'   C3 MAE cal {a.mean():.2f} vs spline {b.mean():.2f} uV; lower for {int((a<b).sum())} of {len(a)}; p {wilcoxon(a, b).pvalue:.2g}')
