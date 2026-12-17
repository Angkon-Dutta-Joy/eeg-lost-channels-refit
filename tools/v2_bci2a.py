"""Third data set: BCI Competition IV 2a (BNCI 001-2014 files), 9 participants, 22 channels, 4 classes, two sessions.
Protocol of arXiv 2612.12584 (code commit c0efa23, src/pnp/datasets/bci_iv_2a.py, scripts/decode.py, scripts/benchmark.py):
1-40 Hz zero-phase FIR on the continuous data, 250 Hz, trials 2-6 s after trial start (1000 samples, starting at the cue),
mean removed per trial and channel, no re-referencing, artefact-marked trials kept; tangent-space decoder fitted on the
288 trials of session T and tested on the 288 trials of session E. Difference, stated: we read the BNCI .mat files
(run by run) and not the competition's GDF files.

Usage: python -P tools/v2_bci2a.py cache            data/bci2a/raw/A0#[TE].mat -> data/v2_cache/bci2a_S#.npz
       python -P tools/v2_bci2a.py check            spline with the benchmark's per-trial masks against its published values
       python -P tools/v2_bci2a.py ref [seconds]    all methods with the benchmark's per-trial masks (resumes)
       python -P tools/v2_bci2a.py persist [seconds] whole-session loss (docs/SETTINGS_BCI2A.md; resumes)
Writes results/v2_bci2a/check.txt, ref.json, persist.json."""
import os, sys, json, time, csv
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RAW = os.path.join(ROOT, 'data', 'bci2a', 'raw'); CACHE = os.path.join(ROOT, 'data', 'v2_cache'); os.makedirs(CACHE, exist_ok=True); OUT = os.path.join(ROOT, 'results', 'v2_bci2a'); os.makedirs(OUT, exist_ok=True)
PUB = os.path.join(ROOT, 'results', 'ref_preprint')
FS, C, T, KS, LAM, MASK_SEED, SEED, DRAWS, KINDS = 250.0, 22, 1000, (3, 6), 1e-2, 20260719, 20261221, 10, ('random', 'cluster')
NAMES = ['Fz', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'P1', 'Pz', 'P2', 'POz']
mode = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()

if mode == 'cache':
    import mne, scipy.io as sio
    cp = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']; pos = np.array([cp[n] for n in NAMES])
    for s in range(1, 10):
        out = {}
        for ses in 'TE':
            runs = sio.loadmat(os.path.join(RAW, f'A0{s}{ses}.mat'), squeeze_me=True, struct_as_record=False)['data']
            X, y, art, SS, n = [], [], [], 0.0, 0
            for r in np.atleast_1d(runs):
                tr = np.atleast_1d(r.trial).astype(int)
                if len(tr) == 0:
                    continue
                assert int(r.fs) == 250 and r.X.shape[1] == 25, (s, ses, r.fs, r.X.shape)
                Y = mne.filter.filter_data(np.asarray(r.X[:, :C], dtype=np.float64).T, FS, 1.0, 40.0, fir_design='firwin', verbose='ERROR')
                for a in tr:                                    # trial onsets are 1-based sample numbers of the trial start
                    X.append(Y[:, a - 1 + 500:a - 1 + 500 + T])
                y += list(np.atleast_1d(r.y).astype(int) - 1); art += list(np.atleast_1d(r.artifacts).astype(int))
                Yc = Y - Y.mean(1, keepdims=True); SS = SS + Yc @ Yc.T; n += Y.shape[1]
            X = np.stack(X); X = (X - X.mean(-1, keepdims=True)).astype(np.float32); assert X.shape == (288, C, T), (s, ses, X.shape)
            out['X' + ses], out['y' + ses], out['art' + ses] = X, np.array(y), np.array(art)
            if ses == 'T':
                out['S'] = SS / n
        np.savez(os.path.join(CACHE, f'bci2a_S{s}.npz'), pos=pos, **out)
        print(f'S{s}: T {out["XT"].shape} classes {np.bincount(out["yT"])} std {out["XT"].std():.2f}; E classes {np.bincount(out["yE"])} artefacts T {int(out["artT"].sum())} E {int(out["artE"].sum())}', flush=True)
    sys.exit()

from scipy.signal import butter, sosfiltfilt
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from mne.channels.interpolation import _make_interpolation_matrix
SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos'); cov = Covariances(estimator='oas'); bp = lambda X: sosfiltfilt(SOS, X, axis=-1)
mk = lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
METH = ['spline', 'cal', 'spline+cc', 'cal+cc', 'dropfit']


def load(s):
    d = dict(np.load(os.path.join(CACHE, f'bci2a_S{s}.npz')))
    return d['XT'].astype(np.float64), d['yT'], d['XE'].astype(np.float64), d['yE'], d['S'], d['pos']


def bench_mask(s, j, k):                                        # the benchmark's per-trial channel set; global trial index
    tidx = (s - 1) * 576 + 288 + j
    seed = int(np.random.SeedSequence([MASK_SEED, tidx, k]).generate_state(1, dtype=np.uint32)[0])
    return np.sort(np.random.default_rng(seed).choice(C, size=k, replace=False))


def session_mask(s, k, d, kind, pos):
    g = np.random.default_rng([SEED, s, k, d, KINDS.index(kind)])
    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
    return np.sort(mi)


def handle(Xe, mi, pos, Rm, Sb, Bc, yc, clf, want):
    """Predictions of every method in `want` for trials Xe (n, C, T) that all lose the channels mi."""
    ob = np.setdiff1d(np.arange(C), mi); k = len(mi); P, E_ = {}, {}
    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
    for n, Am in A.items():
        X = Xe.copy(); X[:, mi] = np.einsum('mo,not->nmt', Am, Xe[:, ob]).astype(np.float32); E_[n] = np.abs(X[:, mi] - Xe[:, mi]).mean(axis=(1, 2))
        Cv = cov.transform(bp(X)); P[n] = clf.predict(Cv)
        if n + '+cc' in want:
            Em = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi]); Cv[:, mi[:, None], mi[None, :]] += Em @ Sb[np.ix_(idx, idx)] @ Em.T; P[n + '+cc'] = clf.predict(Cv)
    if 'dropfit' in want:
        P['dropfit'] = mk().fit(cov.transform(Bc[:, ob]), yc).predict(cov.transform(bp(Xe[:, ob])))
    return P, E_


def prep(s):
    Xc, yc, Xe, ye, S, pos = load(s); Rm = S + LAM * np.trace(S) / C * np.eye(C); Bc = bp(Xc)
    Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2]); clf = mk().fit(cov.transform(Bc), yc); p_full = clf.predict(cov.transform(bp(Xe)))
    return Xc, yc, Xe, ye, pos, Rm, Sb, Bc, clf, p_full


if mode == 'check':
    clean = {int(r['subject']): float(r['balanced_accuracy']) for r in csv.DictReader(open(os.path.join(PUB, 'bci_downstream_clean_participant_performance.csv')))}
    pub = {(int(r['subject']), r['severity']): (float(r['prediction_flip_rate']), float(r['balanced_accuracy'])) for r in csv.DictReader(open(os.path.join(PUB, 'bci_downstream_restored_participant_seed_metrics.csv'))) if r['model'] == 'spherical_spline'}
    mae = {(int(r['subject']), r['severity']): float(r['mae_miss']) for r in csv.DictReader(open(os.path.join(PUB, 'bci_figure2bc_absolute_participant_units.csv'))) if r['model'] == 'spherical_spline' and r['dataset'].startswith('bci')}
    lines = []; dmax = {'clean': 0.0, 'flip': 0.0, 'bacc': 0.0, 'mae': 0.0}
    for s in range(1, 10):
        Xc, yc, Xe, ye, pos, Rm, Sb, Bc, clf, p_full = prep(s); a = balanced_accuracy_score(ye, p_full); dmax['clean'] = max(dmax['clean'], abs(a - clean[s]))
        row = f'S{s}: all-channel bal.acc ours {a:.4f} published {clean[s]:.4f}'
        for k, sev in ((3, 'moderate'), (6, 'severe')):
            p = np.empty(288, int); e = np.empty(288)
            for j in range(288):
                P, E_ = handle(Xe[j:j + 1], bench_mask(s, j, k), pos, Rm, Sb, Bc, yc, clf, ['spline']); p[j] = P['spline'][0]; e[j] = E_['spline'][0]
            f, b, m = float((p != p_full).mean()), balanced_accuracy_score(ye, p), float(e.mean()); pf, pb = pub[(s, sev)]; pm = mae.get((s, sev), float('nan'))
            dmax['flip'] = max(dmax['flip'], abs(f - pf)); dmax['bacc'] = max(dmax['bacc'], abs(b - pb)); dmax['mae'] = max(dmax['mae'], abs(m - pm))
            row += f' | k{k}: change {f:.4f} / {pf:.4f}, bal.acc {b:.4f} / {pb:.4f}, MAE {m:.4f} / {pm:.4f}'
        lines.append(row); print(row, flush=True)
    lines.append('largest absolute difference from the published per-participant values: ' + ', '.join(f'{k} {v:.4f}' for k, v in dmax.items()))
    open(os.path.join(OUT, 'check.txt'), 'w').write('\n'.join(lines) + '\n'); print(lines[-1]); sys.exit()

if mode == 'ref':
    out_p = os.path.join(OUT, 'ref.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for s in range(1, 10):
        if str(s) in res:
            continue
        if time.time() - t0 > BUDGET:
            break
        Xc, yc, Xe, ye, pos, Rm, Sb, Bc, clf, p_full = prep(s); r_s = {'acc_full': float(balanced_accuracy_score(ye, p_full))}
        for k in KS:
            P = {n: np.empty(288, int) for n in METH}; E_ = {'spline': np.empty(288), 'cal': np.empty(288)}
            for j in range(288):
                Pj, Ej = handle(Xe[j:j + 1], bench_mask(s, j, k), pos, Rm, Sb, Bc, yc, clf, METH)
                for n in METH:
                    P[n][j] = Pj[n][0]
                for n in E_:
                    E_[n][j] = Ej[n][0]
            r_s[f'k{k}'] = {n: {'chg': float((P[n] != p_full).mean()), 'bacc': float(balanced_accuracy_score(ye, P[n]))} for n in METH}
            for n in E_:
                r_s[f'k{k}'][n]['mae'] = float(E_[n].mean())
        res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1); print(f'S{s} done ({time.time()-t0:.0f}s)', flush=True)
    print(f'{len(res)} of 9 saved'); sys.exit()

if mode == 'persist':
    out_p = os.path.join(OUT, 'persist.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for s in range(1, 10):
        if str(s) in res:
            continue
        if time.time() - t0 > BUDGET:
            break
        Xc, yc, Xe, ye, pos, Rm, Sb, Bc, clf, p_full = prep(s); r_s = {'acc_full': float(balanced_accuracy_score(ye, p_full))}
        for kind in KINDS:
            r_s[kind] = {}
            for k in KS:
                acc = {n: {'chg': [], 'bacc': []} for n in METH}; err = {'spline': [], 'cal': []}
                for dr in range(DRAWS):
                    P, E_ = handle(Xe, session_mask(s, k, dr, kind, pos), pos, Rm, Sb, Bc, yc, clf, METH)
                    for n in METH:
                        acc[n]['chg'].append(float((P[n] != p_full).mean())); acc[n]['bacc'].append(float(balanced_accuracy_score(ye, P[n])))
                    for n in err:
                        err[n].append(float(E_[n].mean()))
                r_s[kind][f'k{k}'] = {n: {q: float(np.mean(v)) for q, v in a.items()} for n, a in acc.items()}
                for n in err:
                    r_s[kind][f'k{k}'][n]['mae'] = float(np.mean(err[n]))
        res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1); print(f'S{s} done ({time.time()-t0:.0f}s)', flush=True)
    print(f'{len(res)} of 9 saved')
