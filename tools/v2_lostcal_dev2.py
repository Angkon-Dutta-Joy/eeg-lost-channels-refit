"""Development exploration after the first development test: does restoring the variance that a mean fill
removes keep the decoder's predictions? The classifier of arXiv 2612.12584 reads only the 8-30 Hz trial covariance.
A fill x_m = A x_o (A = spline matrix or calibration-covariance weights) has too little variance in the lost channels.
The calibration runs give the covariance of what the fill misses, D = [-A, I] S_band [-A, I]'. Variants '+cc' add D to
the lost-channel block of the trial covariance before the tangent-space step. Same data, masks and classifier as
tools/v2_lostcal_dev.py. DEVELOPMENT participants only. Writes results/v2_dev/lostcal_cc.json.
Usage: python -P tools/v2_lostcal_dev2.py <EEGMMIDB extracted root>"""
import os, sys, json, glob, time
import numpy as np
import mne
from mne.datasets import eegbci
from mne.channels.interpolation import _make_interpolation_matrix
from scipy.signal import butter, sosfiltfilt
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); root = sys.argv[1]
subs = json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['development']
FS, WIN, KS, DRAWS, SEED, LAMS = 128.0, 4.0, (8, 16), 20, 20261213, (1e-3, 1e-2)
SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos')


def prep(s, r):
    raw = mne.io.read_raw_edf(glob.glob(os.path.join(root, '**', f'S{s:03d}R{r:02d}.edf'), recursive=True)[0], preload=True, verbose='ERROR')
    eegbci.standardize(raw); raw.pick('eeg'); raw.filter(1.0, 40.0, fir_design='firwin', verbose='ERROR')
    if not np.isclose(raw.info['sfreq'], FS):
        raw.resample(FS, verbose='ERROR')
    return raw


def epochs(raw):
    ev, _ = mne.events_from_annotations(raw, event_id={'T1': 1, 'T2': 2}, verbose='ERROR')
    ep = mne.Epochs(raw, ev, event_id={'l': 1, 'r': 2}, tmin=0.0, tmax=WIN - 1.0 / FS, baseline=None, preload=True, verbose='ERROR')
    X = ep.get_data(copy=True) * 1e6
    return X - X.mean(-1, keepdims=True), ep.events[:, 2] - 1


out_p = os.path.join(ROOT, 'results', 'v2_dev', 'lostcal_cc.json'); res = {}; t0 = time.time()
for s in subs:
    raws = {r: prep(s, r) for r in (4, 8, 12)}
    ch = raws[12].ch_names; C = len(ch)
    mont = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']; pos = np.array([mont[c] for c in ch])
    Xc, yc = map(np.concatenate, zip(epochs(raws[4]), epochs(raws[8]))); Xt, yt = epochs(raws[12])
    Yc = [raws[r].get_data() * 1e6 for r in (4, 8)]; Yc = [y - y.mean(1, keepdims=True) for y in Yc]
    S = sum(y @ y.T for y in Yc) / sum(y.shape[1] for y in Yc)                      # 1-40 Hz, for the fill weights
    Bc = sosfiltfilt(SOS, Xc, axis=-1); Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2])   # 8-30 Hz calibration epochs
    cov, ts_lr = Covariances(estimator='oas'), make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
    ts_lr.fit(cov.transform(Bc), yc); p_full = ts_lr.predict(cov.transform(sosfiltfilt(SOS, Xt, axis=-1)))
    names = ['spline', 'spline+cc'] + [f'cal_lam{l}{c}' for l in LAMS for c in ('', '+cc')]
    r_s = {'acc_full': float(balanced_accuracy_score(yt, p_full))}
    for k in KS:
        acc = {n: {'chg': [], 'bacc': []} for n in names}
        for d in range(DRAWS):
            Cv = {n: np.empty((len(Xt), C, C)) for n in names}
            for i in range(len(Xt)):
                mi = np.sort(np.random.default_rng([SEED, s, k, d, i]).choice(C, size=k, replace=False)); ob = np.setdiff1d(np.arange(C), mi)
                A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5)}
                for l in LAMS:
                    Rm = S + l * np.trace(S) / C * np.eye(C); A[f'cal_lam{l}'] = np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T
                for n, Am in A.items():
                    x = Xt[i].copy(); x[mi] = Am @ Xt[i, ob]
                    c0 = cov.transform(sosfiltfilt(SOS, x[None], axis=-1))[0]; Cv[n][i] = c0
                    E = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi])
                    c1 = c0.copy(); c1[np.ix_(mi, mi)] += E @ Sb[np.ix_(idx, idx)] @ E.T; Cv[n + '+cc'][i] = c1
            for n in names:
                p = ts_lr.predict(Cv[n]); acc[n]['chg'].append(float((p != p_full).mean())); acc[n]['bacc'].append(float(balanced_accuracy_score(yt, p)))
        r_s[f'k{k}'] = {n: {m: float(np.mean(v)) for m, v in a.items()} for n, a in acc.items()}
    res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
    print(f'S{s:03d} ' + ' | '.join(f'k{k}: ' + ' '.join(f'{100*r_s[f"k{k}"][n]["chg"]:.0f}' for n in names) for k in KS) + f' ({time.time()-t0:.0f}s)', flush=True)
S_ = sorted(res, key=int)
for k in ('k8', 'k16'):
    print(k)
    for n in names:
        a = np.array([res[s][k][n]['chg'] for s in S_]); b = np.array([res[s][k][n]['bacc'] for s in S_])
        print(f'  {n:16s} change mean {100*a.mean():5.1f}%  median {100*np.median(a):5.1f}%  bal.acc {100*b.mean():5.1f}%')
print('clean bal.acc', round(100 * np.mean([res[s]['acc_full'] for s in S_]), 1))
