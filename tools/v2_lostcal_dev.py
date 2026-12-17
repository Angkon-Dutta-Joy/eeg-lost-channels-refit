"""Development test. DEVELOPMENT participants only.

Setting of arXiv 2612.12584 (PhysioNet part), copied from its public code (github.com/jiwoonl/eeg-reconstruction-benchmark,
commit c0efa23): left/right fist imagery, runs 4 and 8 = calibration, run 12 = test; preprocessing 1-40 Hz FIR on the
continuous 64-channel data, resampling to 128 Hz, epochs 0-4 s, microvolts, mean removed per trial and channel;
classifier = OAS covariance -> Riemannian tangent space -> logistic regression on 8-30 Hz epochs, fitted on the
calibration runs with all channels and then fixed; 8 or 16 channels lost per test trial; spherical spline with
alpha 1e-5. Differences, stated: masks come from our own seeds, with 20 draws per trial instead of 1.

Compared fills for the lost channels of a test trial (only the observed channels of that trial are read):
  zero          zeros (as in the benchmark's input)
  spline        spherical spline
  cal_lam<l>    channel-on-channels fill, covariance of the person's calibration runs 4 and 8
  prev_lam<l>   same, covariance of all runs recorded before run 12 (R01-R11)
The decision rule uses cal_lam0.01 (ridge fixed in advance), spline as reference.

Usage: python -P tools/v2_lostcal_dev.py <EEGMMIDB extracted root> [n_participants]
Writes results/v2_dev/lostcal.json.
"""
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

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
root = sys.argv[1]
GROUPS = json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))
subs = GROUPS['development'][:int(sys.argv[2])] if len(sys.argv) > 2 else GROUPS['development']
FS, WIN, KS, DRAWS, SEED, LAMS = 128.0, 4.0, (8, 16), 20, 20261213, (1e-3, 1e-2, 1e-1)
SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos')


def prep(s, r):
    p = glob.glob(os.path.join(root, '**', f'S{s:03d}R{r:02d}.edf'), recursive=True)[0]
    raw = mne.io.read_raw_edf(p, preload=True, verbose='ERROR')
    eegbci.standardize(raw); raw.pick('eeg')
    raw.filter(1.0, 40.0, fir_design='firwin', verbose='ERROR')
    if not np.isclose(raw.info['sfreq'], FS):
        raw.resample(FS, verbose='ERROR')
    return raw


def epochs(raw):
    ev, _ = mne.events_from_annotations(raw, event_id={'T1': 1, 'T2': 2}, verbose='ERROR')
    ep = mne.Epochs(raw, ev, event_id={'l': 1, 'r': 2}, tmin=0.0, tmax=WIN - 1.0 / FS, baseline=None, preload=True, verbose='ERROR')
    X = ep.get_data(copy=True) * 1e6
    return X - X.mean(-1, keepdims=True), ep.events[:, 2] - 1


def cov_of(raws):
    S = 0.0; n = 0
    for raw in raws:
        Y = raw.get_data() * 1e6; Y = Y - Y.mean(1, keepdims=True); S = S + Y @ Y.T; n += Y.shape[1]
    return S / n


def clf():
    return make_pipeline(Covariances(estimator='oas'), TangentSpace(metric='riemann'),
                         LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))


out_p = os.path.join(ROOT, 'results', 'v2_dev', 'lostcal.json')
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
t0 = time.time()
for s in subs:
    if str(s) in res:
        continue
    raws = {r: prep(s, r) for r in range(1, 13)}
    ch = raws[12].ch_names; C = len(ch)
    mont = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']
    pos = np.array([mont[c] for c in ch])
    Xc, yc = map(np.concatenate, zip(epochs(raws[4]), epochs(raws[8])))
    Xt, yt = epochs(raws[12])
    S = {'cal': cov_of([raws[4], raws[8]]), 'prev': cov_of([raws[r] for r in range(1, 12)])}
    R = {(n, lam): S[n] + lam * np.trace(S[n]) / C * np.eye(C) for n in S for lam in LAMS}
    model = clf().fit(sosfiltfilt(SOS, Xc, axis=-1), yc)
    p_full = model.predict(sosfiltfilt(SOS, Xt, axis=-1))
    names = ['zero', 'spline'] + [f'{n}_lam{lam}' for n in S for lam in LAMS]
    r_s = {'n_cal': int(len(yc)), 'n_test': int(len(yt)), 'acc_full': float(balanced_accuracy_score(yt, p_full))}
    for k in KS:
        acc = {n: {'mae': [], 'chg': [], 'bacc': []} for n in names}
        for d in range(DRAWS):
            F = {n: Xt.copy() for n in names}; M = np.zeros((len(Xt), C), bool)
            for i in range(len(Xt)):
                mi = np.sort(np.random.default_rng([SEED, s, k, d, i]).choice(C, size=k, replace=False))
                ob = np.setdiff1d(np.arange(C), mi); M[i, mi] = True; xo = Xt[i, ob]
                F['zero'][i, mi] = 0.0
                F['spline'][i, mi] = _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5) @ xo
                for (n, lam), Rm in R.items():
                    F[f'{n}_lam{lam}'][i, mi] = np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T @ xo
            for n in names:
                p = model.predict(sosfiltfilt(SOS, F[n], axis=-1))
                acc[n]['mae'].append(float(np.abs(F[n] - Xt)[M].mean())); acc[n]['chg'].append(float((p != p_full).mean()))
                acc[n]['bacc'].append(float(balanced_accuracy_score(yt, p)))
        r_s[f'k{k}'] = {n: {m: float(np.mean(v)) for m, v in a.items()} for n, a in acc.items()}
        print(f'S{s:03d} k={k}: ' + '  '.join(f'{n} mae {a["mae"]:.2f} chg {100*a["chg"]:.1f}' for n, a in r_s[f'k{k}'].items()
                                            if n in ('zero', 'spline', 'cal_lam0.01', 'prev_lam0.01')) + f'  ({time.time()-t0:.0f}s)', flush=True)
    res[str(s)] = r_s
    json.dump(res, open(out_p, 'w'), indent=1)
print('done')
