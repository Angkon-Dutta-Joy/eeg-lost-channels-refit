"""Baseline missing from both the preprint and our earlier runs:
drop the lost channels and refit the same decoder (OAS covariance -> tangent space -> logistic regression, 8-30 Hz)
on the remaining channels of the calibration epochs, then classify the test trial from its observed channels only.
No fill. Compared with cal+cc from the existing result files.

Usage: python -P tools/v2_dropfit.py <EEGMMIDB extracted root> ref     (preprint's 30 participants, its masks)
       python -P tools/v2_dropfit.py <EEGMMIDB extracted root> dev [draws]   (24 development participants, our masks)
Writes results/v2_ref/dropfit_ref30.json or results/v2_dev/dropfit_dev.json."""
import os, sys, json, glob, time, csv, collections
import numpy as np
import mne
from mne.datasets import eegbci
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); root, mode = sys.argv[1], sys.argv[2]
FS, WIN, KS = 128.0, 4.0, (8, 16)
SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos')
if mode == 'ref':
    man = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(ROOT, 'results', 'ref_preprint', 'physionet_score_manifest.csv'))):
        if r['run'] == '12':
            man[int(r['subject'])].append((int(r['trial_in_file']), int(r['trial_index'])))
    subs = sorted(man); DRAWS = 1
    out_p = os.path.join(ROOT, 'results', 'v2_ref', 'dropfit_ref30.json')
    ours = json.load(open(os.path.join(ROOT, 'results', 'v2_ref', 'lostcal_ref30.json'))); ours_name = 'cal+cc'
else:
    subs = json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['development']
    DRAWS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    out_p = os.path.join(ROOT, 'results', 'v2_dev', 'dropfit_dev.json')
    ours = json.load(open(os.path.join(ROOT, 'results', 'v2_dev', 'lostcal_cc.json'))); ours_name = 'cal_lam0.01+cc'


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


def clf():
    return make_pipeline(Covariances(estimator='oas'), TangentSpace(metric='riemann'),
                         LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))


def lost(s, k, d, i, tidx):
    if mode == 'ref':
        seed = int(np.random.SeedSequence([20260719, tidx, k]).generate_state(1, dtype=np.uint32)[0])
        return np.random.default_rng(seed).choice(64, size=k, replace=False)
    return np.random.default_rng([20261213, s, k, d, i]).choice(64, size=k, replace=False)


res = json.load(open(out_p)) if os.path.exists(out_p) else {}; t0 = time.time()
for s in subs:
    if str(s) in res:
        continue
    Xc, yc = map(np.concatenate, zip(epochs(prep(s, 4)), epochs(prep(s, 8)))); Xt, yt = epochs(prep(s, 12))
    Bc, Bt = sosfiltfilt(SOS, Xc, axis=-1), sosfiltfilt(SOS, Xt, axis=-1)
    p_full = clf().fit(Bc, yc).predict(Bt)
    tr = sorted(man[s]) if mode == 'ref' else [(i, None) for i in range(len(yt))]
    assert len(tr) == len(yt)
    r_s = {'acc_full': float(balanced_accuracy_score(yt, p_full))}
    for k in KS:
        chg, bacc = [], []
        for d in range(DRAWS):
            p = np.empty(len(yt), int)
            for i, (_, tidx) in enumerate(tr):
                ob = np.setdiff1d(np.arange(64), lost(s, k, d, i, tidx))
                p[i] = clf().fit(Bc[:, ob], yc).predict(Bt[i:i + 1, ob])[0]      # only observed channels of the test trial are read
            chg.append(float((p != p_full).mean())); bacc.append(float(balanced_accuracy_score(yt, p)))
        r_s[f'k{k}'] = {'chg': float(np.mean(chg)), 'bacc': float(np.mean(bacc))}
    res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
    print(f'S{s:03d} k8 {100*r_s["k8"]["chg"]:.1f} k16 {100*r_s["k16"]["chg"]:.1f} ({time.time()-t0:.0f}s)', flush=True)

S_ = [str(s) for s in subs]
print(f'\n{mode}: {len(S_)} participants, {DRAWS} mask draw(s) per trial; prediction change mean / median %, balanced accuracy %')
for k in KS:
    a = np.array([res[s][f'k{k}']['chg'] for s in S_]); b = np.array([ours[s][f'k{k}'][ours_name]['chg'] for s in S_])
    ba = np.mean([res[s][f'k{k}']['bacc'] for s in S_]); bb = np.mean([ours[s][f'k{k}'][ours_name]['bacc'] for s in S_])
    print(f'k={k}: drop-and-refit {100*a.mean():.1f} / {100*np.median(a):.1f}, bal.acc {100*ba:.1f}   |   {ours_name} {100*b.mean():.1f} / {100*np.median(b):.1f}, bal.acc {100*bb:.1f}'
          f'   |   refit lower for {int((a < b).sum())}, higher for {int((a > b).sum())}, Wilcoxon p {wilcoxon(a, b).pvalue:.3g}')
print('clean bal.acc %.1f' % (100 * np.mean([res[s]['acc_full'] for s in S_])))
