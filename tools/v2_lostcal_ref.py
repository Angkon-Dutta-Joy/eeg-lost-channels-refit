"""Confirmatory run of docs/SETTINGS_LOSTCAL.md (committed before this run) on the 30 held-out participants of
arXiv 2612.12584, with that preprint's own masks, so that our figures sit beside its published ones.
Methods and classifier exactly as tools/v2_lostcal_dev2.py; one mask per trial (the preprint's).
Usage: python -P tools/v2_lostcal_ref.py <EEGMMIDB extracted root>
Writes results/v2_ref/lostcal_ref30.json."""
import os, sys, json, glob, time, csv, collections
import numpy as np
import mne
from mne.datasets import eegbci
from mne.channels.interpolation import _make_interpolation_matrix
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); root = sys.argv[1]
REF = os.path.join(ROOT, 'results', 'ref_preprint')
FS, WIN, KS, LAM, MASK_SEED = 128.0, 4.0, (8, 16), 1e-2, 20260719
SEV = {8: 'moderate', 16: 'severe'}
SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos')
man = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(REF, 'physionet_score_manifest.csv'))):
    if r['run'] == '12':
        man[int(r['subject'])].append((int(r['trial_in_file']), int(r['trial_index']), int(r['label'])))
pub = collections.defaultdict(dict)
for r in csv.DictReader(open(os.path.join(REF, 'physionet_downstream_participant_units.csv'))):
    pub[(r['model'], r['severity'])][int(r['subject'])] = {'mae': float(r['mae_miss']), 'chg': float(r['prediction_flip_rate']), 'bacc': float(r['balanced_accuracy'])}
pub_clean = {int(r['subject']): float(r['balanced_accuracy']) for r in csv.DictReader(open(os.path.join(REF, 'physionet_downstream_clean_participant_performance.csv')))}
subs = sorted(man)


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


out_p = os.path.join(ROOT, 'results', 'v2_ref', 'lostcal_ref30.json'); os.makedirs(os.path.dirname(out_p), exist_ok=True)
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
names = ['spline', 'spline+cc', 'cal', 'cal+cc']; t0 = time.time()
for s in subs:
    if str(s) in res:
        continue
    raws = {r: prep(s, r) for r in (4, 8, 12)}
    ch = raws[12].ch_names; C = len(ch)
    mont = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']; pos = np.array([mont[c] for c in ch])
    Xc, yc = map(np.concatenate, zip(epochs(raws[4]), epochs(raws[8]))); Xt, yt = epochs(raws[12])
    tr = sorted(man[s])
    assert len(tr) == len(yt) and [t[0] for t in tr] == list(range(len(yt))) and [t[2] for t in tr] == list(yt), f'S{s}: trials differ from the manifest'
    Yc = [raws[r].get_data() * 1e6 for r in (4, 8)]; Yc = [y - y.mean(1, keepdims=True) for y in Yc]
    S = sum(y @ y.T for y in Yc) / sum(y.shape[1] for y in Yc)
    Rm = S + LAM * np.trace(S) / C * np.eye(C)
    Bc = sosfiltfilt(SOS, Xc, axis=-1); Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2])
    cov, ts_lr = Covariances(estimator='oas'), make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
    ts_lr.fit(cov.transform(Bc), yc); p_full = ts_lr.predict(cov.transform(sosfiltfilt(SOS, Xt, axis=-1)))
    r_s = {'n_cal': int(len(yc)), 'n_test': int(len(yt)), 'acc_full': float(balanced_accuracy_score(yt, p_full))}
    for k in KS:
        Cv = {n: np.empty((len(Xt), C, C)) for n in names}; err = {'spline': [], 'cal': []}
        for i, (_, tidx, _) in enumerate(tr):
            seed = int(np.random.SeedSequence([MASK_SEED, tidx, k]).generate_state(1, dtype=np.uint32)[0])
            mi = np.sort(np.random.default_rng(seed).choice(C, size=k, replace=False)); ob = np.setdiff1d(np.arange(C), mi)
            A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5),
                 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
            for n, Am in A.items():
                x = Xt[i].copy(); x[mi] = Am @ Xt[i, ob]; err[n].append(np.abs(x[mi] - Xt[i, mi]))
                c0 = cov.transform(sosfiltfilt(SOS, x[None], axis=-1))[0]; Cv[n][i] = c0
                E = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi])
                c1 = c0.copy(); c1[np.ix_(mi, mi)] += E @ Sb[np.ix_(idx, idx)] @ E.T; Cv[n + '+cc'][i] = c1
        r_k = {}
        for n in names:
            p = ts_lr.predict(Cv[n])
            r_k[n] = {'chg': float((p != p_full).mean()), 'bacc': float(balanced_accuracy_score(yt, p))}
            if n in err:
                r_k[n]['mae'] = float(np.mean(err[n]))
        r_s[f'k{k}'] = r_k
    res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
    print(f'S{s:03d} done ({time.time()-t0:.0f}s)', flush=True)

S_ = [str(s) for s in subs]
print('\nCHECK 1: clean balanced accuracy, ours %.4f, published %.4f, max |diff| per participant %.4f' % (
    np.mean([res[s]['acc_full'] for s in S_]), np.mean([pub_clean[int(s)] for s in S_]), max(abs(res[s]['acc_full'] - pub_clean[int(s)]) for s in S_)))
for k in KS:
    p = pub[('spherical_spline', SEV[k])]
    for m in ('mae', 'chg', 'bacc'):
        a = np.array([res[s][f'k{k}']['spline'][m] for s in S_]); b = np.array([p[int(s)][m] for s in S_])
        print(f'CHECK 2: spline k={k} {m}: ours {a.mean():.4f}, published {b.mean():.4f}, max |diff| {np.abs(a-b).max():.4f}')
for k in KS:
    print(f'\nk = {k} lost channels, {len(S_)} participants (prediction change mean / median %, balanced accuracy %, MAE uV)')
    rows = {n: {m: np.array([res[s][f'k{k}'][n].get(m, np.nan) for s in S_]) for m in ('chg', 'bacc', 'mae')} for n in names}
    for mdl in ('saits', 'ddpm_hdc', 'mcfm_hdc', 'zuna_1_1'):
        rows['published ' + mdl] = {m: np.array([pub[(mdl, SEV[k])][int(s)][m] for s in S_]) for m in ('chg', 'bacc', 'mae')}
    ours = rows['cal+cc']['chg']
    for n, v in rows.items():
        line = f'  {n:20s} change {100*v["chg"].mean():5.1f} / {100*np.median(v["chg"]):5.1f}   bal.acc {100*v["bacc"].mean():5.1f}   MAE {v["mae"].mean():6.2f}'
        if n != 'cal+cc':
            d = v['chg'] - ours
            line += f'   cal+cc lower for {int((d > 0).sum())}, higher for {int((d < 0).sum())}; Wilcoxon p {wilcoxon(v["chg"], ours).pvalue:.2g}'
        print(line)
    d = rows['spline']['mae'] - rows['cal']['mae']
    print(f'  MAE: cal lower than spline for {int((d > 0).sum())} of {len(S_)}')
print('\nclean balanced accuracy %.1f' % (100 * np.mean([res[s]['acc_full'] for s in S_])))
