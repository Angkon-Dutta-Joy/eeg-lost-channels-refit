"""Deep-decoder test. DEVELOPMENT participants only.

Question: for a decoder that cannot be refitted for each set of lost channels, does the signal-level version of our
method keep predictions better than spline?

Decoder: EEGNet-8,2 (Lawhern et al. 2018) trained across participants; 4 folds over the 24 development participants
(18 train, 6 held out); training data = runs 4, 8, 12 of the training participants; test = run 12 of the held-out
participants; their runs 4 and 8 are the calibration recording (used only for scaling, the fill weights and the
residuals, never for training). Input 64 channels x 512 samples (1-40 Hz, 128 Hz), each channel divided by its
standard deviation over the person's calibration epochs. Two trainings per fold and seed:
  plain   no augmentation
  chdrop  channel-dropout augmentation: each training trial has 0, 8 or 16 random channels set to zero
          (the standard deep-learning answer to missing channels; the strong baseline here)
Fills of the 8 or 16 lost channels of a test trial (only its observed channels are read):
  zero | spline | cal (weights A from the calibration covariance, ridge 0.01) |
  spline+res, cal+res: fill plus the fill's residual on one random calibration epoch of the same person,
                       e = x_m(cal epoch) - A x_o(cal epoch); restores the variance in the signal itself.
Scored against the same network's prediction with all channels: prediction-change rate, balanced accuracy.

RULE, written before any run (commit precedes results):
  The journal claim is supported only if, at BOTH 8 and 16 lost channels,
  (1) plain network: cal+res has at least 20% lower prediction change than spline (relative, mean over participants), and
  (2) cal+res on the plain network is not higher in prediction change than zero fill on the chdrop network.
  Otherwise the paper is the short mechanism paper. No setting is changed after seeing results; everything is reported.

Usage: python -P tools/v2_deep.py cache <EEGMMIDB extracted root>     (once; writes data/v2_cache/dev_S###.npz)
       python -P tools/v2_deep.py run [seeds] [epochs]                 (writes results/v2_dev/deep.json)"""
import os, sys, json, glob, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache')
DEV = json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['development']
FS, WIN, KS, LAM, DRAWS, SEED = 128.0, 4.0, (8, 16), 1e-2, 3, 20261214

if sys.argv[1] == 'cache':
    import mne
    from mne.datasets import eegbci
    root = sys.argv[2]; os.makedirs(CACHE, exist_ok=True)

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
        return (X - X.mean(-1, keepdims=True)).astype(np.float32), ep.events[:, 2] - 1

    for s in DEV:
        raws = {r: prep(s, r) for r in (4, 8, 12)}
        ch = raws[12].ch_names
        mont = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']
        (X4, y4), (X8, y8), (X12, y12) = (epochs(raws[r]) for r in (4, 8, 12))
        Yc = [raws[r].get_data() * 1e6 for r in (4, 8)]; Yc = [y - y.mean(1, keepdims=True) for y in Yc]
        S = sum(y @ y.T for y in Yc) / sum(y.shape[1] for y in Yc)
        np.savez(os.path.join(CACHE, f'dev_S{s:03d}.npz'), Xc=np.concatenate([X4, X8]), yc=np.concatenate([y4, y8]), Xt=X12, yt=y12,
                 S=S, pos=np.array([mont[c] for c in ch]))
        print(f'S{s:03d} cal {len(y4)+len(y8)} test {len(y12)}', flush=True)
    sys.exit()

import torch, torch.nn as nn
from mne.channels.interpolation import _make_interpolation_matrix
from sklearn.metrics import balanced_accuracy_score
torch.set_num_threads(4)
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 80
C, T = 64, 512
D = {s: dict(np.load(os.path.join(CACHE, f'dev_S{s:03d}.npz'))) for s in DEV}
for s, d in D.items():
    d['sd'] = d['Xc'].std(axis=(0, 2)).astype(np.float32)[:, None]            # per-channel scale from the calibration epochs


class EEGNet(nn.Module):
    def __init__(self, F1=8, Dm=2, F2=16, p=0.25):
        super().__init__()
        self.t = nn.Sequential(nn.Conv2d(1, F1, (1, 64), padding='same', bias=False), nn.BatchNorm2d(F1))
        self.sp = nn.Conv2d(F1, F1 * Dm, (C, 1), groups=F1, bias=False)
        self.b1 = nn.Sequential(nn.BatchNorm2d(F1 * Dm), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(p))
        self.b2 = nn.Sequential(nn.Conv2d(F1 * Dm, F1 * Dm, (1, 16), padding='same', groups=F1 * Dm, bias=False), nn.Conv2d(F1 * Dm, F2, 1, bias=False),
                                nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(p))
        self.fc = nn.Linear(F2 * (T // 32), 2)

    def forward(self, x):
        return self.fc(self.b2(self.b1(self.sp(self.t(x[:, None])))).flatten(1))

    def clip(self):
        with torch.no_grad():
            self.sp.weight.copy_(torch.renorm(self.sp.weight, 2, 0, 1.0)); self.fc.weight.copy_(torch.renorm(self.fc.weight, 2, 0, 0.25))


def train(Xtr, ytr, seed, chdrop):
    torch.manual_seed(seed); g = np.random.default_rng(seed)
    net = EEGNet(); opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = nn.CrossEntropyLoss()
    Xtr = torch.from_numpy(Xtr); ytr = torch.from_numpy(ytr.astype(np.int64))
    for ep in range(EPOCHS):
        net.train(); perm = g.permutation(len(ytr))
        for b in range(0, len(perm), 64):
            idx = perm[b:b + 64]; xb = Xtr[idx].clone()
            if chdrop:
                for j in range(len(idx)):
                    k = int(g.choice([0, 8, 16]))
                    if k:
                        xb[j, g.choice(C, size=k, replace=False)] = 0.0
            opt.zero_grad(); lossf(net(xb), ytr[idx]).backward(); opt.step(); net.clip()
    return net.eval()


def predict(net, X):
    with torch.no_grad():
        return net(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).argmax(1).numpy()


FILLS = ['zero', 'spline', 'cal', 'spline+res', 'cal+res']
out_p = os.path.join(ROOT, 'results', 'v2_dev', 'deep.json')
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
t0 = time.time()
for fold in range(4):
    test = [s for i, s in enumerate(DEV) if i % 4 == fold]; tr = [s for s in DEV if s not in test]
    if all(str(s) in res for s in test):
        continue
    Xtr = np.concatenate([np.concatenate([D[s]['Xc'], D[s]['Xt']]) / D[s]['sd'] for s in tr]).astype(np.float32)
    ytr = np.concatenate([np.concatenate([D[s]['yc'], D[s]['yt']]) for s in tr])
    # filled test sets, built once per fold (independent of the network)
    filled = {}
    for s in test:
        d = D[s]; Xt, Xc, S, pos = d['Xt'].astype(np.float64), d['Xc'].astype(np.float64), d['S'], d['pos']
        Rm = S + LAM * np.trace(S) / C * np.eye(C)
        for k in KS:
            for dr in range(DRAWS):
                F = {n: Xt.copy() for n in FILLS}
                for i in range(len(Xt)):
                    g = np.random.default_rng([SEED, s, k, dr, i])
                    mi = np.sort(g.choice(C, size=k, replace=False)); ob = np.setdiff1d(np.arange(C), mi); c = int(g.integers(len(Xc)))
                    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
                    F['zero'][i, mi] = 0.0
                    for n, Am in A.items():
                        F[n][i, mi] = Am @ Xt[i, ob]
                        F[n + '+res'][i, mi] = F[n][i, mi] + (Xc[c, mi] - Am @ Xc[c, ob])
                for n in FILLS:
                    filled[(s, k, dr, n)] = (F[n] / d['sd']).astype(np.float32)
    acc = {s: {m: {'acc_full': [], **{f'k{k}': {n: {'chg': [], 'bacc': []} for n in FILLS} for k in KS}} for m in ('plain', 'chdrop')} for s in test}
    part_p = os.path.join(ROOT, 'results', 'v2_dev', f'deep_partial_fold{fold}.json'); done = []      # checkpoint only; no setting changes
    if os.path.exists(part_p):
        pj = json.load(open(part_p)); done = [tuple(x) for x in pj['done']]; acc = {int(s): v for s, v in pj['acc'].items()}
    for seed in range(SEEDS):
        for m in ('plain', 'chdrop'):
            if (seed, m) in done:
                continue
            net = train(Xtr, ytr, 1000 * fold + seed, m == 'chdrop')
            for s in test:
                d = D[s]; p_full = predict(net, d['Xt'] / d['sd']); a = acc[s][m]
                a['acc_full'].append(float(balanced_accuracy_score(d['yt'], p_full)))
                for k in KS:
                    for n in FILLS:
                        ps = [predict(net, filled[(s, k, dr, n)]) for dr in range(DRAWS)]
                        a[f'k{k}'][n]['chg'].append(float(np.mean([(p != p_full).mean() for p in ps])))
                        a[f'k{k}'][n]['bacc'].append(float(np.mean([balanced_accuracy_score(d['yt'], p) for p in ps])))
            done.append((seed, m)); json.dump({'done': done, 'acc': acc}, open(part_p, 'w'))
            print(f'fold {fold} seed {seed} {m}: clean bal.acc {100*np.mean([acc[s][m]["acc_full"][-1] for s in test]):.1f} ({time.time()-t0:.0f}s)', flush=True)
    for s in test:
        res[str(s)] = {m: {'acc_full': float(np.mean(a['acc_full'])), **{f'k{k}': {n: {q: float(np.mean(v)) for q, v in a[f'k{k}'][n].items()} for n in FILLS} for k in KS}}
                       for m, a in acc[s].items()}
    json.dump(res, open(out_p, 'w'), indent=1)

S_ = [str(s) for s in DEV]
print(f'\n{len(S_)} participants, {SEEDS} seeds, {EPOCHS} epochs; clean bal.acc plain {100*np.mean([res[s]["plain"]["acc_full"] for s in S_]):.1f}, chdrop {100*np.mean([res[s]["chdrop"]["acc_full"] for s in S_]):.1f}')
for k in KS:
    print(f'k = {k}: prediction change mean % (balanced accuracy %)')
    for m in ('plain', 'chdrop'):
        print(f'  {m:7s} ' + '  '.join(f'{n} {100*np.mean([res[s][m][f"k{k}"][n]["chg"] for s in S_]):.1f} ({100*np.mean([res[s][m][f"k{k}"][n]["bacc"] for s in S_]):.1f})' for n in FILLS))
    sp = np.mean([res[s]['plain'][f'k{k}']['spline']['chg'] for s in S_]); cr = np.mean([res[s]['plain'][f'k{k}']['cal+res']['chg'] for s in S_])
    zd = np.mean([res[s]['chdrop'][f'k{k}']['zero']['chg'] for s in S_])
    print(f'  RULE k={k}: (1) cal+res vs spline, plain: {100*(1-cr/sp):.1f}% lower -> {"pass" if cr <= 0.8*sp else "FAIL"};  (2) cal+res plain {100*cr:.1f} vs chdrop zero {100*zd:.1f} -> {"pass" if cr <= zd else "FAIL"}')
