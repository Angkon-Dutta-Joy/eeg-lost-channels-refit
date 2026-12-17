"""Single confirmatory run on the 80 test participants (docs/SETTINGS_CONFIRM.md, frozen before this run).
All methods and settings as in tools/v2_lostcal_dev2.py, tools/v2_dropfit.py and tools/v2_deep.py; nothing is tuned here.
Masks: default_rng([20261215, participant, k, draw, trial]), k = 8 and 16 of 64 channels, per test trial (run 12).

Usage: python -P tools/v2_confirm.py cache <EEGMMIDB extracted root>   (writes data/v2_cache/test_S###.npz)
       python -P tools/v2_confirm.py riem     covariance decoder fitted per person on runs 4 and 8
       python -P tools/v2_confirm.py train    EEGNet on all 24 development participants (2 seeds x plain / chdrop)
       python -P tools/v2_confirm.py deep     EEGNet scored on the test participants
       python -P tools/v2_confirm.py report
Writes results/v2_test/riem.json, deep.json."""
import os, sys, json, glob, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); os.makedirs(CACHE, exist_ok=True); OUT = os.path.join(ROOT, 'results', 'v2_test'); os.makedirs(OUT, exist_ok=True)
G = json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json'))); DEV, TEST = G['development'], G['test']
FS, WIN, KS, LAM, SEED, C, T = 128.0, 4.0, (8, 16), 1e-2, 20261215, 64, 512
mode = sys.argv[1]


def lost(s, k, d, i):
    g = np.random.default_rng([SEED, s, k, d, i]); mi = np.sort(g.choice(C, size=k, replace=False))
    return mi, np.setdiff1d(np.arange(C), mi), g


def load(s, grp='test'):
    return dict(np.load(os.path.join(CACHE, f'{grp}_S{s:03d}.npz')))


if mode == 'cache':
    import mne
    from mne.datasets import eegbci
    root = sys.argv[2]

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

    for s in TEST:
        p = os.path.join(CACHE, f'test_S{s:03d}.npz')
        if os.path.exists(p):
            continue
        raws = {r: prep(s, r) for r in (4, 8, 12)}
        mont = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']
        (X4, y4), (X8, y8), (X12, y12) = (epochs(raws[r]) for r in (4, 8, 12))
        Yc = [raws[r].get_data() * 1e6 for r in (4, 8)]; Yc = [y - y.mean(1, keepdims=True) for y in Yc]
        S = sum(y @ y.T for y in Yc) / sum(y.shape[1] for y in Yc)
        np.savez(p, Xc=np.concatenate([X4, X8]), yc=np.concatenate([y4, y8]), Xt=X12, yt=y12, S=S, pos=np.array([mont[c] for c in raws[12].ch_names]))
        print(f'S{s:03d} cal {len(y4)+len(y8)} test {len(y12)}', flush=True)
    sys.exit()

from mne.channels.interpolation import _make_interpolation_matrix
from sklearn.metrics import balanced_accuracy_score

if mode == 'riem':
    from scipy.signal import butter, sosfiltfilt
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos'); DRAWS = 5
    names = ['spline', 'cal', 'spline+cc', 'cal+cc', 'dropfit']
    out_p = os.path.join(OUT, 'riem.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}; t0 = time.time()
    for s in TEST:
        if str(s) in res:
            continue
        d = load(s); Xc, yc, Xt, yt, S, pos = d['Xc'].astype(np.float64), d['yc'], d['Xt'].astype(np.float64), d['yt'], d['S'], d['pos']
        Rm = S + LAM * np.trace(S) / C * np.eye(C)
        Bc, Bt = sosfiltfilt(SOS, Xc, axis=-1), sosfiltfilt(SOS, Xt, axis=-1); Sb = np.einsum('nit,njt->ij', Bc, Bc) / (Bc.shape[0] * Bc.shape[2])
        cov = Covariances(estimator='oas'); mk = lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
        ts_lr = mk().fit(cov.transform(Bc), yc); p_full = ts_lr.predict(cov.transform(Bt))
        r_s = {'acc_full': float(balanced_accuracy_score(yt, p_full)), 'n_test': int(len(yt))}
        for k in KS:
            acc = {n: {'chg': [], 'bacc': []} for n in names}; err = {'spline': [], 'cal': []}
            for dr in range(DRAWS):
                Cv = {n: np.empty((len(Xt), C, C)) for n in names[:4]}; pd_ = np.empty(len(yt), int)
                for i in range(len(Xt)):
                    mi, ob, _ = lost(s, k, dr, i)
                    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
                    for n, Am in A.items():
                        x = Xt[i].copy(); x[mi] = Am @ Xt[i, ob]; err[n].append(float(np.abs(x[mi] - Xt[i, mi]).mean()))
                        c0 = cov.transform(sosfiltfilt(SOS, x[None], axis=-1))[0]; Cv[n][i] = c0
                        E = np.concatenate([-Am, np.eye(k)], axis=1); idx = np.concatenate([ob, mi])
                        c1 = c0.copy(); c1[np.ix_(mi, mi)] += E @ Sb[np.ix_(idx, idx)] @ E.T; Cv[n + '+cc'][i] = c1
                    pd_[i] = mk().fit(cov.transform(Bc[:, ob]), yc).predict(cov.transform(Bt[i:i + 1, ob]))[0]
                for n in names:
                    p = pd_ if n == 'dropfit' else ts_lr.predict(Cv[n])
                    acc[n]['chg'].append(float((p != p_full).mean())); acc[n]['bacc'].append(float(balanced_accuracy_score(yt, p)))
            r_s[f'k{k}'] = {n: {q: float(np.mean(v)) for q, v in a.items()} for n, a in acc.items()}
            for n in err:
                r_s[f'k{k}'][n]['mae'] = float(np.mean(err[n]))
        res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
        print(f'S{s:03d} k8 ' + ' '.join(f'{100*r_s["k8"][n]["chg"]:.0f}' for n in names) + f' ({time.time()-t0:.0f}s)', flush=True)
    sys.exit()

if mode in ('train', 'deep'):
    import torch, torch.nn as nn
    torch.set_num_threads(4); EPOCHS, SEEDS, DRAWS = 80, 2, 3
    MD = os.path.join(CACHE, 'models'); os.makedirs(MD, exist_ok=True)

    class EEGNet(nn.Module):                                    # identical to tools/v2_deep.py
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

    def sd_of(d):
        return d['Xc'].std(axis=(0, 2)).astype(np.float32)[:, None]

if mode == 'train':
    Xs, ys = [], []
    for s in DEV:
        d = load(s, 'dev'); Xs.append(np.concatenate([d['Xc'], d['Xt']]) / sd_of(d)); ys.append(np.concatenate([d['yc'], d['yt']]))
    Xtr = torch.from_numpy(np.concatenate(Xs).astype(np.float32)); ytr = torch.from_numpy(np.concatenate(ys).astype(np.int64)); t0 = time.time()
    for seed in range(SEEDS):
        for m in ('plain', 'chdrop'):
            mp = os.path.join(MD, f'confirm_{m}_{seed}.pt')
            if os.path.exists(mp) or (len(sys.argv) > 3 and (m, str(seed)) != (sys.argv[2], sys.argv[3])):      # optional: one model per call (run control only)
                continue
            torch.manual_seed(5000 + seed); g = np.random.default_rng(5000 + seed)
            net = EEGNet(); opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = nn.CrossEntropyLoss()
            for ep in range(EPOCHS):
                net.train(); perm = g.permutation(len(ytr))
                for b in range(0, len(perm), 64):
                    idx = perm[b:b + 64]; xb = Xtr[idx].clone()
                    if m == 'chdrop':
                        for j in range(len(idx)):
                            k = int(g.choice([0, 8, 16]))
                            if k:
                                xb[j, g.choice(C, size=k, replace=False)] = 0.0
                    opt.zero_grad(); lossf(net(xb), ytr[idx]).backward(); opt.step(); net.clip()
            torch.save(net.state_dict(), mp); print(f'trained {m} seed {seed} ({time.time()-t0:.0f}s)', flush=True)
    sys.exit()

if mode == 'deep':
    FILLS = ['zero', 'spline', 'cal', 'spline+res', 'cal+res']
    nets = {}
    for seed in range(SEEDS):
        for m in ('plain', 'chdrop'):
            n_ = EEGNet(); n_.load_state_dict(torch.load(os.path.join(MD, f'confirm_{m}_{seed}.pt'))); nets[(m, seed)] = n_.eval()

    def predict(net, X):
        with torch.no_grad():
            return net(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).argmax(1).numpy()

    out_p = os.path.join(OUT, 'deep.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}; t0 = time.time()
    for s in TEST:
        if str(s) in res:
            continue
        d = load(s); sd = sd_of(d); Xt, Xc, S, pos, yt = d['Xt'].astype(np.float64), d['Xc'].astype(np.float64), d['S'], d['pos'], d['yt']
        Rm = S + LAM * np.trace(S) / C * np.eye(C)
        p_full = {key: predict(net, Xt / sd) for key, net in nets.items()}
        r_s = {m: {'acc_full': float(np.mean([balanced_accuracy_score(yt, p_full[(m, sd_)]) for sd_ in range(SEEDS)]))} for m in ('plain', 'chdrop')}
        for k in KS:
            acc = {m: {n: {'chg': [], 'bacc': []} for n in FILLS} for m in ('plain', 'chdrop')}
            for dr in range(DRAWS):
                F = {n: Xt.copy() for n in FILLS}
                for i in range(len(Xt)):
                    mi, ob, g = lost(s, k, dr, i); c = int(g.integers(len(Xc)))
                    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
                    F['zero'][i, mi] = 0.0
                    for n, Am in A.items():
                        F[n][i, mi] = Am @ Xt[i, ob]; F[n + '+res'][i, mi] = F[n][i, mi] + (Xc[c, mi] - Am @ Xc[c, ob])
                for (m, seed), net in nets.items():
                    for n in FILLS:
                        p = predict(net, F[n] / sd)
                        acc[m][n]['chg'].append(float((p != p_full[(m, seed)]).mean())); acc[m][n]['bacc'].append(float(balanced_accuracy_score(yt, p)))
            for m in acc:
                r_s[m][f'k{k}'] = {n: {q: float(np.mean(v)) for q, v in a.items()} for n, a in acc[m].items()}
        res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
        print(f'S{s:03d} plain k8 spline {100*r_s["plain"]["k8"]["spline"]["chg"]:.1f} cal {100*r_s["plain"]["k8"]["cal"]["chg"]:.1f} ({time.time()-t0:.0f}s)', flush=True)
    sys.exit()

if mode == 'report':
    from scipy.stats import wilcoxon
    ref30 = {2, 8, 9, 10, 13, 16, 21, 27, 30, 32, 36, 40, 41, 44, 45, 51, 53, 55, 59, 69, 72, 75, 85, 94, 97, 98, 100, 101, 105, 107}

    def cmp(a, b):
        a, b = np.array(a), np.array(b)
        p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
        return f'{100*a.mean():5.1f} vs {100*b.mean():5.1f}  ({100*(1-a.mean()/b.mean()):+.0f}% rel.; lower for {int((a<b).sum())}, higher for {int((a>b).sum())} of {len(a)}; p {p:.2g})'

    rp, dp = os.path.join(OUT, 'riem.json'), os.path.join(OUT, 'deep.json')
    if os.path.exists(rp):
        r = json.load(open(rp)); S_ = list(r); new = [s for s in S_ if int(s) not in ref30]
        print(f'COVARIANCE DECODER, {len(S_)} test participants ({len(new)} never used before); clean bal.acc {100*np.mean([r[s]["acc_full"] for s in S_]):.1f}')
        for k in ('k8', 'k16'):
            print(f' {k}: prediction change mean % (bal.acc %): ' + '  '.join(f'{n} {100*np.mean([r[s][k][n]["chg"] for s in S_]):.1f} ({100*np.mean([r[s][k][n]["bacc"] for s in S_]):.1f})' for n in r[S_[0]][k]))
            g = lambda n, q='chg', SS=S_: [r[s][k][n][q] for s in SS]
            print('   C2 cal+cc vs spline      ', cmp(g('cal+cc'), g('spline')))
            print('   C2, never-used only      ', cmp(g('cal+cc', SS=new), g('spline', SS=new)))
            print('   dropfit vs cal+cc        ', cmp(g('dropfit'), g('cal+cc')))
            a, b = np.array(g('cal', 'mae')), np.array(g('spline', 'mae'))
            print(f'   C3 MAE cal {a.mean():.2f} vs spline {b.mean():.2f} uV; lower for {int((a<b).sum())} of {len(a)}; p {wilcoxon(a, b).pvalue:.2g}')
    if os.path.exists(dp):
        r = json.load(open(dp)); S_ = list(r)
        print(f'\nEEGNET (trained on the 24 development participants), {len(S_)} test participants; clean bal.acc plain {100*np.mean([r[s]["plain"]["acc_full"] for s in S_]):.1f}, chdrop {100*np.mean([r[s]["chdrop"]["acc_full"] for s in S_]):.1f}')
        for k in ('k8', 'k16'):
            for m in ('plain', 'chdrop'):
                print(f' {k} {m:6s}: ' + '  '.join(f'{n} {100*np.mean([r[s][m][k][n]["chg"] for s in S_]):.1f} ({100*np.mean([r[s][m][k][n]["bacc"] for s in S_]):.1f})' for n in r[S_[0]][m][k]))
                print(f'   {"C1" if m == "plain" else "secondary"} cal vs spline  ', cmp([r[s][m][k]['cal']['chg'] for s in S_], [r[s][m][k]['spline']['chg'] for s in S_]))
