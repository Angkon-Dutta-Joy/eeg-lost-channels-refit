"""Channels lost for the whole test session (docs/SETTINGS_PERSIST.md, frozen before this run).
Same methods, settings and trained networks as tools/v2_confirm.py; only the loss pattern differs:
one set of k = 8 or 16 lost channels per participant and draw, kept for every test trial (run 12).
  random   : k channels drawn at random
  cluster  : one random channel and its k-1 nearest electrodes
Masks: default_rng([20261216, participant, k, draw, kind]) with kind 0 = random, 1 = cluster. 10 draws each.

Usage: python -P tools/v2_persist.py riem | deep | report      (riem and deep resume per participant)
Writes results/v2_test/persist_riem.json, persist_deep.json."""
import os, sys, json, time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_test')
TEST = json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['test']
FS, KS, LAM, SEED, C, T, DRAWS, KINDS = 128.0, (8, 16), 1e-2, 20261216, 64, 512, 10, ('random', 'cluster')
mode = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9      # optional time budget in seconds (run control only)


def lost(s, k, d, kind, pos):
    g = np.random.default_rng([SEED, s, k, d, KINDS.index(kind)])
    if kind == 'random':
        mi = g.choice(C, size=k, replace=False)
    else:
        mi = np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
    mi = np.sort(mi)
    return mi, np.setdiff1d(np.arange(C), mi), g


def load(s):
    return dict(np.load(os.path.join(CACHE, f'test_S{s:03d}.npz')))


from mne.channels.interpolation import _make_interpolation_matrix
from sklearn.metrics import balanced_accuracy_score


def mats(Rm, pos, ob, mi):
    return {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}


if mode == 'riem':
    from scipy.signal import butter, sosfiltfilt
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos')
    names = ['spline', 'cal', 'spline+cc', 'cal+cc', 'dropfit']
    out_p = os.path.join(OUT, 'persist_riem.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}; t0 = time.time()
    for s in TEST:
        if str(s) in res:
            continue
        if time.time() - t0 > BUDGET:
            break
        d = load(s); Xc, yc, Xt, yt, S, pos = d['Xc'].astype(np.float64), d['yc'], d['Xt'].astype(np.float64), d['yt'], d['S'], d['pos']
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
                    mi, ob, _ = lost(s, k, dr, kind, pos); P = {}
                    for n, Am in mats(Rm, pos, ob, mi).items():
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
        print(f'S{s:03d} done ({time.time()-t0:.0f}s)', flush=True)
    print(f'{len(res)} of {len(TEST)} participants saved'); sys.exit()

if mode == 'deep':
    import torch, torch.nn as nn
    torch.set_num_threads(4); SEEDS = 2; MD = os.path.join(CACHE, 'models')

    class EEGNet(nn.Module):                                    # identical to tools/v2_confirm.py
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

    FILLS = ['zero', 'spline', 'cal', 'spline+res', 'cal+res']; nets = {}
    for seed in range(SEEDS):
        for m in ('plain', 'chdrop'):
            n_ = EEGNet(); n_.load_state_dict(torch.load(os.path.join(MD, f'confirm_{m}_{seed}.pt'))); nets[(m, seed)] = n_.eval()

    def predict(net, X):
        with torch.no_grad():
            return net(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).argmax(1).numpy()

    out_p = os.path.join(OUT, 'persist_deep.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}; t0 = time.time()
    for s in TEST:
        if str(s) in res:
            continue
        if time.time() - t0 > BUDGET:
            break
        d = load(s); sd = d['Xc'].std(axis=(0, 2)).astype(np.float32)[:, None]
        Xt, Xc, S, pos, yt = d['Xt'].astype(np.float64), d['Xc'].astype(np.float64), d['S'], d['pos'], d['yt']
        Rm = S + LAM * np.trace(S) / C * np.eye(C)
        p_full = {key: predict(net, Xt / sd) for key, net in nets.items()}
        r_s = {'acc_full': {m: float(np.mean([balanced_accuracy_score(yt, p_full[(m, q)]) for q in range(SEEDS)])) for m in ('plain', 'chdrop')}}
        for kind in KINDS:
            r_s[kind] = {m: {} for m in ('plain', 'chdrop')}
            for k in KS:
                acc = {m: {n: {'chg': [], 'bacc': []} for n in FILLS} for m in ('plain', 'chdrop')}
                for dr in range(DRAWS):
                    mi, ob, g = lost(s, k, dr, kind, pos); c = g.integers(len(Xc), size=len(Xt))
                    F = {n: Xt.copy() for n in FILLS}; F['zero'][:, mi] = 0.0
                    for n, Am in mats(Rm, pos, ob, mi).items():
                        F[n][:, mi] = np.einsum('mo,not->nmt', Am, Xt[:, ob])
                        F[n + '+res'][:, mi] = F[n][:, mi] + (Xc[c][:, mi] - np.einsum('mo,not->nmt', Am, Xc[c][:, ob]))
                    for (m, seed), net in nets.items():
                        for n in FILLS:
                            p = predict(net, F[n] / sd)
                            acc[m][n]['chg'].append(float((p != p_full[(m, seed)]).mean())); acc[m][n]['bacc'].append(float(balanced_accuracy_score(yt, p)))
                for m in acc:
                    r_s[kind][m][f'k{k}'] = {n: {q: float(np.mean(v)) for q, v in a.items()} for n, a in acc[m].items()}
        res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
        print(f'S{s:03d} done ({time.time()-t0:.0f}s)', flush=True)
    print(f'{len(res)} of {len(TEST)} participants saved'); sys.exit()

if mode == 'report':
    from scipy.stats import wilcoxon

    def cmp(a, b):
        a, b = np.array(a), np.array(b)
        p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
        return f'{100*a.mean():5.1f} vs {100*b.mean():5.1f}  ({100*(1-a.mean()/b.mean()):+.0f}% rel.; lower for {int((a<b).sum())}, higher for {int((a>b).sum())} of {len(a)}; p {p:.2g})'

    rp, dp = os.path.join(OUT, 'persist_riem.json'), os.path.join(OUT, 'persist_deep.json')
    if os.path.exists(rp):
        r = json.load(open(rp)); S_ = list(r)
        print(f'COVARIANCE DECODER, channels lost for the whole session, {len(S_)} test participants; clean bal.acc {100*np.mean([r[s]["acc_full"] for s in S_]):.1f}')
        for kind in KINDS:
            for k in ('k8', 'k16'):
                g = lambda n, q='chg': [r[s][kind][k][n][q] for s in S_]
                print(f' {kind} {k}: prediction change mean % (bal.acc %): ' + '  '.join(f'{n} {100*np.mean(g(n)):.1f} ({100*np.mean(g(n, "bacc")):.1f})' for n in r[S_[0]][kind][k]))
                print('   C2 cal+cc vs spline      ', cmp(g('cal+cc'), g('spline')))
                print('   dropfit vs cal+cc        ', cmp(g('dropfit'), g('cal+cc')))
                print('   bal.acc dropfit vs cal+cc', cmp(g('dropfit', 'bacc'), g('cal+cc', 'bacc')))
                a, b = np.array(g('cal', 'mae')), np.array(g('spline', 'mae'))
                print(f'   C3 MAE cal {a.mean():.2f} vs spline {b.mean():.2f} uV; lower for {int((a<b).sum())} of {len(a)}; p {wilcoxon(a, b).pvalue:.2g}')
    if os.path.exists(dp):
        r = json.load(open(dp)); S_ = list(r)
        print(f'\nEEGNET, channels lost for the whole session, {len(S_)} test participants; clean bal.acc plain {100*np.mean([r[s]["acc_full"]["plain"] for s in S_]):.1f}, chdrop {100*np.mean([r[s]["acc_full"]["chdrop"] for s in S_]):.1f}')
        for kind in KINDS:
            for k in ('k8', 'k16'):
                g = lambda m, n, q='chg': [r[s][kind][m][k][n][q] for s in S_]
                for m in ('plain', 'chdrop'):
                    print(f' {kind} {k} {m:6s}: ' + '  '.join(f'{n} {100*np.mean(g(m, n)):.1f} ({100*np.mean(g(m, n, "bacc")):.1f})' for n in r[S_[0]][kind][m][k]))
                    print(f'   {"C1" if m == "plain" else "secondary"} cal vs spline  ', cmp(g(m, 'cal'), g(m, 'spline')))
                print('   plain + cal vs chdrop + spline', cmp(g('plain', 'cal'), g('chdrop', 'spline')))
