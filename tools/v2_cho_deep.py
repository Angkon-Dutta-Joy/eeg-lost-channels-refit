"""Deep decoder on Cho 2017 (docs/SETTINGS_CHO_DEEP.md, frozen before the run). EEGNet-8,2 and training exactly as in
tools/v2_confirm.py (Adam 1e-3, batch 64, 80 epochs, max-norm, dropout 0.25; 'chdrop' = 0/8/16 random channels zeroed
per training trial). Two folds over participants (odd / even number): the networks that score a participant were
trained on the other fold only. Scoring: the participant's test part (last 40% of each class), fills from the
calibration part (first 60%), whole-session loss as in tools/v2_cho.py (same masks).

Usage: python -P tools/v2_cho_deep.py train [seconds]   (resumes from a per-epoch checkpoint)
       python -P tools/v2_cho_deep.py deep [seconds]    (resumes per participant)
       python -P tools/v2_cho_deep.py report
Writes results/v2_cho/deep.json."""
import os, sys, json, time
import numpy as np
import torch, torch.nn as nn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); MD = os.path.join(CACHE, 'models'); OUT = os.path.join(ROOT, 'results', 'v2_cho')
SUBJ = list(range(1, 53)); KS, LAM, SEED, C, T, DRAWS, KINDS, EPOCHS = (8, 16), 1e-2, 20261217, 64, 384, 10, ('random', 'cluster'), 80
mode = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time(); torch.set_num_threads(4)
fold_of = lambda s: s % 2                                       # a participant is scored by the networks of its own fold number, trained on the other fold


class EEGNet(nn.Module):                                        # identical to tools/v2_confirm.py except the window length T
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


def load(s):
    return dict(np.load(os.path.join(CACHE, f'cho_S{s:02d}.npz')))


def sd_of(d):
    return d['Xc'].std(axis=(0, 2)).astype(np.float32)[:, None]


if mode == 'train':
    for f in (0, 1):
        todo = [m for m in ('plain', 'chdrop') if not os.path.exists(os.path.join(MD, f'cho_{m}_f{f}.pt'))]
        if not todo:
            continue
        tr = [s for s in SUBJ if fold_of(s) != f]; n = sum(len(load(s)['yc']) + len(load(s)['yt']) for s in tr)
        Xtr = np.empty((n, C, T), np.float32); ytr = np.empty(n, np.int64); a = 0
        for s in tr:
            d = load(s); X = np.concatenate([d['Xc'], d['Xt']]) / sd_of(d); Xtr[a:a + len(X)] = X; ytr[a:a + len(X)] = np.concatenate([d['yc'], d['yt']]); a += len(X)
        Xtr, ytr = torch.from_numpy(Xtr), torch.from_numpy(ytr)
        for m in todo:
            mp, cp = os.path.join(MD, f'cho_{m}_f{f}.pt'), os.path.join(MD, f'cho_{m}_f{f}.ckpt')
            torch.manual_seed(7000 + f); g = np.random.default_rng(7000 + f)
            net = EEGNet(); opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = nn.CrossEntropyLoss(); ep0 = 0
            if os.path.exists(cp):
                ck = torch.load(cp, weights_only=False); net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); ep0 = ck['ep']
                g.bit_generator.state = ck['np']; torch.set_rng_state(ck['torch'])
            for ep in range(ep0, EPOCHS):
                if time.time() - t0 > BUDGET:
                    print(f'fold {f} {m}: stopped at epoch {ep} of {EPOCHS}'); sys.exit()
                net.train(); perm = g.permutation(len(ytr))
                for b in range(0, len(perm), 64):
                    idx = perm[b:b + 64]; xb = Xtr[idx].clone()
                    if m == 'chdrop':
                        for j in range(len(idx)):
                            k = int(g.choice([0, 8, 16]))
                            if k:
                                xb[j, g.choice(C, size=k, replace=False)] = 0.0
                    opt.zero_grad(); lossf(net(xb), ytr[idx]).backward(); opt.step(); net.clip()
                torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'ep': ep + 1, 'np': g.bit_generator.state, 'torch': torch.get_rng_state()}, cp)
            torch.save(net.state_dict(), mp); os.remove(cp); print(f'trained fold {f} {m} ({time.time()-t0:.0f}s)', flush=True)
    print('all four networks trained'); sys.exit()

from mne.channels.interpolation import _make_interpolation_matrix
from sklearn.metrics import balanced_accuracy_score

if mode == 'deep':
    FILLS = ['zero', 'spline', 'cal', 'spline+res', 'cal+res']; nets = {}
    for f in (0, 1):
        for m in ('plain', 'chdrop'):
            n_ = EEGNet(); n_.load_state_dict(torch.load(os.path.join(MD, f'cho_{m}_f{f}.pt'))); nets[(m, f)] = n_.eval()

    def predict(net, X):
        with torch.no_grad():
            return net(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).argmax(1).numpy()

    out_p = os.path.join(OUT, 'deep.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for s in SUBJ:
        if str(s) in res:
            continue
        if time.time() - t0 > BUDGET:
            break
        d = load(s); sd = sd_of(d); Xt, Xc, S, pos, yt = d['Xt'].astype(np.float64), d['Xc'].astype(np.float64), d['S'], d['pos'], d['yt']
        Rm = S + LAM * np.trace(S) / C * np.eye(C); my = {m: nets[(m, fold_of(s))] for m in ('plain', 'chdrop')}
        p_full = {m: predict(net, Xt / sd) for m, net in my.items()}
        r_s = {'acc_full': {m: float(balanced_accuracy_score(yt, p_full[m])) for m in my}}
        for kind in KINDS:
            r_s[kind] = {m: {} for m in my}
            for k in KS:
                acc = {m: {n: {'chg': [], 'bacc': []} for n in FILLS} for m in my}
                for dr in range(DRAWS):
                    g = np.random.default_rng([SEED, s, k, dr, KINDS.index(kind)])          # same masks as tools/v2_cho.py
                    mi = g.choice(C, size=k, replace=False) if kind == 'random' else np.argsort(np.linalg.norm(pos - pos[int(g.integers(C))], axis=1))[:k]
                    mi = np.sort(mi); ob = np.setdiff1d(np.arange(C), mi); c = g.integers(len(Xc), size=len(Xt))
                    F = {n: Xt.copy() for n in FILLS}; F['zero'][:, mi] = 0.0
                    A = {'spline': _make_interpolation_matrix(pos[ob], pos[mi], alpha=1e-5), 'cal': np.linalg.solve(Rm[np.ix_(ob, ob)], Rm[np.ix_(ob, mi)]).T}
                    for n, Am in A.items():
                        F[n][:, mi] = np.einsum('mo,not->nmt', Am, Xt[:, ob])
                        F[n + '+res'][:, mi] = F[n][:, mi] + (Xc[c][:, mi] - np.einsum('mo,not->nmt', Am, Xc[c][:, ob]))
                    for m, net in my.items():
                        for n in FILLS:
                            p = predict(net, F[n] / sd)
                            acc[m][n]['chg'].append(float((p != p_full[m]).mean())); acc[m][n]['bacc'].append(float(balanced_accuracy_score(yt, p)))
                for m in acc:
                    r_s[kind][m][f'k{k}'] = {n: {q: float(np.mean(v)) for q, v in a.items()} for n, a in acc[m].items()}
        res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1)
        print(f'S{s:02d} done ({time.time()-t0:.0f}s)', flush=True)
    print(f'{len(res)} of 52 participants saved'); sys.exit()

if mode == 'report':
    from scipy.stats import wilcoxon

    def cmp(a, b):
        a, b = np.array(a), np.array(b)
        p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
        return f'{100*a.mean():5.1f} vs {100*b.mean():5.1f}  ({100*(1-a.mean()/b.mean()):+.0f}% rel.; lower for {int((a<b).sum())}, higher for {int((a>b).sum())} of {len(a)}; p {p:.2g})'

    r = json.load(open(os.path.join(OUT, 'deep.json'))); S_ = list(r)
    print(f'CHO 2017, EEGNET (two folds over participants), channels lost for the whole test part, {len(S_)} participants; clean bal.acc plain {100*np.mean([r[s]["acc_full"]["plain"] for s in S_]):.1f}, chdrop {100*np.mean([r[s]["acc_full"]["chdrop"] for s in S_]):.1f}')
    for kind in KINDS:
        for k in ('k8', 'k16'):
            g = lambda m, n, q='chg': [r[s][kind][m][k][n][q] for s in S_]
            for m in ('plain', 'chdrop'):
                print(f' {kind} {k} {m:6s}: ' + '  '.join(f'{n} {100*np.mean(g(m, n)):.1f} ({100*np.mean(g(m, n, "bacc")):.1f})' for n in r[S_[0]][kind][m][k]))
                print(f'   {"C1" if m == "plain" else "secondary"} cal vs spline  ', cmp(g(m, 'cal'), g(m, 'spline')))
            print('   bal.acc plain: cal vs spline  ', cmp(g('plain', 'cal', 'bacc'), g('plain', 'spline', 'bacc')))
            print('   plain + cal vs chdrop + spline', cmp(g('plain', 'cal'), g('chdrop', 'spline')))
