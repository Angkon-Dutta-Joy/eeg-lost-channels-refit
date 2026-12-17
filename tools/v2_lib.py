"""Protocol v2 (docs/PROTOCOL_v2.md): data, masks, scoring and the simple reference methods.
Methods get the raw runs with NaN at the missing entries and return filled runs. Filtering happens only in score()."""
import os, sys, json
import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
from gapfill.recording import impute_window  # noqa: E402  (time-point-wise conditional Gaussian fill, tested code)

DATA = os.path.join(ROOT, 'data', 'eegmmidb_raw')
FS, C, BLOCK, MARGIN, SEED = 160, 64, 800, 160, 2026
RUNS = [f'R{r:02d}' for r in range(1, 15)]
BANDS = {'1-45': (1.0, 45.0), '4-45': (4.0, 45.0)}
SOS = {b: butter(4, f, btype='bandpass', fs=FS, output='sos') for b, f in BANDS.items()}
GROUPS = json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))

CASES = {}
for _sec, _g in ((0.1, 16), (0.2, 32), (0.6, 96), (2.0, 320)):
    for _k in (1, 4, 16, 64):
        CASES[f'gap{_sec}s_ch{_k}'] = {'type': 'gap', 'len': _g, 'k': _k}
CASES['legacy0.6s_p0.7'] = {'type': 'legacy', 'len': 96, 'p': 0.7}
for _k in (1, 4, 16):
    CASES[f'never_ch{_k}'] = {'type': 'never', 'k': _k}
    CASES[f'lost_ch{_k}'] = {'type': 'lost', 'k': _k}
CASE_ID = {n: i for i, n in enumerate(CASES)}


def load(s):
    z = np.load(os.path.join(DATA, f'S{int(s):03d}.npz'))
    return [z[r].astype(np.float64) for r in RUNS]


def masks(s, case, lengths):
    """List of bool arrays (C, n), True = missing. One event per 5-s block; seeds depend on participant and case."""
    sp = CASES[case]; rng = np.random.default_rng([SEED, int(s), CASE_ID[case]]); out = []
    whole = rng.choice(C, size=sp['k'], replace=False) if sp['type'] in ('never', 'lost') else None
    for ri, n in enumerate(lengths):
        m = np.zeros((C, n), bool)
        if sp['type'] == 'never' or (sp['type'] == 'lost' and ri >= 2):
            m[whole] = True
        elif sp['type'] in ('gap', 'legacy'):
            G = sp['len']
            for b in range(n // BLOCK):
                if sp['type'] == 'gap':
                    st = b * BLOCK + int(rng.integers(MARGIN, BLOCK - G - MARGIN + 1))
                    m[rng.choice(C, size=sp['k'], replace=False), st:st + G] = True
                else:
                    hit = np.where(rng.random(C) < sp['p'])[0]
                    for ch, st in zip(hit, rng.integers(MARGIN, BLOCK - G - MARGIN + 1, size=len(hit))):
                        m[ch, b * BLOCK + int(st):b * BLOCK + int(st) + G] = True
        out.append(m)
    return out


def hide(runs, miss):
    return [np.where(m, np.nan, x) for x, m in zip(runs, miss)]


def filt_truth(runs):
    return {b: [sosfiltfilt(SOS[b], x, axis=-1) for x in runs] for b in BANDS}


def score(filled, miss, ftruth):
    """Normalised error per band on the missing entries: SSE / sum of squared truth, after the same filter on both."""
    out = {}
    for b in BANDS:
        sse = sst = 0.0
        for f, m, t in zip(filled, miss, ftruth[b]):
            if not m.any():
                continue
            assert np.isfinite(f).all()
            d = sosfiltfilt(SOS[b], f, axis=-1)[m] - t[m]
            sse += float(d @ d); sst += float(t[m] @ t[m])
        out[b] = sse / sst
    return out


# ---------------------------------------------------------------- reference methods (observed entries only)
def run_means(obs):
    """Per run and channel: mean of the observed samples (0 if the channel has none in that run)."""
    out = []
    for x in obs:
        cnt = (~np.isnan(x)).sum(1)
        out.append(np.where(cnt > 0, np.nansum(x, 1) / np.maximum(cnt, 1), 0.0))
    return out


def fill_mean(obs):
    return [np.where(np.isnan(x), mu[:, None], x) for x, mu in zip(obs, run_means(obs))]


def fill_linear(obs):
    """Per channel: straight line across each gap (channel mean if the channel has no samples in the run)."""
    out = []
    for x, mu in zip(obs, run_means(obs)):
        y = x.copy(); t = np.arange(x.shape[1])
        for ch in np.where(np.isnan(x).any(1))[0]:
            ok = ~np.isnan(x[ch])
            y[ch] = np.interp(t, t[ok], x[ch, ok]) if ok.any() else mu[ch]
        out.append(y)
    return out


def recording_cov(obs):
    """Run means and the channel covariance of the whole recording from jointly observed samples (PSD-projected).
    A channel that was never observed gets zero rows, so it is filled with its mean."""
    mus = run_means(obs); S = np.zeros((C, C)); N = np.zeros((C, C))
    for x, mu in zip(obs, mus):
        O = ~np.isnan(x); Y = np.where(O, x - mu[:, None], 0.0); Of = O.astype(np.float64)
        S += Y @ Y.T; N += Of @ Of.T
    S = S / np.maximum(N, 1); S = (S + S.T) / 2
    w, V = np.linalg.eigh(S)
    return mus, (V * np.clip(w, 0, None)) @ V.T


def fill_cov(obs, lam, stats=None):
    """Channel-on-channels fill from the covariance of the person's own recording (the published STAR idea)."""
    mus, S = stats or recording_cov(obs); out = []
    for x, mu in zip(obs, mus):
        m = (~np.isnan(x)).astype(np.float32)
        if m.all():
            out.append(x); continue
        y = impute_window(np.nan_to_num(x - mu[:, None]), m, np.zeros(C), S, lam).astype(np.float64) + mu[:, None]
        out.append(np.where(np.isnan(x), y, x))
    return out
