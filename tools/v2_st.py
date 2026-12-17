"""Protocol v2: space-time fill of gaps from the person's own recording (development version).

For a gap [a, b) in a set M of channels, with O = the channels observed during the whole interval [a-K, b+K):
  1. spatial part:  y_M(t) ~ W y_O(t), W from the channel covariance of the recording (ridge lam);
  2. residual r(t) = y_M(t) - W y_O(t) is observed just before and after the gap. Its autocovariance follows from the
     lagged covariance of the recording, gamma(l) = e' C(l) e with e = (1 on the channel, -W on O), i.e. for exactly
     the channels that are available inside the gap. r is interpolated across the gap (conditional Gaussian, nugget eps).
Channels missing for a whole run get the spatial fill only. Only observed entries are read.
"""
import numpy as np
import v2_lib as V


def lag_cov(obs, mus, lmax, diag_only=False):
    """C(l)[i, j] = mean of y_i(t) y_j(t+l) over pairs observed in the same run, l = 0..lmax. (lmax+1, C, C) or (lmax+1, C)."""
    C = V.C
    S = np.zeros((lmax + 1, C) if diag_only else (lmax + 1, C, C)); N = np.zeros_like(S)
    for x, mu in zip(obs, mus):
        O = ~np.isnan(x); Y = np.where(O, x - mu[:, None], 0.0).astype(np.float32); Of = O.astype(np.float32); n = x.shape[1]
        full = bool(O.all())
        for l in range(lmax + 1):
            if diag_only:
                S[l] += np.einsum('ij,ij->i', Y[:, :n - l], Y[:, l:]); N[l] += n - l if full else np.einsum('ij,ij->i', Of[:, :n - l], Of[:, l:])
            else:
                S[l] += Y[:, :n - l] @ Y[:, l:].T; N[l] += n - l if full else Of[:, :n - l] @ Of[:, l:].T
    return S / np.maximum(N, 1)


def segments(nan_row):
    d = np.diff(np.concatenate([[0], nan_row.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def fill_st(obs, lam, eps, K, stats=None, Cl=None):
    mus, S = stats or V.recording_cov(obs)
    base = V.fill_cov(obs, lam, (mus, S)); out = []
    R = S + lam * np.trace(S) / V.C * np.eye(V.C)
    gmax = max((b - a for x in obs for ch in np.where(np.isnan(x).any(1))[0] for a, b in segments(np.isnan(x[ch])) if b - a < x.shape[1]), default=0)
    if gmax == 0:
        return base
    all_ch = all(np.isnan(x).all(0).any() or not np.isnan(x).any() for x in obs) and \
        all((np.isnan(x).any(0) == np.isnan(x).all(0)).all() for x in obs)          # every gap hits all channels
    if Cl is None:
        Cl = lag_cov(obs, mus, gmax + 2 * K, diag_only=all_ch)
    for x, mu, bs in zip(obs, mus, base):
        y = x - mu[:, None]; nan = np.isnan(x); n = x.shape[1]; f = bs.copy()
        groups = {}
        for ch in np.where(nan.any(1))[0]:
            for a, b in segments(nan[ch]):
                if b - a < n:
                    groups.setdefault((a, b), []).append(ch)
        for (a, b), M in groups.items():
            lo, hi = max(a - K, 0), min(b + K, n)
            ctx = np.concatenate([np.arange(lo, a), np.arange(b, hi)])
            ctx = ctx[~nan[np.ix_(M, ctx)].any(0)]                                   # context where the gap channels are observed
            if len(ctx) < 8:
                continue
            g = np.arange(a, b); M = np.array(M)
            O = np.where(~nan[:, lo:hi].any(1))[0]
            if len(O):
                W = np.linalg.solve(R[np.ix_(O, O)], R[np.ix_(O, M)]).T               # (|M|, |O|)
                r = y[np.ix_(M, ctx)] - W @ y[np.ix_(O, ctx)]
                spat = W @ y[np.ix_(O, g)]
                sup = np.concatenate([M, O]); E = np.concatenate([np.eye(len(M)), -W], axis=1)     # (|M|, |sup|)
                Cs = Cl[:, sup][:, :, sup]                                             # (L, |sup|, |sup|)
                gam = np.einsum('ki,lij,kj->kl', E, Cs, E, optimize=True)             # (|M|, L)
            else:
                r = y[np.ix_(M, ctx)]; spat = np.zeros((len(M), len(g)))
                gam = (Cl[:, M].T if Cl.ndim == 2 else Cl[:, M, M].T)                 # (|M|, L)
            dcc = np.abs(ctx[:, None] - ctx[None, :]); dgc = np.abs(g[:, None] - ctx[None, :])
            for i, ch in enumerate(M):
                A = gam[i][dcc] + eps * gam[i, 0] * np.eye(len(ctx))
                f[ch, a:b] = mu[ch] + spat[i] + gam[i][dgc] @ np.linalg.solve(A, r[i])
        out.append(f)
    return out
