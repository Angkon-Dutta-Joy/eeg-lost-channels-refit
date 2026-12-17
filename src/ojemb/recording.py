"""Recording-context baseline: conditional-Gaussian (kriging) imputation from the channel covariance of the same
recording, using observed samples only.

For a subject, every non-overlapping 5-s window of every trial carries a mask: the frozen evaluation masks for the
evaluation windows, and seeded masks of the same condition for all other windows. Missing entries are never read.
Covariance per channel pair from the time points where both channels are observed (pairwise), negative eigenvalues
set to zero; scope = same trial, all trials of the participant, or a blend; ridge lambda * trace/C.
Imputation per time point: x_m = mu_m + S_mo (S_oo + lam I)^-1 (x_o - mu_o), grouped by missing-channel pattern.
"""
import numpy as np

from .masks import gap_masks_np, condition_masks_np


def other_window_mask(spec, s, tr, st, cond_id, C, L, base_seed):
    rng = np.random.default_rng([base_seed, 977, int(s), int(tr), int(st), int(cond_id)])
    if spec.get('type') in ('gap', 'channels'):
        return condition_masks_np(rng, 1, C, L, spec)[0]
    return gap_masks_np(rng, 1, C, L, spec)[0]


def subject_observations(eeg, target_rows, target_masks, spec, cond_id, win, base_seed):
    """eeg: (trials, C, T) normalised data of one subject. target_rows: (n, 3) rows (s, tr, st) on the stride-`win`
    grid with their masks. Returns X (trials, C, n_win*win) with NaN at every missing entry."""
    n_tr, C, T = eeg.shape
    starts = np.arange(0, T - win + 1, win)
    tmask = {(int(tr), int(st)): m for (_, tr, st), m in zip(target_rows, target_masks)}
    s = int(target_rows[0][0]) if len(target_rows) else -1
    X = np.empty((n_tr, C, len(starts) * win))
    for tr in range(n_tr):
        for k, st in enumerate(starts):
            m = tmask.get((tr, int(st)))
            if m is None:
                m = other_window_mask(spec, s, tr, st, cond_id, C, win, base_seed)
            seg = eeg[tr, :, st:st + win].astype(np.float64)
            X[tr, :, k * win:(k + 1) * win] = np.where(m > 0, seg, np.nan)
    return X


def _pairwise_cov(Xs):
    """Xs: (C, n) with NaN = missing. Pairwise-observed mean and covariance (PSD-projected)."""
    O = ~np.isnan(Xs)
    cnt = O.sum(1)
    mu = np.where(cnt > 0, np.nansum(Xs, 1) / np.maximum(cnt, 1), 0.0)
    Y = np.where(O, Xs - mu[:, None], 0.0)
    N = O.astype(np.float64) @ O.T.astype(np.float64)
    S = (Y @ Y.T) / np.maximum(N, 1)
    S = (S + S.T) / 2
    w, V = np.linalg.eigh(S)
    return mu, (V * np.clip(w, 0, None)) @ V.T


def scope_stats(X):
    """X: (trials, C, n) of one subject -> per-trial and participant-level (mu, S)."""
    per_trial = [_pairwise_cov(X[tr]) for tr in range(X.shape[0])]
    part = _pairwise_cov(np.concatenate(list(X), axis=1))
    return per_trial, part


def impute_window(x, m, mu, S, lam):
    """x: (C, L) window (only observed entries are read), m: (C, L) mask (1 = observed)."""
    C = x.shape[0]
    out = np.where(m > 0, x, 0.0).astype(np.float64)
    R = S + lam * np.trace(S) / C * np.eye(C)
    pats, inv = np.unique((m == 0).T, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    for p_i, miss in enumerate(pats):
        if not miss.any():
            continue
        cols = np.where(inv == p_i)[0]
        mi, ob = np.where(miss)[0], np.where(~miss)[0]
        if len(ob) == 0:
            out[np.ix_(mi, cols)] = mu[mi][:, None]
            continue
        W = np.linalg.solve(R[np.ix_(ob, ob)], R[np.ix_(ob, mi)]).T          # (|mi|, |ob|)
        xo = np.where(m[np.ix_(ob, cols)] > 0, x[np.ix_(ob, cols)], 0.0)
        out[np.ix_(mi, cols)] = mu[mi][:, None] + W @ (xo - mu[ob][:, None])
    return out.astype(np.float32)


def impute_subject(eeg, rows, masks, spec, cond_id, gamma, lam, win=640, base_seed=2026, stats=None):
    """Impute all `rows` (windows of ONE subject) with their `masks`. gamma = weight of the participant-level
    statistics (0 = same trial only, 1 = all trials of the participant)."""
    if stats is None:
        X = subject_observations(eeg, rows, masks, spec, cond_id, win, base_seed)
        stats = scope_stats(X)
    per_trial, (mu_p, S_p) = stats
    out = np.empty((len(rows),) + masks.shape[1:], dtype=np.float32)
    for i, ((_, tr, st), m) in enumerate(zip(rows, masks)):
        mu_t, S_t = per_trial[int(tr)]
        mu = gamma * mu_p + (1 - gamma) * mu_t
        S = gamma * S_p + (1 - gamma) * S_t
        x = eeg[int(tr), :, int(st):int(st) + win]
        out[i] = impute_window(x, m, mu, S, lam)
    return out, stats
