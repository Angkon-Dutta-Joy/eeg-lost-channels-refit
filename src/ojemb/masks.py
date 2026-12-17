"""Masking protocol. Convention: M = 1 observed, M = 0 missing.

Primary (original) protocol, for each window and each channel independently:
    with probability p = 0.7 one contiguous gap of G = floor(0.35 * (400 - 180)) = 77 samples
    starts at s ~ U{180, ..., 323}; otherwise the channel is fully observed.
Expected missing fraction of all channel-time entries = p * G / L = 0.7 * 77 / 640 = 8.42 %.
Temporal fraction of a masked channel = 77 / 640 = 12.03 %.
"""
import numpy as np
import torch


def expected_missing_fraction(m, L=640):
    return m['p_channel'] * m['gap'] / L


def gap_masks_np(rng, B, C, L, m):
    sel = rng.random((B, C)) < m['p_channel']
    start = rng.integers(m['lo'], m['hi'] - m['gap'] + 1, size=(B, C))
    t = np.arange(L)
    miss = sel[..., None] & (t >= start[..., None]) & (t < start[..., None] + m['gap'])
    return (~miss).astype(np.float32)


def gap_masks_torch(B, C, L, m, device, generator=None):
    sel = torch.rand(B, C, device=device, generator=generator) < m['p_channel']
    start = torch.randint(m['lo'], m['hi'] - m['gap'] + 1, (B, C), device=device, generator=generator)
    t = torch.arange(L, device=device)
    miss = sel[..., None] & (t >= start[..., None]) & (t < start[..., None] + m['gap'])
    return (~miss).float()


def channel_dropout_masks_np(rng, B, C, L, k):
    """Secondary (optional) condition: k whole channels missing."""
    M = np.ones((B, C, L), dtype=np.float32)
    for b in range(B):
        M[b, rng.choice(C, size=k, replace=False)] = 0
    return M


def describe(M):
    miss = M == 0
    return {
        'missing_fraction_entries': float(miss.mean()),
        'fraction_channels_affected': float(miss.any(-1).mean()),
        'fraction_timepoints_any_missing': float(miss.any(1).mean()),
        'mean_gap_samples_per_masked_channel': float(miss.sum(-1)[miss.any(-1)].mean()) if miss.any() else 0.0,
    }


def condition_masks_np(rng, B, C, L, spec):
    if spec.get('type', 'gap') == 'gap':
        return gap_masks_np(rng, B, C, L, spec)
    if spec['type'] == 'channels':
        return channel_dropout_masks_np(rng, B, C, L, spec['k'])
    raise ValueError(spec)


def missing_region(M):
    """[first, last+1) time index containing every missing entry of a mask set."""
    t = np.where((M == 0).any(axis=(0, 1)))[0]
    return (int(t.min()), int(t.max()) + 1) if t.size else (0, M.shape[-1])
