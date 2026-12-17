"""Protocol v2 data: PhysioNet EEGMMIDB 1.0.0 (ODC-By 1.0) with NO processing that mixes channels or time points.

  python -P tools/prep_eegmmidb_raw.py <extracted_root> <out_dir>

Why: an earlier preparation subtracted the average of all
32 channels and band-pass filtered before gaps were cut. The average makes a missing channel partly recoverable by
arithmetic; the filter spreads the values inside a gap into the samples around it. Here nothing of that kind is done:
  * all 64 channels, as recorded (native reference), native 160 Hz, microvolts, float32;
  * no filter, no resampling, no re-referencing, no mean removal, no clipping;
  * first 60 s of runs R01-R02 and first 120 s of runs R03-R14 (same time span as the earlier preparation).
Filtering is applied only when scoring, to the filled signal and to the truth alike.
Exclusion rule (data properties only, same as before): a participant is excluded if any of the 14 runs is missing, not
sampled at 160 Hz, lacks a channel, or is shorter than the span above.
Writes <out_dir>/S###.npz (R01..R14, each (64, n) float32) and <out_dir>/manifest.json.
"""
import json
import os
import re
import sys

import numpy as np

FS = 160
RUNS = [f'R{r:02d}' for r in range(1, 15)]
SPAN = {r: (60 if r in ('R01', 'R02') else 120) * FS for r in RUNS}
N_CH = 64


def norm_name(ch):
    return ch.strip().strip('.').upper()


def find_edfs(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            m = re.fullmatch(r'S(\d{3})(R\d{2})\.edf', f)
            if m:
                out.setdefault(int(m.group(1)), {})[m.group(2)] = os.path.join(dp, f)
    return out


def main(root, out):
    import mne
    os.makedirs(out, exist_ok=True)
    edfs = find_edfs(root)
    man = {'source': 'PhysioNet EEGMMIDB 1.0.0 (ODC-By 1.0)', 'fs': FS, 'unit': 'microvolt', 'reference': 'as recorded',
           'processing': 'none (no filter, resampling, re-referencing, mean removal or clipping)',
           'span_samples': SPAN, 'channels': None, 'n_found': len(edfs), 'included': [], 'excluded': {}, 'flat': {}}
    for s in sorted(edfs):
        runs = edfs[s]; arr, reasons, flat = {}, [], {}
        if sorted(runs) != RUNS:
            reasons.append(f'runs present {sorted(runs)}')
        for r in RUNS:
            if r not in runs:
                continue
            raw = mne.io.read_raw_edf(runs[r], preload=True, verbose='ERROR')
            names = [norm_name(c) for c in raw.ch_names]
            if man['channels'] is None and len(names) == N_CH:
                man['channels'] = names
            if float(raw.info['sfreq']) != FS or names != man['channels']:
                reasons.append(f"{r}: sfreq {raw.info['sfreq']}, {len(names)} channels, same order {names == man['channels']}")
                continue
            if raw.n_times < SPAN[r]:
                reasons.append(f'{r}: {raw.n_times} samples < {SPAN[r]}')
                continue
            x = (raw.get_data()[:, :SPAN[r]] * 1e6).astype(np.float32)
            n_flat = int((np.abs(np.diff(x, axis=1)).max(axis=0) == 0).sum())   # time steps where no channel changes
            if n_flat:
                flat[r] = n_flat
            arr[r] = x
        if reasons:
            man['excluded'][s] = reasons
            print(f'S{s:03d} EXCLUDED: {reasons}', flush=True)
            continue
        assert all(arr[r].shape == (N_CH, SPAN[r]) and np.isfinite(arr[r]).all() for r in RUNS)
        np.savez(os.path.join(out, f'S{s:03d}.npz'), **arr)
        man['included'].append(s)
        if flat:
            man['flat'][s] = flat
        print(f'S{s:03d} ok  flat steps {flat}', flush=True)
    json.dump(man, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
    print(f"included {len(man['included'])} / {len(edfs)}; excluded {sorted(man['excluded'])}; with flat steps {sorted(man['flat'])}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
