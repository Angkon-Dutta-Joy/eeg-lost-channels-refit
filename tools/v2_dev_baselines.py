"""Protocol v2, DEVELOPMENT participants only: reference methods on every case.
Usage: python -P tools/v2_dev_baselines.py <n_participants> [case substring]
Writes results/v2_dev/baselines.json (per participant and case; rerun adds missing entries)."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_lib as V

n_part = int(sys.argv[1]); sub = sys.argv[2] if len(sys.argv) > 2 else ''
LAMS = [1e-4, 1e-3, 1e-2, 1e-1]
out_p = os.path.join(V.ROOT, 'results', 'v2_dev', 'baselines.json'); os.makedirs(os.path.dirname(out_p), exist_ok=True)
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
t0 = time.time()
for s in V.GROUPS['development'][:n_part]:
    runs = V.load(s); ft = V.filt_truth(runs); lengths = [x.shape[1] for x in runs]
    for case in V.CASES:
        key = f'{s}|{case}'
        if sub not in case or key in res:
            continue
        miss = V.masks(s, case, lengths); obs = V.hide(runs, miss)
        r = {'missing_fraction': float(sum(m.sum() for m in miss) / sum(m.size for m in miss)),
             'mean': V.score(V.fill_mean(obs), miss, ft)}
        if V.CASES[case]['type'] in ('gap', 'legacy'):
            r['linear'] = V.score(V.fill_linear(obs), miss, ft)
        stats = V.recording_cov(obs)
        for lam in LAMS:
            r[f'cov_lam{lam}'] = V.score(V.fill_cov(obs, lam, stats), miss, ft)
        res[key] = r
        print(f'{key}: ' + '  '.join(f'{k} {v["1-45"]:.3f}' for k, v in r.items() if isinstance(v, dict)) + f'  ({time.time()-t0:.0f}s)', flush=True)
        json.dump(res, open(out_p, 'w'), indent=1)
print('done', f'{time.time()-t0:.0f}s')
