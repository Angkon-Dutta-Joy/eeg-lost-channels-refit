"""Protocol v2, section 3: fix the development and test groups once. Usage: python -P tools/make_groups_v2.py"""
import json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
man = json.load(open(os.path.join(ROOT, 'data', 'eegmmidb_raw', 'manifest.json')))
inc = sorted(int(s) for s in man['included'])
pilot = [23, 29, 31, 32, 35, 43, 44, 60, 73, 89, 96]
assert all(p in inc for p in pilot)
rest = [s for s in inc if s not in pilot]
extra = sorted(int(s) for s in np.random.default_rng(2026).choice(rest, size=13, replace=False))
dev = sorted(pilot + extra); test = [s for s in inc if s not in dev]
out = {'rule': 'docs/PROTOCOL_v2.md section 3', 'included': inc, 'excluded': man['excluded'], 'pilot': pilot,
       'development': dev, 'test': test}
p = os.path.join(ROOT, 'results', 'protocol_v2_groups.json')
assert not os.path.exists(p), 'groups are fixed once; do not overwrite'
json.dump(out, open(p, 'w'), indent=1)
print(len(inc), 'included;', len(dev), 'development;', len(test), 'test')
print('development', dev)
