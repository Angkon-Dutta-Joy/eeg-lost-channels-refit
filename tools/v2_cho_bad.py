"""Reads the bad-trial lists that the Cho 2017 files carry (field bad_trial_indices) and writes them to
results/v2_cho/bad_trials.json, which tools/v2_cho_sens.py uses. Run from the repository root.
Usage: python -P tools/v2_cho_bad.py <seconds>   (resumes per participant)"""
import scipy.io as sio, numpy as np, json, os, sys, time
out='results/v2_cho/bad_trials.json'; res=json.load(open(out)) if os.path.exists(out) else {}; t0=time.time()
for s in range(1,53):
    if str(s) in res: continue
    if time.time()-t0>float(sys.argv[1]): break
    m=sio.loadmat(f'data/cho2017/raw/s{s:02d}.mat',squeeze_me=True,struct_as_record=False)['eeg']; b=m.bad_trial_indices
    r={'n':int(m.n_imagery_trials)}
    for f in b._fieldnames:
        v=getattr(b,f); r[f]=[np.atleast_1d(x).astype(int).tolist() for x in v]
    res[str(s)]=r; json.dump(res,open(out,'w'))
    if s==1: print(b._fieldnames, r)
print(len(res),'of 52')
