"""Calibration-based selection of good performers and a refit reference (docs/SETTINGS_CALSEL.md, frozen before the run).
Usage: python -P tools/v2_calsel.py eegmmidb|cho [seconds]   (resumes per participant)
Writes results/v2_calsel/eegmmidb.json, cho.json: per participant and decoder cv_acc, acc_full, boot_chg, boot_bacc."""
import os, sys, json, time
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.linalg import eigh
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CACHE = os.path.join(ROOT, 'data', 'v2_cache'); OUT = os.path.join(ROOT, 'results', 'v2_calsel'); os.makedirs(OUT, exist_ok=True)
FS, NF, CVSEED, BSEED, DRAWS = 128.0, 3, 20261219, 20261220, 10
SETS = {'eegmmidb': (json.load(open(os.path.join(ROOT, 'results', 'protocol_v2_groups.json')))['test'], 'test_S{:03d}.npz'), 'cho': (list(range(1, 53)), 'cho_S{:02d}.npz')}
mode = sys.argv[1]; BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()
SUBJ, pat = SETS[mode]; SOS = butter(4, [8.0, 30.0], btype='bandpass', fs=FS, output='sos'); cov = Covariances(estimator='oas')


class TS:                                                      # as tools/v2_persist.py
    def fit(self, Cc, y):
        self.m = make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816)).fit(Cc, y); return self

    def predict(self, Cv):
        return self.m.predict(Cv)


class CSPLDA:                                                  # as tools/v2_csp.py
    def fit(self, Cc, y):
        C0, C1 = Cc[y == 0].mean(0), Cc[y == 1].mean(0); _, V = eigh(C0, C0 + C1)
        self.W = np.concatenate([V[:, :NF], V[:, -NF:]], axis=1).T
        self.lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(self.feat(Cc), y); return self

    def feat(self, Cv):
        return np.log(np.einsum('fi,nij,fj->nf', self.W, Cv, self.W))

    def predict(self, Cv):
        return self.lda.predict(self.feat(Cv))


out_p = os.path.join(OUT, mode + '.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for s in SUBJ:
    if str(s) in res:
        continue
    if time.time() - t0 > BUDGET:
        break
    d = dict(np.load(os.path.join(CACHE, pat.format(s)))); yc, yt = d['yc'], d['yt']
    Cc = cov.transform(sosfiltfilt(SOS, d['Xc'].astype(np.float64), axis=-1)); Ct = cov.transform(sosfiltfilt(SOS, d['Xt'].astype(np.float64), axis=-1))
    r_s = {}
    for name, K in (('ts', TS), ('csp', CSPLDA)):
        cv = [balanced_accuracy_score(yc[te], K().fit(Cc[tr], yc[tr]).predict(Cc[te])) for tr, te in StratifiedKFold(5, shuffle=True, random_state=CVSEED).split(Cc, yc)]
        p_full = K().fit(Cc, yc).predict(Ct); chg, bacc = [], []
        for dr in range(DRAWS):
            g = np.random.default_rng([BSEED, s, dr]); idx = np.concatenate([g.choice(np.flatnonzero(yc == c), size=int((yc == c).sum()), replace=True) for c in (0, 1)])
            p = K().fit(Cc[idx], yc[idx]).predict(Ct); chg.append(float((p != p_full).mean())); bacc.append(float(balanced_accuracy_score(yt, p)))
        r_s[name] = {'cv_acc': float(np.mean(cv)), 'acc_full': float(balanced_accuracy_score(yt, p_full)), 'boot_chg': float(np.mean(chg)), 'boot_bacc': float(np.mean(bacc))}
    res[str(s)] = r_s; json.dump(res, open(out_p, 'w'), indent=1); print(f'S{s:03d} {r_s["ts"]["cv_acc"]:.2f} {r_s["csp"]["cv_acc"]:.2f} ({time.time()-t0:.0f}s)', flush=True)
print(f'{len(res)} of {len(SUBJ)} participants saved')
