"""Time of one tangent-space refit (filter + OAS covariances + fit) on the calibration trials,
for both loss levels of each data set. First participant of each data set, 7 repeats.
Run: python -P tools/v2_timing.py"""
import os, time, warnings
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mk = lambda: make_pipeline(TangentSpace(metric='riemann'), LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=20260816))
out = ['Tangent-space refit time on the analysis laptop (CPU, 7 repeats; median and maximum in seconds)']
for name, f, fs, kx, ky, drops in (('EEGMMIDB', 'test_S001.npz', 128., 'Xc', 'yc', (8, 16)), ('Cho 2017', 'cho_S01.npz', 128., 'Xc', 'yc', (8, 16)), ('BCI IV 2a', 'bci2a_S1.npz', 250., 'XT', 'yT', (3, 6))):
    d = np.load(os.path.join(ROOT, 'data', 'v2_cache', f)); X = d[kx].astype(float); y = d[ky]
    sos = butter(4, [8, 30], btype='bandpass', fs=fs, output='sos')
    for k in drops:
        ts = []
        for i in range(8):
            t0 = time.perf_counter(); B = sosfiltfilt(sos, X[:, k:], axis=-1); mk().fit(Covariances(estimator='oas').transform(B), y); ts.append(time.perf_counter() - t0)
        ts = ts[1:]
        out.append(f'{name}: {X.shape[0]} trials, {X.shape[1]-k} channels: median {np.median(ts):.2f}, max {max(ts):.2f}')
print('\n'.join(out)); open(os.path.join(ROOT, 'results', 'v2_timing.txt'), 'w').write('\n'.join(out) + '\n')
