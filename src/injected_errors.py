"""Injected clock errors"""

import numpy as np
from sklearn.preprocessing import StandardScaler


def inject(X, y, seed, n=3000, nt=1500, S=36, rate=1 / 150, noise=0.1, sizes=(1, 1, 2, 3, 5), quiet=0):
    """log with injected clock errors (missing and repeated readings and an initial offset); the last `quiet` entries have a constant offset. Returns the sensors, the log, the offsets, and the sensors and the target of the following period"""
    rng = np.random.default_rng(seed)
    s0 = int(rng.integers(S + 50, len(y) - n - nt - 2 * S - 100))
    s = int(rng.integers(-12, 13))
    off = np.empty(n, int)
    for j in range(n):
        if rng.random() < rate and j < n - quiet:
            k = int(rng.choice(sizes)) * rng.choice([-1, 1])
            if abs(s + k) <= S - 6:
                s += k
        off[j] = s
    tt = s0 + np.arange(n)
    seg = y[s0 - S : s0 + n + S]
    m = seg.mean()
    sd = seg.std() + 1e-9
    ylog = (y[tt + off] - m) / sd + noise * rng.standard_normal(n)
    sc = StandardScaler().fit(X[s0 - S : s0 + n + S])
    f = lambda Z: np.clip(sc.transform(Z), -8, 8)
    te = np.arange(s0 + n + S, s0 + n + S + nt)
    return f(X[s0 - S : s0 + n + S]), ylog, off, f(X[te]), (y[te] - m) / sd
