"""Demo: dating of a synthetic log with injected clock errors (about 10 s on one processor core)

python demo.py
"""

import os, sys, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossdate import crossdate
from injected_errors import inject

S, A = 36, 30  # search range of the offsets and number of entries of the anchor

# four related sensors with correct times, and a target that depends on two of them
rng = np.random.default_rng(1)
n = 6000
X = np.zeros((n, 4))
for t in range(1, n):
    X[t] = 0.6 * X[t - 1] + rng.standard_normal(4)
y = np.tanh(X[:, 0]) + 0.5 * X[:, 1] + 0.2 * rng.standard_normal(n)

# a log of 3,000 entries with injected clock errors; the last 30 entries form the anchor
sensors, log, true_offset, _, _ = inject(X, y, seed=1, quiet=A)

result = crossdate(log, sensors, S=S, end=true_offset[-A:], A=A)
offset = result["offset"]  # the true time of entry t is t + offset[t]

print("clock errors in the log       ", int((np.diff(true_offset) != 0).sum()))
print("changes found by crossdating  ", int((np.diff(offset) != 0).sum()))
print("entries with the correct time  %.1f%%" % (100 * np.mean(offset == true_offset)))
print("mean probability of the offsets %.3f" % result["conf"].mean())
