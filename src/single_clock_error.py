"""Position of a single clock error in simulated logs.
The chronology is normally distributed and known, one clock error of k steps lies in the middle of a long log, and the estimated position has the smallest cost.
python single_clock_error.py      writes ../results/single_error.csv"""

import os, numpy as np, numba as nb


@nb.njit(cache=True)
def distances(J, k, W, B, seed):
    """distance between the estimated and the true position of a change by k steps in B simulated logs"""
    np.random.seed(seed)
    out = np.empty(B)
    s = np.sqrt(J)
    for b in range(B):
        c = np.random.randn(2 * W + k) * s
        best = 0.0
        at = 0
        v = 0.0
        for m in range(W):  # change placed m + 1 entries too late
            e = np.random.randn()
            v += 0.5 * (e + c[W + m + k] - c[W + m]) ** 2 - 0.5 * e * e
            if v < best:
                best = v
                at = m + 1
        v = 0.0
        for m in range(W):  # change placed m + 1 entries too early
            e = np.random.randn()
            t = W - 1 - m
            v += 0.5 * (e + c[t] - c[t + k]) ** 2 - 0.5 * e * e
            if v < best:
                best = v
                at = m + 1
        out[b] = at
    return out


if __name__ == "__main__":
    O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(O, exist_ok=True)
    L = ["J,simulated,standard_error,approximation"]
    for J in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        d = distances(J, 3, int(min(80 / J, 8000)), 20000, 1)
        L.append(f"{J:g},{d.mean():.5f},{d.std() / len(d) ** .5:.5f},{1.5 / J:.5f}")
    open(os.path.join(O, "single_error.csv"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
