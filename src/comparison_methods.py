"""Comparison methods. All methods use the same log, sensors, and anchor, and their parameters are adjusted on the development series"""

import numpy as np, numba as nb, warnings
from sklearn.linear_model import Ridge
from crossdate import viterbi, hats, pin, KMAX

warnings.filterwarnings("ignore")
# use of the anchor: not used ('aside'), path shifted ('shift'), end of the path fixed ('fix')
LOGS = {
    **dict.fromkeys(("DTW", "derivative DTW", "shapeDTW", "canonical warping", "soft-DTW"), "fix"),
    **dict.fromkeys(("gap-penalty method", "sliding correlation"), "shift"),
    **dict.fromkeys(("change points", "sliding regression", "open-ended DTW", "shift-tolerant fit"), "aside"),
}
WOOD = {**LOGS, "gap-penalty method": "fix", "sliding correlation": "aside"}


def anchor(o, end, S):
    """path shifted by the constant that makes most entries of the anchor correct"""
    return np.clip(o + int(np.bincount(np.asarray(end) - o[-len(end) :] + 4 * S).argmax()) - 4 * S, -S, S)


def lagscore(X, y, l, seg=250):
    n = len(y)
    Z = X[np.arange(n) + l]
    b = np.arange(n) // max(20, min(seg, n // 4))
    e = 0.0
    for f in range(2):
        q = (b % 2) == f
        m = Ridge(1.0).fit(Z[q], y[q])
        e += ((m.predict(Z[~q]) - y[~q]) ** 2).sum()
    return 1 - e / n / y.var()


def windowed(y, c, S, w, st, absolute=True):
    """sliding correlation of the log with a reference"""
    n = len(y)
    w = min(w, n)
    L = 2 * S + 1
    cs, ls = [], []
    for a in range(0, max(1, n - w + 1), st):
        z = y[a : a + w] - y[a : a + w].mean()
        W = np.lib.stride_tricks.sliding_window_view(c[a : a + w + 2 * S], w)
        W = W - W.mean(1, keepdims=True)
        r = (W @ z) / (np.sqrt((W**2).sum(1) * (z @ z)) + 1e-12)
        cs.append(a + w / 2)
        ls.append(np.argmax(np.abs(r) if absolute else r))
    return np.round(np.interp(np.arange(n), cs, ls)).astype(int) - S


@nb.njit(error_model="numpy", cache=True)
def dtwpath(E, last=-1):
    """dynamic time warping in terms of offsets"""
    n, m = E.shape
    D = np.full((n, m), 1e18)
    B = np.zeros((n, m), np.int8)
    D[0] = E[0]
    for t in range(1, n):
        for s in range(m):
            b = D[t - 1, s]
            k = 0
            if s + 1 < m and D[t - 1, s + 1] < b:
                b = D[t - 1, s + 1]
                k = 1
            if s - 1 >= 0 and D[t, s - 1] < b:
                b = D[t, s - 1]
                k = 2
            D[t, s] = b + E[t, s]
            B[t, s] = k
    p = np.empty(n, np.int64)
    s = np.argmin(D[-1]) if last < 0 else last
    t = n - 1
    while t >= 0:
        p[t] = s
        k = B[t, s] if t > 0 else 0
        while t > 0 and k == 2:
            s -= 1
            k = B[t, s]
        if t > 0 and k == 1:
            s += 1
        t -= 1
    return p


def dtw_off(y, c, S, kind="", h=3, last=-1):
    if kind == "derivative":
        y = np.gradient(y)
        c = np.gradient(c)
        y = y / y.std()
        c = c / c.std()
    J = np.arange(len(y))[:, None] + np.arange(2 * S + 1)[None]
    if kind == "shape":  # shapeDTW: comparison of short windows
        P = lambda v: np.stack(
            [
                np.r_[np.full(max(0, -k), v[0]), v[max(0, k) : len(v) + min(0, k)], np.full(max(0, k), v[-1])]
                for k in range(-h, h + 1)
            ],
            1,
        )
        a, b = P(y), P(c)
        E = np.zeros(J.shape)
        for j in range(a.shape[1]):
            E += (a[:, [j]] - b[:, j][J]) ** 2
    else:
        E = (y[:, None] - c[J]) ** 2
    return dtwpath(E, last) - S


def canonical_warping(y, X, S, g, iters=8, last=-1):
    """canonical time warping: linear projection of the sensors and dynamic time warping in turn"""
    n = len(y)
    o = np.full(n, g - S)
    for _ in range(iters):
        m = Ridge(1.0).fit(X[np.arange(n) + S + o], y)
        p = m.predict(X)
        p = (p - p.mean()) / (p.std() + 1e-9) * y.std() + y.mean()
        q = dtw_off(y, p, S, last=last)
        if (q == o).mean() > 0.995:
            break
        o = q
    return o


def gap_dp(y, ref, S, g, a=30.0, end=None):
    """gap-penalty dynamic program of tree-ring science"""
    n = len(y)
    i = np.arange(n)
    R = y[:, None] - ref[i[:, None] + np.arange(2 * S + 1)[None]]
    o = np.full(n, g)
    for _ in range(4):
        s = max(np.median(np.abs(R[i, o])) * 1.4826, 1e-3)
        E = np.minimum(0.5 * (R / s) ** 2, 6.0)
        o = viterbi(E if end is None else pin(E, end, len(end), S), a, 1.0)[0]
    return o - S


def segment_and_lag(y, ref, S, g, pen=1.0):
    """change points of the residuals (PELT) and one time shift for each segment"""
    import ruptures as rpt

    n = len(y)
    r = y - ref[np.arange(n) + g]
    r = r / (r.std() + 1e-9)
    f = np.c_[r, np.abs(r)]
    cuts = rpt.KernelCPD(kernel="linear", min_size=20).fit(f).predict(pen=pen * np.log(n))
    o = np.empty(n, int)
    a = 0
    for b in cuts:
        w = b - a
        z = y[a:b] - y[a:b].mean()
        W = np.lib.stride_tricks.sliding_window_view(ref[a : b + 2 * S], w)
        W = W - W.mean(1, keepdims=True)
        o[a:b] = np.argmax((W @ z) / (np.sqrt((W**2).sum(1) * (z @ z)) + 1e-12)) - S
        a = b
    return o


@nb.njit(error_model="numpy", cache=True)
def softpath(E, g, last=-1):
    """soft-DTW in terms of offsets with the smoothing value g; each entry receives its expected offset under the soft alignment"""
    n, m = E.shape
    I = 1e18
    F = np.empty((n, m))
    B = np.empty((n, m))
    o = np.empty(n)

    def sm(a, b, c):
        q = min(a, b, c)
        return (
            q
            if q > 1e17
            else q - g * np.log(np.exp(-(a - q) / g) + np.exp(-(b - q) / g) + np.exp(-(c - q) / g))
        )

    F[0] = E[0]
    for t in range(1, n):
        for s in range(m):
            F[t, s] = E[t, s] + sm(F[t - 1, s], F[t - 1, s + 1] if s + 1 < m else I, F[t, s - 1] if s else I)
    for s in range(m - 1, -1, -1):
        B[n - 1, s] = E[n - 1, s] + sm(
            0.0 if last < 0 or s == last else I, B[n - 1, s + 1] if s + 1 < m else I, I
        )
    for t in range(n - 2, -1, -1):
        for s in range(m - 1, -1, -1):
            B[t, s] = E[t, s] + sm(
                B[t + 1, s], B[t + 1, s - 1] if s else I, B[t, s + 1] if s + 1 < m and t else I
            )
    for t in range(n):
        A = F[t] + B[t] - E[t]
        w = np.exp(-(A - A.min()) / g)
        o[t] = (w * np.arange(m)).sum() / w.sum()
    return o


def soft_dtw(y, ref, S, gamma=2.0, last=-1):
    J = np.arange(len(y))[:, None] + np.arange(2 * S + 1)[None]
    return np.round(softpath((y[:, None] - ref[J]) ** 2, gamma, last)).astype(int) - S


def comparison_methods(
    X, y, S, end, w=None, st=None, skip=(), only=None, gap=30.0, pen=0.5, half=30, gamma=2.0, how=None
):
    """how: method -> 'aside', 'shift' or 'fix' (use of the anchor); 'all' returns all options"""
    wc, wr = ((100, 50), (150, 75)) if w is None else ((w, st), (w, st))
    n = len(y)
    L = 2 * S + 1
    i = np.arange(n)
    J = i[:, None] + np.arange(L)[None]
    O = {}
    end = np.asarray(end)
    last = int(end[-1]) + S
    how = LOGS if how is None else how
    ok = X.std(0) > 0
    X = X[:, ok]

    def cc(c):
        z = y - y.mean()
        W = np.lib.stride_tricks.sliding_window_view(c[: n + 2 * S], n)
        W = W - W.mean(1, keepdims=True)
        return np.nan_to_num((W @ z) / (np.sqrt((W**2).sum(1) * (z @ z)) + 1e-12))

    C = np.array([cc(X[:, j]) for j in range(X.shape[1])])
    j, l = np.unravel_index(np.abs(C).argmax(), C.shape)
    c = X[:, j]
    c = (c - c.mean()) / c.std() * np.sign(C[j, l]) * y.std() + y.mean()
    ls = np.array([lagscore(X, y, l) for l in range(L)])
    g = int(ls.argmax())
    m = Ridge(1.0).fit(X[i + g], y)
    p = m.predict(X)
    ref = (p - p.mean()) / (p.std() + 1e-9) * y.std() + y.mean()

    def dtw_python():
        import dtw as D

        al = D.dtw(
            y,
            ref,
            step_pattern=D.asymmetric,
            window_type=lambda i, j, **k: (j - i >= 0) & (j - i <= 2 * S),
            open_begin=True,
            open_end=True,
        )
        o = np.full(n, g - S)
        o[al.index1] = np.clip(al.index2 - al.index1 - S, -S, S)
        return o

    def shift_tolerant():  # shift with the smallest error for every entry
        import lightgbm as lgb

        o = np.full(n, g - S)
        b = i * 10 // n
        tb = np.clip((np.arange(len(X)) - S) * 10 // n, 0, 9)
        for _ in range(4):
            q = np.empty(len(X))
            for f in range(5):
                tr = b % 5 != f
                mm = lgb.LGBMRegressor(
                    n_estimators=80,
                    num_leaves=15,
                    learning_rate=0.08,
                    min_child_samples=15,
                    verbose=-1,
                    n_jobs=1,
                ).fit(X[i + S + o][tr], y[tr])
                u = tb % 5 == f
                q[u] = mm.predict(X[u])
            o = ((y[:, None] - q[J]) ** 2 + 1e-4 * np.abs(np.arange(L) - S - (g - S))[None]).argmin(1) - S
        return o

    one = {
        "sliding correlation": lambda e: windowed(y, c, S, *wc),
        "sliding regression": lambda e: windowed(y, p, S, *wr),
        "DTW": lambda e: dtw_off(y, ref, S, last=e),
        "derivative DTW": lambda e: dtw_off(y, c, S, "derivative", last=e),
        "shapeDTW": lambda e: dtw_off(y, ref, S, "shape", half, e),
        "canonical warping": lambda e: canonical_warping(y, X, S, g, last=e),
        "gap-penalty method": lambda e: gap_dp(y, ref, S, g, gap, end if e >= 0 else None),
        "change points": lambda e: segment_and_lag(y, ref, S, g, pen),
        "open-ended DTW": lambda e: dtw_python(),
        "soft-DTW": lambda e: soft_dtw(y, ref, S, gamma, e),
        "shift-tolerant fit": lambda e: shift_tolerant(),
    }
    for k, f in one.items():
        if k in skip or (only is not None and k not in only):
            continue
        ends = k in (
            "DTW",
            "derivative DTW",
            "shapeDTW",
            "canonical warping",
            "gap-penalty method",
            "soft-DTW",
        )
        if how == "all":
            v = f(-1)
            O[k + " (aside)"] = np.clip(v, -S, S)
            O[k + " (shift)"] = anchor(v, end, S)
            if ends:
                O[k + " (fix)"] = np.clip(f(last), -S, S)
        else:
            h = how.get(k, "shift")
            v = f(last if h == "fix" else -1)
            O[k] = anchor(v, end, S) if h == "shift" else np.clip(v, -S, S)
    if only is None:
        O["last known offset"] = np.full(n, int(np.median(end)))
        O["no correction"] = np.zeros(n, int)
    return O
