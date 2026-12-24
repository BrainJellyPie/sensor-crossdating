"""Crossdating of a sensor log with clock errors.

Entry t of the log y was taken at the true time t + o[t]. The related sensors X have correct times, and the offset o is constant between two clock errors. The chronology f is the expected reading of the log at every true time.

    y[t] = h(clock[t]) + f(X[t + o[t]]) + e[t],     successive values of e can be related

1  The chronology is a sum of functions of the sensors, estimated by ridge regression, and a model of decision trees. Each part of the log is predicted by a model fitted to the other parts.
2  The residual filter removes the part of each residual that earlier residuals predict.
3  The path of offsets is found by dynamic programming, with the known offsets of the anchor.
4  The procedure is repeated from several initial paths, and the calendar step removes a common shift.
5  The forward-backward algorithm provides the probability of every offset.
"""

import numpy as np, numba as nb, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
BIG = 1e4
KMAX = 7
CAP = 3.0


@nb.njit(error_model="numpy", cache=True)
def viterbi(E, a, b):
    """path with the smallest cost; a change by k steps has the penalty a + b log(1 + k)"""
    n, m = E.shape
    D = E[0].copy()
    bp = np.zeros((n, m), np.int16)
    nd = np.empty(m)
    c = a + b * np.log(1.0 + np.arange(KMAX + 1))
    for t in range(1, n):
        for s in range(m):
            best = D[s]
            bi = s
            for k in range(1, KMAX + 1):
                if s - k >= 0 and D[s - k] + c[k] < best:
                    best = D[s - k] + c[k]
                    bi = s - k
                if s + k < m and D[s + k] + c[k] < best:
                    best = D[s + k] + c[k]
                    bi = s + k
            nd[s] = best + E[t, s]
            bp[t, s] = bi
        D[:] = nd
    p = np.empty(n, np.int64)
    p[-1] = np.argmin(D)
    for t in range(n - 1, 0, -1):
        p[t - 1] = bp[t, p[t]]
    return p, D.min()


@nb.njit(error_model="numpy", cache=True)
def posterior(E, a, b):
    """probability of every offset at every entry (forward-backward algorithm)"""
    n, m = E.shape
    F = np.empty((n, m))
    B = np.empty((n, m))
    w = np.exp(-(a + b * np.log(1.0 + np.arange(KMAX + 1))))
    w[0] = 1.0
    z = np.empty(m)
    for s in range(m):
        v = 0.0
        for u in range(max(0, s - KMAX), min(m, s + KMAX + 1)):
            v += w[abs(u - s)]
        z[s] = v
    e = np.exp(-(E[0] - E[0].min()))
    F[0] = e / e.sum()
    for t in range(1, n):
        e = np.exp(-(E[t] - E[t].min()))
        for u in range(m):
            v = 0.0
            for s in range(max(0, u - KMAX), min(m, u + KMAX + 1)):
                v += F[t - 1, s] * w[abs(u - s)] / z[s]
            F[t, u] = v * e[u]
        F[t] /= F[t].sum() + 1e-300
    B[n - 1] = 1.0
    for t in range(n - 2, -1, -1):
        e = np.exp(-(E[t + 1] - E[t + 1].min()))
        q = 0.0
        for s in range(m):
            v = 0.0
            for u in range(max(0, s - KMAX), min(m, s + KMAX + 1)):
                v += w[abs(u - s)] / z[s] * e[u] * B[t + 1, u]
            B[t, s] = v
            q += v
        B[t] /= q + 1e-300
    P = F * B
    for t in range(n):
        P[t] /= P[t].sum() + 1e-300
    return P


def hats(X, k=7):
    """linear term and piecewise linear basis functions of each sensor, with peaks at its quantiles"""
    out = []
    for j in range(X.shape[1]):
        x = X[:, j]
        q = np.unique(np.quantile(x, np.linspace(0.02, 0.98, k)))
        out.append(x[:, None])
        if len(q) >= 4:
            out.append(
                np.maximum(0, 1 - np.abs(np.interp(x, q, np.arange(len(q)))[:, None] - np.arange(len(q))))[
                    :, 1:-1
                ]
            )
    B = np.hstack(out)
    return (B - B.mean(0)) / (B.std(0) + 1e-9)


def period(y, lo=6, hi=200):
    n = len(y)
    if n < 3 * lo:
        return 0
    m = min(401, n // 2 * 2 - 1)
    k = np.ones(m) / m
    w = np.convolve(np.ones(n), k, "same")
    z = y - np.convolve(y, k, "same") / w
    hi = min(hi, n // 4)
    a = np.array([np.corrcoef(z[:-l], z[l:])[0, 1] for l in range(1, hi)])
    c = [l for l in range(lo, hi - 2) if a[l] > a[l - 1] and a[l] >= a[l + 1]]
    if not c:
        return 0
    b = max(c, key=lambda l: a[l])
    return b + 1 if a[b] > 0.3 else 0


def lagmat(r, lags):
    Z = np.zeros((len(r), len(lags)))
    for i, l in enumerate(lags):
        Z[l:, i] = r[:-l]
    return Z


def ar_fit(r, P, use=True):
    """filter that predicts each residual from earlier residuals, which are selected by the Bayesian information criterion"""
    n = len(r)
    best = (n * np.log(np.mean(r**2) + 1e-12), [], np.zeros(0))
    if not use:
        return best[1:]
    c = np.clip(r, *(np.median(r) + np.array([-4, 4]) * (np.median(np.abs(r - np.median(r))) * 1.48 + 1e-9)))
    sets = [[1], [1, 2, 3]]
    if P > 3 and n > 500 * P:
        sets.append([1, 2, 3, P - 1, P, P + 1])
    m = max(max(s) for s in sets)
    best = ((n - m) * np.log(np.mean(c[m:] ** 2) + 1e-12), [], np.zeros(0))
    for s in sets:
        Z = lagmat(c, s)[m:]
        f = np.linalg.solve(Z.T @ Z + 1e-6 * len(Z) * c.var() * np.eye(len(s)), Z.T @ c[m:])
        v = (n - m) * np.log(np.mean((c[m:] - Z @ f) ** 2) + 1e-12) + len(s) * np.log(n)
        if v < best[0]:
            best = (v, s, f)
    return best[1], best[2]


def filt(M, lags, f):
    """filtered residuals; the first entries are scaled to the filtered residuals"""
    if not len(lags):
        return M
    U = M.copy()
    for l, c in zip(lags, f):
        U[l:] -= c * M[:-l]
    return U


class Log:
    def __init__(
        s, y, X, S, clock=None, folds=5, blocks=10, whiten=True, cap=CAP, trees=80, ridge=3.0, reach=1
    ):
        s.Y = y.reshape(len(y), -1).astype(float)
        s.n, s.p = s.Y.shape
        s.S = S
        s.L = 2 * S + 1
        d = X.shape[1]
        k = 7 if d <= 8 else 5 if d <= 14 else 3
        near = [
            np.roll(X, r, 0) for r in range(-reach, reach + 1) if r
        ]  # values one step earlier and one step later
        for r, Z in zip([r for r in range(-reach, reach + 1) if r], near):
            if r > 0:
                Z[:r] = X[0]
            else:
                Z[r:] = X[-1]
        s.X = np.hstack([X] + near)
        s.B = np.hstack(
            [hats(X, k)] + [hats(Z, k) if d <= 10 else (Z - Z.mean(0)) / (Z.std(0) + 1e-9) for Z in near]
        )
        s.H = np.ones((s.n, 1)) if clock is None else np.c_[np.ones(s.n), clock]
        s.i = np.arange(s.n)
        s.J = s.i[:, None] + np.arange(s.L)[None]
        b = s.i * blocks // s.n
        s.f = b % folds
        s.folds = folds
        s.whiten = whiten
        s.cap = cap
        s.ntree = trees
        s.ridge = ridge
        s.ft = np.clip((np.arange(len(X)) - S) * blocks // s.n, 0, blocks - 1) % folds
        s.P = [period(s.Y[:, j]) for j in range(s.p)]
        s.K = s.B.shape[1]
        s.fits = 0

    def chron(s, o, trees=False, ar=None, w=None, cross=True):
        """h on the clock of the log and f at every true time, with separate fits for the parts of the log, along the path o"""
        T = s.i + s.S + o
        M = np.c_[s.H, s.B[T]]
        q = s.H.shape[1]
        pen = np.r_[np.full(q, 1e-3), np.full(s.K, s.ridge)]
        hh = np.empty((s.n, s.p))
        ff = np.empty((len(s.X), s.p))
        s.fits += 1
        for j in range(s.p):
            lags, fi = ar[j] if ar is not None else ([], [])
            Mw = filt(M, lags, fi)
            yw = filt(s.Y[:, [j]], lags, fi)[:, 0]
            ww = np.ones(s.n) if w is None else w
            g2 = np.empty(len(s.X))
            tot = Mw.T @ (Mw * ww[:, None]), Mw.T @ (yw * ww)
            for k in range(s.folds if cross else 1):
                v = s.f == k
                if cross:
                    A = tot[0] - Mw[v].T @ (Mw[v] * ww[v, None])
                    r = tot[1] - Mw[v].T @ (yw[v] * ww[v])
                else:
                    A, r = tot
                c = np.linalg.solve(A + np.diag(pen), r)
                g = s.ft == k if cross else np.ones(len(s.X), bool)
                vv = v if cross else np.ones(s.n, bool)
                hh[vv, j] = s.H[vv] @ c[:q]
                ff[g, j] = s.B[g] @ c[q:]
                if trees:  # decision trees learn the residuals of the sum of functions
                    tr = ~v if cross else np.ones(s.n, bool)
                    z = s.Y[tr, j] - M[tr] @ c
                    m = lgb.LGBMRegressor(
                        n_estimators=s.ntree,
                        num_leaves=15,
                        learning_rate=0.08,
                        min_child_samples=15,
                        verbose=-1,
                        n_jobs=1,
                    ).fit(s.X[T[tr]], z)
                    g2[g] = m.predict(s.X[g])
            if trees:  # weight of the trees from the filtered residuals
                u = filt((s.Y[:, [j]] - hh[:, [j]] - ff[T][:, [j]]), lags, fi)[:, 0]
                d = filt(g2[T][:, None], lags, fi)[:, 0]
                al = np.clip(np.dot(u, d) / (np.dot(d, d) + 1e-9), 0, 1)
                ff[:, j] += al * g2
        return hh, ff

    def evidence(s, o, hh, ff, ar=None):
        """cost of every offset at every entry in nats, and the scale term along the path o; logs that share a clock are decorrelated before their costs are added"""
        E = np.zeros((s.n, s.L))
        nll = 0.0
        arn = []
        sg = []
        V = []
        for j in range(s.p):
            R = (s.Y[:, j] - hh[:, j])[:, None] - ff[:, j][s.J]
            r = R[s.i, o + s.S]
            lags, fi = ar_fit(r, s.P[j], s.whiten) if ar is None else ar[j]
            arn.append((lags, fi))
            U = filt(R, lags, fi)
            u = U[s.i, o + s.S]
            m = max(lags) if len(lags) else 0
            sd = max(np.median(np.abs(u[m:])) * 1.4826, 0.02 * s.Y[:, j].std())
            if m:
                sd0 = max(np.median(np.abs(r)) * 1.4826, sd)
                U[:m] = R[:m] * sd / sd0
            nll += s.n * np.log(sd)
            sg.append(sd)
            U /= sd
            if s.p == 1:
                E = np.minimum(0.5 * U**2, s.cap)
            else:
                V.append(U.astype(np.float32))
        if s.p > 1:
            u = np.clip(np.stack([v[s.i, o + s.S] for v in V], 1), -4, 4)
            D = np.sqrt(np.diag(np.cov(u.T)))
            C = np.corrcoef(u.T) * 0.98 + 0.02 * np.eye(s.p)
            W = np.linalg.inv(np.linalg.cholesky(C))
            nll += 0.5 * s.n * np.linalg.slogdet(C)[1]
            for k in range(s.p):
                Z = sum(W[k, j] * V[j] / D[j] for j in range(k + 1))
                E += np.minimum(0.5 * Z**2, s.cap)
        return E, nll + E[s.i, o + s.S].sum(), arn, sg


def pin(E, o_end, A, S):
    E = E.copy()
    n = len(E)
    if A:
        E[n - A :] += BIG
        E[np.arange(n - A, n), o_end + S] -= BIG
    return E


jumps = lambda o, a, b: sum(a + b * np.log(1.0 + k) for k in np.abs(np.diff(o)) if k)


def settle(G, o, end, A, a, b, trees, iters, heat=(1.0,), step=None):
    """chronology and path are updated in turn; the path with the smallest objective is returned"""
    best = None
    seen = []
    ar = None
    for it in range(iters):
        hh, ff = G.chron(o, trees, ar)
        E, nll, ar, sg = G.evidence(o, hh, ff)
        J = nll + jumps(o, a, b)
        if best is None or J < best[0] - 1e-6:
            best = (J, o, E, ar, sg, hh, ff)
        h = heat[min(it, len(heat) - 1)]
        new = viterbi(pin(E / h, end, A, G.S), a, b)[0] - G.S
        if h == heat[-1] and any((new == z).all() for z in seen):
            break
        seen.append(new)
        o = new
    return best


def grow(G, end, A, a, b, block=60, first=150):
    """initial path that is extended from the anchor toward the beginning of the log"""
    n, S = G.n, G.S
    o = np.zeros(n, int)
    o[n - A :] = end
    o[: n - A] = end[0]
    lo = n - A
    while lo > 0:
        nx = max(0, lo - (first if lo == n - A else block))
        w = np.zeros(n)
        w[lo:] = 1.0
        T = G.i + S + o
        E = np.zeros((n - nx, G.L))
        for j in range(G.p):
            M = np.c_[G.H, G.B[T]][lo:]
            pen = np.r_[np.full(G.H.shape[1], 1e-2), np.full(G.K, 10.0)]
            c = np.linalg.solve(M.T @ M + np.diag(pen), M.T @ G.Y[lo:, j])
            q = G.H.shape[1]
            R = (G.Y[nx:, j] - G.H[nx:] @ c[:q])[:, None] - (G.B @ c[q:])[G.J[nx:]]
            r = R[np.arange(n - nx), o[nx:] + S]
            lg, fi = ar_fit(r[lo - nx :], 0, G.whiten and n - lo > 100)
            U = filt(R, lg, fi)
            u = U[np.arange(lo - nx, n - nx), o[lo:] + S]
            sd = max(np.median(np.abs(u)) * 1.4826, 0.05 * G.Y[:, j].std()) * (1 + 3 * G.K / (n - lo))
            E += np.minimum(0.5 * (U / sd) ** 2, G.cap)
        o[nx:] = viterbi(pin(E, end, A, S), a, b)[0] - S
        lo = nx
        if lo:
            o[:lo] = o[lo]
    return o


def calendar(G, best, end, A, a, b, trees, rounds=4, iters=6):
    """calendar step: the anchor is moved as one block with an unknown offset, and the difference between the estimated and the known offset is removed from the path"""
    n, S = G.n, G.S
    d0 = end - end[0]
    for k in range(rounds + 1):
        E = best[2]
        F = np.empty((n - A + 1, G.L))
        F[:-1] = E[: n - A]
        last = np.full(G.L, BIG)
        for s in range(G.L):
            q = s + d0
            if q.min() >= 0 and q.max() < G.L:
                last[s] = E[np.arange(n - A, n), q].sum()
        F[-1] = last
        o = viterbi(F, a, b)[0] - S
        d = int(end[0] - o[-1])
        if d == 0:
            return best, True
        if k == rounds or abs(d) > 6:
            return best, False
        best = settle(G, np.r_[np.clip(o[:-1] + d, -S, S), end], end, A, a, b, trees, iters)


def window_path(y, ref, S, w=300, st=150):
    n = len(y)
    w = min(w, n)
    cs, ls = [], []
    L = 2 * S + 1
    for a in range(0, max(1, n - w + 1), st):
        z = y[a : a + w] - y[a : a + w].mean()
        W = np.lib.stride_tricks.sliding_window_view(ref[a : a + w + 2 * S], w)
        W = W - W.mean(1, keepdims=True)
        c = np.abs(W @ z) / (np.sqrt((W**2).sum(1) * (z @ z)) + 1e-12)
        cs.append(a + w / 2)
        ls.append(np.argmax(c))
    return np.round(np.interp(np.arange(n), cs, ls)).astype(int) - S


def crossdate(
    y,
    X,
    S=36,
    end=None,
    A=30,
    clock=None,
    a=6.0,
    b=1.0,
    whiten=True,
    trees=True,
    starts=("grow", "window", "constant", "anchor"),
    slides=False,
    iters=12,
    folds=5,
    blocks=10,
    learn_rate=True,
    ntree=80,
    fix_calendar=True,
    reach=1,
    cap=CAP,
    detail=False,
    anneal=True,
    heat=None,
    cal_iters=6,
    extra=None,
):
    """end: known offsets of the last A entries. extra: additional initial paths, name -> offsets. Returns a dictionary with the path, the probability of every offset, and the evidence"""
    if end is None:
        A = 0
        end = np.zeros(0, int)
    end = np.asarray(end, int)[-A:] if A else np.zeros(0, int)
    G = Log(y, X, S, clock, folds, blocks, whiten, cap=cap, trees=ntree, reach=reach)
    n = G.n
    e0 = int(end[0]) if A else 0
    C = {}
    heat = heat or ((4.0, 3.0, 2.0, 1.5, 1.0) if anneal else (1.0,))
    z = G.Y.mean(1)
    if "anchor" in starts:
        C["anchor"] = np.full(n, e0)
    if "constant" in starts or "window" in starts:
        sc = np.empty(G.L)
        for l in range(G.L):
            hh, ff = G.chron(np.full(n, l - S))
            r = G.Y - hh - ff[G.i + l]
            sc[l] = (r**2).sum()
        g = int(sc.argmin()) - S
        C["constant"] = np.full(n, g)
        if "window" in starts:
            hh, ff = G.chron(np.full(n, g), cross=False)
            u = (G.Y - hh).mean(1)
            w = 300 if n >= 900 else max(60, n // 4)
            C["window"] = window_path(u, ff.mean(1), S, w, w // 2)
    if "grow" in starts and A:
        C["grow"] = grow(G, end, A, a, b)
    if extra:
        C.update({k: np.asarray(v, int) for k, v in extra.items()})
    for k in C:
        if A:
            C[k] = np.r_[C[k][: n - A], end]
    runs = {k: settle(G, np.clip(o, -S, S), end, A, a, b, False, iters, heat) for k, o in C.items()}
    log = {k: (v[0], v[1]) for k, v in runs.items()}

    def slide(best, trees):
        """optional: moves the part of the path before the anchor as one block"""
        if not (slides and A):
            return best
        for _ in range(4):
            o = best[1]
            c = np.where(np.diff(o) != 0)[0] + 1
            c = np.r_[c[c < n - A], n - A] if len(c) else np.array([n - A])
            cand = []
            for cut in np.unique(np.r_[c[-3:]]):
                for d in (-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6):
                    q = o.copy()
                    q[:cut] = np.clip(q[:cut] + d, -S, S)
                    hh, ff = G.chron(q, False, best[3])
                    _, nll, _, _ = G.evidence(q, hh, ff)
                    cand.append((nll + jumps(q, a, b), cut, d))
            cand.sort(key=lambda v: v[0])
            hit = None
            for J, cut, d in cand[:2]:
                q = o.copy()
                q[:cut] = np.clip(q[:cut] + d, -S, S)
                r = settle(G, q, end, A, a, b, trees, 4)
                if r[0] < best[0] - 0.5:
                    hit = r
                    break
            if hit is None:
                return best
            best = hit
        return best

    order = sorted(runs, key=lambda k: runs[k][0])
    keep = []
    pool = []
    for k in order:
        if all((runs[k][1] == q[1]).mean() < 0.98 for q in keep):
            keep.append(slide(runs[k], False) if len(keep) < 2 else runs[k])

    def add(r, tr):
        q, ok = calendar(G, r, end, A, a, b, tr, iters=cal_iters) if A and fix_calendar else (r, True)
        pool.append((not ok, q[0], len(pool), q, tr))

    for r in keep:
        add(r, False)
    if trees:
        for v in sorted(pool)[:2]:
            add(settle(G, v[3][1], end, A, a, b, True, 5), True)
    best, tr = min(pool)[3:]  # smallest objective, with preference for paths that agree with the anchor
    if learn_rate:
        nj = (np.diff(best[1]) != 0).sum()
        a1 = float(np.clip(np.log(n / (nj + 1.0)) + 1.0, 2.0, 9.0))
        best = settle(G, best[1], end, A, a1, b, tr, 3)
        a = a1
    P = posterior(pin(best[2], end, A, S), a, b)
    o = best[1]
    out = dict(
        offset=o,
        prob=P,
        conf=P[np.arange(n), o + S],
        nll=best[0],
        a=a,
        b=b,
        ar=best[3],
        sd=best[4],
        starts=log,
        fits=G.fits,
        trees=tr,
        h=best[5],
        f=best[6],
        E=best[2],
    )
    return out
