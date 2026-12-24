"""Dating of tree-ring cores with absent rings from the International Tree-Ring Data Bank. The zeros are removed, the year of the outermost ring is the anchor, and the other trees of the site form the sensor"""

import os, glob, time, numpy as np, ring_widths as TR, crossdate as X, comparison_methods as R

S, LMIN = 30, 200


def site(path):
    """name -> (years, widths, index) for every core of a site"""
    Q = TR.read_rwl(path)
    return {k: (y, w, TR.index(w)) for k, (y, w) in Q.items() if len(w) >= 80}


def cores(Q, lmin=LMIN, amin=3, amax=S - 5):
    """cores with at least three absent rings and fewer than four successive zeros"""
    out = []
    for k, (y, w, z) in Q.items():
        g = TR.runs0(w)
        i = np.where(w > 0)[0]
        if len(w) >= lmin and amin <= g.sum() <= amax and g.max() < 4 and i[0] == 0:
            out.append(k)
    return sorted(out)


def reference(Q, k, S):
    """mean index of the other trees of the site in every year, its standard deviation, and the share of cores with an absent ring"""
    y, w, z = Q[k]
    y0, y1 = y[0] - S, y[-1] + S
    T = np.arange(y0, y1 + 1)
    tr = TR.tree_of(k)
    M = []
    Z = []
    for q, (a, v, u) in Q.items():
        if TR.tree_of(q) == tr:
            continue
        c = np.intersect1d(a, y)
        if len(c) > 60:  # duplicate series of the same wood
            f, g = z[np.searchsorted(y, c)], u[np.searchsorted(a, c)]
            if np.corrcoef(f, g)[0, 1] > 0.97:
                continue
        r = np.full(len(T), np.nan)
        h = np.full(len(T), np.nan)
        i = a - y0
        ok = (i >= 0) & (i < len(T))
        r[i[ok]] = u[ok]
        h[i[ok]] = v[ok] == 0
        M.append(r)
        Z.append(h)
    if not M:
        return None
    M, Z = np.array(M), np.array(Z)
    n = np.isfinite(M).sum(0)
    inside = (T >= y[0]) & (T <= y[-1])
    with np.errstate(all="ignore"):
        m = np.nanmean(M, 0)
        q = np.nanpercentile(M, 25, 0)
        s = np.nanmean(Z, 0)
    f = lambda v: (
        np.interp(T, T[np.isfinite(v)], v[np.isfinite(v)]) if np.isfinite(v).any() else np.zeros(len(T))
    )
    return dict(
        T=T,
        X=np.c_[f(m), f(q), f(s)],
        depth=n,
        mean_depth=n[inside].mean(),
        min_depth=np.percentile(n[inside], 5),
        n=len(M),
    )


def wood(Q, k):
    """ring widths without zeros; the true offset of a ring is minus the number of absent rings between the ring and the outermost ring"""
    y, w, z = Q[k]
    q = w > 0
    v = w[q]
    yr = y[q]
    n = len(v)
    base = yr[-1] - (n - 1)
    off = yr - (base + np.arange(n))
    return v, yr, off, base


def problem(Q, k, S=S):
    r = reference(Q, k, S + 40)
    if r is None:
        return None
    v, yr, off, base = wood(Q, k)
    a = base - S - r["T"][0]
    X_ = r["X"][a : a + len(v) + 2 * S]
    return TR.index(v), X_, off, r, v, yr


def absent(o):
    """predicted absent rings between successive rings of a path"""
    return np.maximum(np.diff(o), 0)


def judge(o, off):
    """share of rings with the correct year, and matches of the predicted absent rings with the archive within two rings"""
    t = np.repeat(np.arange(len(off) - 1), np.diff(off))
    f = np.repeat(np.arange(len(o) - 1), absent(o))
    used = np.zeros(len(f), bool)
    hit = 0
    for b in t:
        q = np.where(~used & (np.abs(f - b) <= 2))[0]
        if len(q):
            used[q[np.abs(f[q] - b).argmin()]] = True
            hit += 1
    return dict(
        correct=np.mean(o == off),
        within1=np.mean(np.abs(o - off) <= 1),
        mae=np.mean(np.abs(o - off)),
        absent=len(t),
        found=hit,
        predicted=len(f),
    )
