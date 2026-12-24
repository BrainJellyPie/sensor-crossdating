"""python analyses.py ANALYSIS [...]      writes the results to ../results
development_series         parameters of the comparison methods on the 22 development series
development_sites          parameters of the comparison methods for wood on separate sites
calibration                probabilities on the development series
benchmark                  39 series with five logs each, crossdating and all comparison methods
example                    one log with injected clock errors and the probability of every offset
components                 crossdating without single components
robustness                 different clock errors, noise levels, sensors, and anchors
constant_offset            logs with a constant offset
chronologies_and_paths     three chronologies with three path searches
simulated_logs             logs with known evidence between two clock errors
us_and_portuguese_records  12 US areas and 20 Portuguese meters
other_records              bicycles, roads, and a steelworks
hourly_evidence            evidence per hour in the records of daylight saving time
australia                  five Australian states
groups_of_meters           random groups of Portuguese meters
additional_path            groups of meters with the additional initial path
columns                    source columns of every series
solar_power_plant          record of a solar power plant
wood                       tree-ring cores with absent rings"""

import os, sys, time, json, glob, zlib

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import numpy as np, pandas as pd, pickle, multiprocessing as mp, lightgbm as lgb, datasets as D, crossdate as X, comparison_methods as R, injected_errors as P, daylight_saving as LC, wood as F
from threadpoolctl import threadpool_limits

OUT = os.path.join(H, "..", "results")
os.makedirs(OUT, exist_ok=True)
S, A, SEEDS = 36, 30, (1, 2, 3, 4, 5)
NC = int(os.environ.get("WORKERS", 2))
FAST = ("open-ended DTW",)


def init():
    threadpool_limits(1)


def table(test=True):
    p = os.path.join(D.C, "test_series.pkl")
    if not os.path.exists(p):
        pickle.dump(D.test(), open(p, "wb"))
    return pickle.load(open(p, "rb"))


def pmap(f, J, chunk=1):
    with mp.get_context("fork").Pool(NC, initializer=init) as p:
        out = list(p.imap(f, J, chunksize=chunk))
    return out


def nats(E, o, S, K=7):
    """mean evidence per entry for the path o against the path moved by k steps, k = 1..K"""
    n = len(o)
    i = np.arange(n)
    e0 = E[i, o + S]
    q = []
    for k in range(1, K + 1):
        v = []
        for s in (-k, k):
            c = o + S + s
            ok = (c >= 0) & (c < E.shape[1])
            v.append((E[i[ok], c[ok]] - e0[ok]).mean())
        q.append(np.mean(v))
    return np.array(q)


def true_time(XX, y, off, S, A):
    """true-time chronology: learned from the correctly timed log"""
    G = X.Log(y, XX, S)
    hh, ff = G.chron(off, True)
    E, _, ar, sg = G.evidence(off, hh, ff)
    hh, ff = G.chron(off, True, ar)
    E, _, ar, sg = G.evidence(off, hh, ff)
    nj = (np.diff(off) != 0).sum()
    a = float(np.clip(np.log(len(y) / (nj + 1.0)) + 1, 3, 9))
    o = X.viterbi(X.pin(E, off[-A:], A, S), a, 1.0)[0] - S
    return o, E


def after(XX, y, o, Xt, yt, S, w=None):
    """R2 on the following period of a model trained on the repaired log"""
    m = lgb.LGBMRegressor(
        n_estimators=120, num_leaves=15, learning_rate=0.08, min_child_samples=15, verbose=-1, n_jobs=1
    ).fit(XX[np.arange(len(y)) + S + o], y, sample_weight=w)
    return 1 - np.mean((m.predict(Xt) - yt) ** 2) / yt.var()


def row(name, dom, sd, m, o, off, r2=np.nan, sec=np.nan, **k):
    e = o - off
    md = np.bincount(e + 200).argmax() - 200
    return dict(
        data=name,
        field=dom,
        seed=sd,
        m=m,
        correct=np.mean(e == 0),
        within1=np.mean(np.abs(e) <= 1),
        mae=np.abs(e).mean(),
        shape=np.mean(e == md),
        r2=r2,
        sec=sec,
        **k,
    )


def inject_errors(name, sd, quiet=A, **k):
    """injected clock errors; the random numbers depend on the seed and the name of the series"""
    dom, X0, y0 = TB[name]
    return P.inject(
        X0[:, : k.pop("sensors", X0.shape[1])], y0, [sd, zlib.crc32(name.encode())], S=S, quiet=quiet, **k
    )


def J_benchmark(a):
    name, sd = a
    dom = TB[name][0]
    XX, y, off, Xt, yt = inject_errors(name, sd)
    end = off[-A:]
    rows = []
    t = time.time()
    r = X.crossdate(y, XX, S, end, A)
    t = time.time() - t
    o = r["offset"]
    n = len(y)
    paths = {"true": off, "crossdating": o}
    ko, KE = true_time(XX, y, off, S, A)
    q = nats(KE, off, S)
    jm = np.abs(np.diff(off))
    jm = jm[jm > 0]
    inv = np.sum(1 / np.maximum(q[np.minimum(jm, 7) - 1], 1e-4)) / n
    own = nats(r["E"], o, S)
    js = np.abs(np.diff(o))
    js = js[js > 0]
    oinv = (np.sum(1 / np.maximum(own[np.minimum(js, 7) - 1], 1e-4)) + 1) / n
    rows.append(
        row(
            name,
            dom,
            sd,
            "crossdating",
            o,
            off,
            after(XX, y, o, Xt, yt, S, r["conf"] + 1e-3),
            t,
            conf=r["conf"].mean(),
            njump=len(jm),
            nfound=len(js),
            nu=1 / inv,
            nu_estimated=1 / oinv,
            **{f"J{k+1}": q[k] for k in range(7)},
        )
    )
    rows.append(row(name, dom, sd, "true-time chronology", ko, off))
    rows.append(row(name, dom, sd, "correctly timed log", off, off, after(XX, y, off, Xt, yt, S)))
    t = time.time()
    O = R.comparison_methods(XX, y, S, end)
    t = time.time() - t
    for m, v in O.items():
        rows.append(
            row(
                name,
                dom,
                sd,
                m,
                v,
                off,
                after(XX, y, v, Xt, yt, S),
                t if m == "sliding regression" else np.nan,
            )
        )
        paths[m] = v
    c = np.floor(np.clip(r["conf"], 0, 0.99999) * 20).astype(int)
    cal = np.zeros((20, 3))
    np.add.at(cal, c, np.c_[np.ones(n), o == off, r["conf"]])
    return (
        rows,
        cal,
        (name, sd, {k: v.astype(np.int8) for k, v in paths.items()}, r["conf"].astype(np.float32)),
    )


def benchmark():
    J = [(n, s) for s in SEEDS for n in TB]
    O = pmap(J_benchmark, J)
    pd.DataFrame([r for o in O for r in o[0]]).to_csv(f"{OUT}/benchmark.csv", index=False)
    np.savez_compressed(
        f"{OUT}/benchmark_paths.npz",
        calib=np.stack([o[1] for o in O]),
        names=np.array([f"{n}|{s}" for n, s in J]),
        conf=np.stack([o[2][3] for o in O]),
        **{f"path|{m}": np.stack([o[2][2][m] for o in O]) for m in O[0][2][2]},
    )


GRID = dict(
    gap=(3.0, 6.0, 10.0, 20.0, 30.0, 50.0, 100.0),
    w=(30, 50, 70, 100, 150, 200, 300, 500, 800),
    pen=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    half=(1, 3, 6, 12, 20, 30, 50, 80, 120),
    gamma=(0.01, 0.1, 0.5, 2.0, 8.0),
)
WHO = dict(
    gap=["gap-penalty method"],
    w=["sliding correlation", "sliding regression"],
    pen=["change points"],
    half=["shapeDTW"],
    gamma=["soft-DTW"],
)


def J_development_series(a):
    name, sd = a
    dom, X0, y0 = TD[name]
    XX, y, off, _, _ = P.inject(X0, y0, [sd, zlib.crc32(name.encode())], S=S, quiet=A)
    rows = []
    for k, V in GRID.items():
        for v in V:
            z = {k: v, **({"st": v // 2} if k == "w" else {})}
            O = R.comparison_methods(
                XX,
                y,
                S,
                off[-A:],
                skip=("open-ended DTW", "shift-tolerant fit")
                + (() if k == "gamma" else ("soft-DTW",))
                + (() if k == "pen" else ("change points",)),
                only=WHO[k] if k == "w" else None,
                **z,
            )
            for m in WHO[k]:
                rows.append(dict(data=name, seed=sd, m=m, parameter=k, value=v, correct=np.mean(O[m] == off)))
    O = R.comparison_methods(XX, y, S, off[-A:], skip=("shift-tolerant fit",), how="all")
    for m, o in O.items():
        rows.append(
            dict(data=name, seed=sd, m=m, parameter="use of the anchor", value=0.0, correct=np.mean(o == off))
        )
    return rows


def development_series():
    global TD
    TD = D.dev()
    T = pd.DataFrame(
        [r for o in pmap(J_development_series, [(n, s) for s in (31, 32) for n in TD]) for r in o]
    )
    T.to_csv(f"{OUT}/development_series.csv", index=False)


def J_calibration(a):
    name, sd = a
    dom, X0, y0 = TD[name]
    XX, y, off, _, _ = P.inject(X0, y0, [sd, zlib.crc32(name.encode())], S=S, quiet=A)
    r = X.crossdate(y, XX, S, off[-A:], A)
    o = r["offset"]
    own = nats(r["E"], o, S)
    js = np.abs(np.diff(o))
    js = js[js > 0]
    return dict(
        name=f"{name}|{sd}",
        own=len(y) / (np.sum(1 / np.maximum(own[np.minimum(js, 7) - 1], 1e-4)) + 1),
        conf=r["conf"].astype(np.float32),
        right=o == off,
    )


def calibration():
    """probability and correctness of every entry on the development series, used by summary.py for the calibration"""
    global TD
    TD = D.dev()
    O = pmap(J_calibration, [(n, s) for s in range(31, 36) for n in TD])
    np.savez_compressed(
        f"{OUT}/calibration.npz",
        names=np.array([o["name"] for o in O]),
        own=np.array([o["own"] for o in O]),
        conf=np.stack([o["conf"] for o in O]),
        right=np.stack([o["right"] for o in O]),
    )


def J_development_sites(path):
    Q = F.site(path)
    C = F.cores(Q)
    rows = []
    if len({F.TR.tree_of(k) for k in Q}) < 10 or not C:
        return rows
    for k in list(np.random.default_rng(sum(map(ord, os.path.basename(path)))).permutation(C))[:4]:
        q = F.problem(Q, k)
        if q is None or q[3]["mean_depth"] < 8:
            continue
        y, XX, off = q[0], q[1][:, :1], q[2]
        for g, V in dict(
            gap=(2.0, 3.0, 4.0, 6.0, 10.0, 20.0),
            w=(20, 30, 50, 70, 100),
            pen=(0.1, 0.25, 0.5, 1.0, 2.0, 4.0),
            half=(1, 3, 6, 12, 20, 30),
            gamma=(0.01, 0.1, 0.5, 2.0, 8.0),
        ).items():
            for v in V:
                O = R.comparison_methods(
                    XX,
                    y,
                    F.S,
                    off[-1:],
                    skip=("open-ended DTW", "shift-tolerant fit")
                    + (() if g == "gamma" else ("soft-DTW",))
                    + (() if g == "pen" else ("change points",)),
                    only=WHO[g] if g == "w" else None,
                    how=R.WOOD,
                    **{g: v, **({"st": v // 2} if g == "w" else {})},
                )
                for m in WHO[g]:
                    rows.append(
                        dict(
                            site=os.path.basename(path),
                            core=str(k),
                            m=m,
                            parameter=g,
                            value=v,
                            correct=np.mean(O[m] == off),
                        )
                    )
        O = R.comparison_methods(
            XX,
            y,
            F.S,
            off[-1:],
            w=50,
            st=25,
            skip=("shift-tolerant fit",),
            gap=10.0,
            pen=0.25,
            half=12,
            gamma=0.5,
            how="all",
        )
        for m, o in O.items():
            rows.append(
                dict(
                    site=os.path.basename(path),
                    core=str(k),
                    m=m,
                    parameter="use of the anchor",
                    value=0.0,
                    correct=np.mean(o == off),
                )
            )
    return rows


def development_sites():
    F.TR.fetch(D.C + "/trees")
    T = pd.DataFrame([r for o in pmap(J_development_sites, dev_sites()) for r in o])
    T.to_csv(f"{OUT}/development_sites.csv", index=False)


def dev_sites():
    """150 development sites"""
    return [
        str(p)
        for p in np.random.default_rng(7).choice(sorted(glob.glob(D.C + "/trees/*.rwl")), 150, replace=False)
    ]


def example():
    """log with the median accuracy and the probability of every offset"""
    M = pd.read_csv(f"{OUT}/benchmark.csv")
    q = M[M.m == "crossdating"]
    k = q.iloc[(q.correct - q.correct.median()).abs().argsort().iloc[0]]
    XX, y, off, _, _ = inject_errors(k.data, int(k.seed))
    r = X.crossdate(y, XX, S, off[-A:], A)
    np.savez_compressed(
        f"{OUT}/example.npz",
        name=k.data,
        seed=k.seed,
        prob=r["prob"].astype(np.float32),
        offset=r["offset"],
        true=off,
        conf=r["conf"],
        y=y,
        f=r["f"][:, 0],
    )


ABL = {
    "no residual filter": dict(whiten=False),
    "no calendar step": dict(fix_calendar=False),
    "no decision trees": dict(trees=False),
    "no earlier and later values": dict(reach=0),
    "single initial path": dict(starts=("anchor",)),
    "no repeated updates": dict(iters=2, cal_iters=2, trees=False, learn_rate=False, anneal=False),
    "no outlier limit": dict(cap=1e3),
}


def J_components(a):
    name, sd, k = a
    dom = TB[name][0]
    XX, y, off, Xt, yt = inject_errors(name, sd)
    t = time.time()
    r = X.crossdate(y, XX, S, off[-A:], A, **ABL[k])
    return row(name, dom, sd, k, r["offset"], off, sec=time.time() - t)


def components():
    pd.DataFrame(pmap(J_components, [(n, s, k) for s in SEEDS for n in TB for k in ABL])).to_csv(
        f"{OUT}/components.csv", index=False
    )


SUB = [
    "electricity 4",
    "electricity 8",
    "grid Dom",
    "road 2",
    "road 4",
    "solar 2",
    "transformer",
    "pump heat",
    "ozone Gucheng",
    "weather humidity",
    "currency Australia",
    "brain F3",
]


def J_robustness(a):
    name, sd, what, v = a
    dom = TB[name][0]
    k = {}
    B = A
    if what == "rate":
        k["rate"] = v
    if what == "noise":
        k["noise"] = v
    if what == "length":
        k["n"] = int(v)
    if what == "large":
        k.update(rate=v, sizes=(8, 12, 16, 20, 24))
    if what == "sensors":
        k["sensors"] = int(v)
    if what == "anchor":
        B = int(v)
    XX, y, off, Xt, yt = inject_errors(name, sd, quiet=max(A, B), **k)
    end = off[-B:].copy()
    if what == "anchor_error":
        end = end + int(v)
    rows = []
    r = X.crossdate(y, XX, S, end, B)
    o = r["offset"]
    ko, KE = true_time(XX, y, off, S, B)
    q = nats(KE, off, S)
    jm = np.abs(np.diff(off))
    jm = jm[jm > 0]
    inv = (np.sum(1 / np.maximum(q[np.minimum(jm, 7) - 1], 1e-4))) / len(y) if len(jm) else 1e-9
    z = dict(what=what, value=v)
    rows.append(
        row(name, dom, sd, "crossdating", o, off, nu=1 / inv, njump=len(jm), conf=r["conf"].mean(), **z)
    )
    rows.append(row(name, dom, sd, "true-time chronology", ko, off, **z))
    for m, u in R.comparison_methods(XX, y, S, end, skip=FAST + ("shift-tolerant fit",)).items():
        rows.append(row(name, dom, sd, m, u, off, **z))
    return rows


def robustness():
    G = (
        [("rate", v) for v in (1 / 1200, 1 / 600, 1 / 300, 1 / 75, 1 / 37.5)]
        + [("noise", v) for v in (0.0, 0.3, 0.6, 1.2)]
        + [("sensors", v) for v in (1, 2)]
        + [("anchor", v) for v in (1, 5, 100, 300)]
        + [("anchor_error", 1), ("large", 1 / 600), ("large", 1 / 150)]
    )
    O = pmap(J_robustness, [(n, s, w, v) for s in (1, 2) for (w, v) in G for n in SUB])
    pd.DataFrame([r for o in O for r in o]).to_csv(f"{OUT}/robustness.csv", index=False)


def J_constant_offset(a):
    """logs with a constant offset"""
    name, sd = a
    dom = TB[name][0]
    XX, y, off, Xt, yt = inject_errors(name, sd, rate=0.0)
    end = off[-A:]
    r = X.crossdate(y, XX, S, end, A)
    P_ = {
        "crossdating": r["offset"],
        **R.comparison_methods(XX, y, S, end, skip=FAST + ("shift-tolerant fit",)),
    }
    own = nats(r["E"], r["offset"], S)
    return [
        row(name, dom, sd, m, o, off, nfound=int((np.diff(o) != 0).sum()), J1=own[0]) for m, o in P_.items()
    ]


def constant_offset():
    pd.DataFrame([r for o in pmap(J_constant_offset, [(n, s) for s in SEEDS for n in TB]) for r in o]).to_csv(
        f"{OUT}/constant_offset.csv", index=False
    )


def J_chronologies_and_paths(a):
    """three chronologies (regression at the best constant offset, learned by crossdating, true-time) with three path searches"""
    name, sd = a
    dom = TB[name][0]
    XX, y, off, Xt, yt = inject_errors(name, sd)
    end = off[-A:]
    n = len(y)
    i = np.arange(n)
    L = 2 * S + 1
    J = i[:, None] + np.arange(L)[None]
    last = int(end[-1]) + S
    r = X.crossdate(y, XX, S, end, A)
    G = X.Log(y, XX, S)
    hh, ff = G.chron(off, True)
    _, _, ar, _ = G.evidence(off, hh, ff)
    hh, ff = G.chron(off, True, ar)
    g = int(np.argmax([R.lagscore(XX, y, l) for l in range(L)]))
    m = R.Ridge(1.0).fit(XX[i + g], y)
    p = m.predict(XX)
    C_ = {
        "constant offset": (
            np.zeros((n, 1)),
            ((p - p.mean()) / (p.std() + 1e-9) * y.std() + y.mean())[:, None],
        ),
        "learned": (r["h"], r["f"]),
        "true-time": (hh, ff),
    }
    rows = []
    for k, (h, f) in C_.items():
        z = y - h[:, 0]
        q = f[:, 0]
        g0 = int(((z[:, None] - q[J]) ** 2).mean(0).argmin())
        P_ = {
            "gap-penalty method": R.anchor(R.gap_dp(z, q, S, g0, 30.0), end, S),
            "shapeDTW": np.clip(R.dtw_off(z, q, S, "shape", 30, last), -S, S),
        }
        o = np.r_[np.full(n - A, g0 - S), end]
        for _ in range(8):
            E, _, _, _ = G.evidence(o, h, f)
            u = X.viterbi(X.pin(E, end, A, S), 6.0, 1.0)[0] - S
            if (u == o).all():
                break
            o = u
        P_["crossdating"] = o
        rows += [
            row(name, dom, sd, v, w, off, chronology=k, nfound=int((np.diff(w) != 0).sum()))
            for v, w in P_.items()
        ]
    return rows


def chronologies_and_paths():
    pd.DataFrame(
        [r for o in pmap(J_chronologies_and_paths, [(n, s) for s in SEEDS for n in TB]) for r in o]
    ).to_csv(f"{OUT}/chronologies_and_paths.csv", index=False)


def J_simulated_logs(a):
    """simulated logs with J nats per entry, a known chronology, and the same clock errors"""
    J, rate, sd = a
    rng = np.random.default_rng(sd)
    n = 3000
    s = int(rng.integers(-12, 13))
    off = np.empty(n, int)
    for j in range(n):
        if rng.random() < rate and j < n - A:
            k = int(rng.choice((1, 1, 2, 3, 5))) * rng.choice([-1, 1])
            if abs(s + k) <= S - 6:
                s += k
        off[j] = s
    c = rng.standard_normal(n + 2 * S) * np.sqrt(J)
    y = c[np.arange(n) + S + off] + rng.standard_normal(n)
    E = 0.5 * (y[:, None] - c[np.arange(n)[:, None] + np.arange(2 * S + 1)[None]]) ** 2
    nj = (np.diff(off) != 0).sum()
    o = X.viterbi(X.pin(E, off[-A:], A, S), np.log(1 / rate) + 1, 1.0)[0] - S
    P_ = X.posterior(X.pin(E, off[-A:], A, S), np.log(1 / rate) + 1, 1.0)
    return dict(
        J=J,
        rate=rate,
        seed=sd,
        correct=np.mean(o == off),
        post=np.mean(P_.argmax(1) - S == off),
        conf=P_.max(1).mean(),
        nu=J * n / max(nj, 1),
        njump=nj,
    )


def simulated_logs():
    pd.DataFrame(
        pmap(
            J_simulated_logs,
            [
                (J, r, s)
                for J in np.geomspace(0.004, 3, 22)
                for r in (1 / 300, 1 / 150, 1 / 75)
                for s in range(100)
            ],
            10,
        )
    ).to_csv(f"{OUT}/simulated_logs.csv", index=False)


M20 = [
    4,
    8,
    10,
    13,
    28,
    35,
    43,
    47,
    49,
    51,
    52,
    54,
    56,
    60,
    67,
    69,
    71,
    73,
    92,
    193,
]  # 20 test meters; the two meters in DEV belong to the development data


def J_us_and_portuguese_records(a):
    kind, k, full = a
    t0 = time.time()
    t, Y, tr, pl = LC.portugal() if kind == "pt" else LC.zone(k)
    if kind == "pt":
        Y = Y[:, list(k)]
    end = tr[-240:]
    r = LC.sundate(t, Y, pl, end=end, reach=1)
    o = r["offset"]
    sec = time.time() - t0
    nm = "+".join(map(str, k)) if kind == "pt" else k
    rows = [
        dict(
            place=kind,
            name=nm,
            size=Y.shape[1],
            m="crossdating",
            sec=sec,
            conf=r["conf"].mean(),
            **LC.judge(o, tr),
        )
    ]
    keep = {"true": tr, "crossdating": o, "conf": r["conf"]}
    if (
        full
    ):  # the comparison methods use the demand without the effects of the hour of the day and the level of each 30-day period
        H = np.c_[np.ones(len(t)), LC.habits(t)]
        mm = np.arange(len(t)) // 720
        H = np.c_[H, np.eye(mm.max() + 1)[mm][:, 1:]]
        Z = Y - H @ np.linalg.solve(H.T @ H + 1e-3 * np.eye(H.shape[1]), H.T @ Y)
        z = Z.mean(1)
        z = np.clip(z / z.std(), -4, 4)
        el = LC.sensors(t, 3, pl)[:, 0]
        XS = np.c_[el, 1 / (1 + np.exp(el / 1.5)), 1 / (1 + np.exp((el + 4) / 1.5)), np.maximum(el, 0)]
        XS = (XS - XS.mean(0)) / XS.std(0)
        O = {}
        # open-ended DTW and PELT compare all pairs of entries and are used for shorter logs; PVAnalytics uses daily event times
        for w in (300, 720, 1440):
            for m, v in R.comparison_methods(
                XS,
                z,
                3,
                end,
                w=w,
                st=w // 2,
                skip=("open-ended DTW", "change points") + (() if w == 300 else ("soft-DTW",)),
                only=None if w == 300 else ("sliding correlation", "sliding regression"),
                how="all",
            ).items():
                O[m if w == 300 else f"{m} {w}"] = v
        for g in (6.0, 100.0):
            O.update(
                {
                    f"{m} {g:.0f}": v
                    for m, v in R.comparison_methods(
                        XS, z, 3, end, only=("gap-penalty method",), gap=g, how="all"
                    ).items()
                }
            )
        for g in (0.5, 8.0):
            O.update(
                {
                    f"{m} {g:g}": v
                    for m, v in R.comparison_methods(
                        XS, z, 3, end, only=("soft-DTW",), gamma=g, how="all"
                    ).items()
                }
            )
        for h in (3, 12):
            O.update(
                {
                    f"{m} {h}": v
                    for m, v in R.comparison_methods(
                        XS, z, 3, end, only=("shapeDTW",), half=h, how="all"
                    ).items()
                }
            )
        if kind == "pt":
            O.update(
                {f"PVAnalytics {p}": LC.pva(t, Y, pl, end, p) for p in (13, 20, 40)}
            )  # penalties of PVAnalytics for the three-year records
        for m, v in O.items():
            rows.append(
                dict(place=kind, name=nm, size=Y.shape[1], m=m, sec=np.nan, conf=np.nan, **LC.judge(v, tr))
            )
            keep[m] = v
    return rows, (
        kind + "|" + nm,
        {k: v.astype(np.float32 if k == "conf" else np.int8) for k, v in keep.items()},
        str(t[0]),
    )


def us_and_portuguese_records():
    O = pmap(
        J_us_and_portuguese_records,
        [("pt", tuple(M20), True)] + [("us", z, True) for z in LC.PLACE] + [("pt", (m,), True) for m in M20],
    )
    pd.DataFrame([r for o in O for r in o[0]]).to_csv(f"{OUT}/us_and_portuguese_records.csv", index=False)
    np.savez_compressed(
        f"{OUT}/us_and_portuguese_records_paths.npz",
        start=np.array([f"{o[1][0]}|{o[1][2]}" for o in O]),
        **{f"{o[1][0]}|{m}": v for o in O for m, v in o[1][1].items()},
    )


def other_records():
    rows, keep = [], {}
    for nm, (t, Y, tr, pl) in LC.others().items():
        r = LC.sundate(t, Y, pl, end=tr[-240:], reach=1)
        o = r["offset"]
        rows.append(dict(name=nm, hours=len(t), size=Y.shape[1], conf=r["conf"].mean(), **LC.judge(o, tr)))
    pd.DataFrame(rows).to_csv(f"{OUT}/other_records.csv", index=False)


def J_australia(k):
    t, Y, tr, pl = LC.australia(k)
    r = LC.peopledate(t, Y, pl, end=tr[-240:])
    return k, str(t[0]), tr, r["offset"], r["conf"]


def australia():
    O = pmap(J_australia, list(LC.STATES))
    pd.DataFrame(
        [dict(name=LC.STATES[k][0], hours=len(tr), conf=c.mean(), **LC.judge(o, tr)) for k, _, tr, o, c in O]
    ).to_csv(f"{OUT}/australia.csv", index=False)
    np.savez_compressed(
        f"{OUT}/australia_paths.npz",
        start=np.array([f"{k}|{s}" for k, s, *_ in O]),
        **{
            f"{k}|{n}": v.astype(np.int8)
            for k, _, tr, o, c in O
            for n, v in (("true", tr), ("crossdating", o))
        },
    )


def J_hourly_evidence(a):
    """evidence per hour against an error of one hour, with the true-time chronology and with the learned chronology"""
    kind, k = a
    if kind == "aus":
        t, Y, tr, pl = LC.australia(k)
        lat, lon, std = pl
        tt = pd.date_range(t[0] - pd.Timedelta(hours=3), periods=len(t) + 6, freq="h")
        w = pd.DatetimeIndex(tt)
        XX = np.zeros((len(tt), 48))
        XX[np.arange(len(tt)), (w.dayofweek >= 5) * 24 + w.hour] = 1
        clock = X.hats(LC.sun(t - pd.Timedelta(hours=std), lat, lon)[:, None])
        reach = 0
        r = LC.peopledate(t, Y, pl, end=tr[-240:])
    else:
        t, Y, tr, pl = LC.zone(k) if kind == "us" else LC.others()[k]
        XX = LC.sensors(t, 3, pl)
        clock = LC.habits(t)
        reach = 1
        r = LC.sundate(t, Y, pl, end=tr[-240:], reach=1)
    G = X.Log(Y, XX, 3, clock, reach=reach)
    hh, ff = G.chron(tr)
    _, _, ar, _ = G.evidence(tr, hh, ff)
    hh, ff = G.chron(tr, False, ar)
    E, nl, _, _ = G.evidence(tr, hh, ff)
    o = r["offset"]
    return dict(
        kind=kind,
        name=LC.STATES[k][0] if kind == "aus" else k,
        hours=len(t),
        J1=nats(E, tr, 3, 1)[0],
        J1_own=nats(r["E"], o, 3, 1)[0],
        L_right=nl + X.jumps(tr, r["a"], r["b"]),
        L_found=r["nll"],
        **LC.judge(o, tr),
    )


def hourly_evidence():
    pd.DataFrame(
        pmap(
            J_hourly_evidence,
            [("us", z) for z in LC.PLACE]
            + [("aus", k) for k in LC.STATES]
            + [("other", k) for k in LC.others()],
        )
    ).to_csv(f"{OUT}/hourly_evidence.csv", index=False)


def groups_of_meters():
    J = []
    r = np.random.default_rng(0)
    for k in (2, 3, 5, 10):
        for _ in range(12):
            J.append(("pt", tuple(int(v) for v in sorted(r.choice(M20, k, replace=False))), False))
    pd.DataFrame([r for o in pmap(J_us_and_portuguese_records, J) for r in o[0]]).to_csv(
        f"{OUT}/groups_of_meters.csv", index=False
    )


DEV = [37, 66]  # meters of the development data


def ranking():
    """increase of R2 when functions of solar elevation are added to the hour of the day and the level of each 30-day period"""
    t, Y, _, pl = LC.portugal()
    el = LC.sensors(t, 0, pl)[:, 0]
    K = np.array([-60, -40, -25, -15, -8, -4, 0, 4, 8, 15, 25, 40, 60, 75.0])
    B = np.maximum(0, 1 - np.abs(np.interp(el, K, np.arange(len(K)))[:, None] - np.arange(len(K))))[:, 1:]
    w = pd.DatetimeIndex(t)
    n = len(t)
    H = np.zeros((n, 48))
    H[np.arange(n), (w.dayofweek >= 5) * 24 + w.hour] = 1
    m = np.arange(n) // 720
    H = np.c_[H, np.eye(m.max() + 1)[m][:, 1:]]
    r2 = lambda F_: 1 - (
        (Y - F_ @ np.linalg.solve(F_.T @ F_ + 1e-3 * np.eye(F_.shape[1]), F_.T @ Y)) ** 2
    ).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    return np.argsort(-(r2(np.c_[H, B]) - r2(H)))


def J_single_meter(m):
    t, Y, tr, pl = LC.portugal()
    return LC.sundate(t, Y[:, [m]], pl, end=tr[-240:], reach=1)["offset"].astype(np.int8)


def J_additional_path(a):
    nm, ms, base = a
    t, Y, tr, pl = LC.portugal()
    v = np.array(
        [np.bincount(c + 3, minlength=7).argmax() - 3 for c in np.stack([ONE[m] for m in ms]).T.astype(int)]
    )
    rows = [dict(group=nm, size=len(ms), start="additional path alone", **LC.judge(v, tr))]
    for k, x in ([("three initial paths", None)] if base else []) + [
        ("three initial paths and additional path", {"additional": v})
    ]:
        r = LC.sundate(t, Y[:, list(ms)], pl, end=tr[-240:], reach=1, extra=x)
        rows.append(dict(group=nm, size=len(ms), start=k, L=r["nll"], **LC.judge(r["offset"], tr)))
    return rows


def columns():
    e = D.gz("traffic.gz")
    r = np.random.default_rng(0).permutation(np.where((e > 0).mean(0) > 0.95)[0])
    add = [
        dict(
            set="records",
            series="20 Portuguese meters",
            file="elec",
            target=" ".join(map(str, M20)),
            sensors="height of the sun",
        ),
        dict(
            set="records",
            series="20 roads, San Francisco",
            file="traffic",
            target=" ".join(map(str, np.sort(r[:20]))),
            sensors="height of the sun",
        ),
    ]
    pd.concat([D.columns(), pd.DataFrame(add)]).to_csv(f"{OUT}/series_columns.csv", index=False)


def additional_path():
    global ONE
    o = [int(j) for j in ranking()[:22]]
    assert o[:2] == DEV and sorted(o[2:]) == M20
    ONE = dict(zip(o, pmap(J_single_meter, o)))
    J = [
        ("20 test meters", tuple(M20), True),
        ("20 test and 2 development meters", tuple(sorted(o)), True),
        ("18 test and 2 development meters", tuple(sorted(o[:20])), True),
    ]
    r = np.random.default_rng(0)
    for k in (2, 3, 5, 10):
        for i in range(12):
            J.append(
                (
                    f"{k} random test meters",
                    tuple(int(v) for v in sorted(r.choice(M20, k, replace=False))),
                    False,
                )
            )
    pd.DataFrame([r for o in pmap(J_additional_path, J) for r in o]).to_csv(
        f"{OUT}/additional_path.csv", index=False
    )


def solar_power_plant():
    t, tr, P_ = LC.plant_paths()
    pd.DataFrame([dict(m=m, **LC.judge(v, tr)) for m, v in P_.items()]).to_csv(
        f"{OUT}/solar_power_plant.csv", index=False
    )


def J_wood(a):
    path, cap = a
    nm = os.path.basename(path)[:-4]
    Q = F.site(path)
    C = F.cores(Q)
    rows = []
    keep = []
    if len({F.TR.tree_of(k) for k in Q}) < 10 or not C:
        return rows, keep
    C = list(np.random.default_rng(sum(map(ord, nm))).permutation(C))[:cap]
    for k in C:
        q = F.problem(Q, k)
        if q is None:
            continue
        y, XX, off, ref, v, yr = q
        if ref["mean_depth"] < 8:
            continue
        n = len(y)
        t = time.time()
        XX = XX[:, :1]
        r = X.crossdate(y, XX, F.S, off[-1:], 1, trees=False, a=2.0, reach=0, fix_calendar=False)
        t = time.time() - t
        o = r["offset"]
        z = dict(site=nm, core=str(k), n=n, depth=ref["mean_depth"])
        rows.append(dict(m="crossdating", sec=t, conf=r["conf"].mean(), **z, **F.judge(o, off)))
        E = r["E"]
        keep.append(
            (
                nm,
                str(k),
                yr.astype(np.int16),
                v.astype(np.float32),
                o.astype(np.int8),
                off.astype(np.int8),
                r["conf"].astype(np.float32),
            )
        )
        for m, u in R.comparison_methods(
            XX,
            y,
            F.S,
            off[-1:],
            w=50,
            st=25,
            skip=("shift-tolerant fit",),
            gap=10.0,
            pen=0.25,
            half=12,
            gamma=0.5,
            how=R.WOOD,
        ).items():
            rows.append(
                dict(
                    m="counting rings" if m == "no correction" else m,
                    sec=np.nan,
                    conf=np.nan,
                    **z,
                    **F.judge(u, off),
                )
            )
    return rows, keep


def wood():
    F.TR.fetch(D.C + "/trees")
    P_ = sorted(glob.glob(D.C + "/trees/*.rwl"))
    dev = {os.path.basename(p) for p in dev_sites()}
    O = pmap(J_wood, [(p, 12) for p in P_ if os.path.basename(p) not in dev], 4)
    pd.DataFrame([r for o in O for r in o[0]]).to_csv(f"{OUT}/wood.csv", index=False)
    K = [k for o in O for k in o[1]]
    pickle.dump(K, open(f"{OUT}/wood_cores.pkl", "wb"))


if __name__ == "__main__":
    st = sys.argv[1:] or [
        "benchmark",
        "example",
        "components",
        "robustness",
        "constant_offset",
        "chronologies_and_paths",
        "simulated_logs",
        "us_and_portuguese_records",
        "other_records",
        "australia",
        "hourly_evidence",
        "groups_of_meters",
        "additional_path",
        "columns",
        "solar_power_plant",
        "wood",
    ]
    TB = (
        table()
        if any(s in ("benchmark", "example", "components", "robustness", "constant_offset") for s in st)
        else {}
    )
    for s in st:
        globals()[s]()
