"""Daylight saving time changes in records of electricity demand, with solar elevation as the sensor"""

import os, sys, time, gzip, numpy as np, pandas as pd, datasets as D, crossdate as X, comparison_methods as R


def sun(t, lat, lon):
    """solar elevation in degrees at the middle of each hour that starts at t (UTC)"""
    t = pd.DatetimeIndex(t)
    d = t.dayofyear + (t.hour + t.minute / 60) / 24
    g = 2 * np.pi / 365.25 * (d - 1)
    eq = 229.18 * (
        7.5e-5
        + 0.001868 * np.cos(g)
        - 0.032077 * np.sin(g)
        - 0.014615 * np.cos(2 * g)
        - 0.040849 * np.sin(2 * g)
    )
    dec = (
        0.006918
        - 0.399912 * np.cos(g)
        + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g)
        + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g)
        + 0.00148 * np.sin(3 * g)
    )
    ha = np.radians(((t.hour * 60 + t.minute + 30) + eq + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha))).values


def official(t, zone, std):
    """offset of every hour from the standard time of the region (std, hours from UTC); t is the recorded local time"""
    lo = pd.Series(t).dt.tz_localize(zone, ambiguous=False, nonexistent="shift_forward")
    u = lo.dt.tz_convert("UTC").dt.tz_localize(None) + pd.Timedelta(hours=std)
    return np.round((u.values - t.values) / np.timedelta64(1, "h")).astype(int)


def habits(t, daily=True):
    w = pd.DatetimeIndex(t)
    n = len(t)
    H = np.zeros((n, 48))
    H[np.arange(n), (w.dayofweek >= 5) * 24 + w.hour] = 1
    return H[:, 1:]


def norm(e):
    y = np.log(np.maximum(e, 0) + 1 if e.min() < 5 else e)
    return np.clip((y - np.median(y, 0)) / (y.std(0) + 1e-9), -4, 4)


def portugal(k=20):
    e = D.gz("elec.gz")
    t = pd.date_range("2012-01-01", periods=len(e), freq="h")
    Y = np.log1p(e)
    Y = np.clip((Y - np.median(Y, 0)) / (Y.std(0) + 1e-9), -4, 4)
    return t, Y, official(t, "Europe/Lisbon", 0), (38.7, -9.1, 0)


PLACE = {
    "COMED": (41.9, -87.6),
    "AEP": (39.4, -81.5),
    "DAYTON": (39.8, -84.2),
    "DEOK": (39.1, -84.5),
    "DOM": (37.5, -77.4),
    "DUQ": (40.4, -80.0),
    "EKPC": (37.7, -84.3),
    "FE": (41.1, -81.5),
    "NI": (41.9, -87.6),
    "PJME": (40.0, -75.2),
    "PJMW": (40.3, -78.9),
    "PJM_Load": (40.0, -75.2),
}


def zone(z):
    """hourly demand of an area of the PJM grid; the missing hour in spring is interpolated and the repeated hour in autumn is averaged"""
    D.need(f"pjm_{z}.csv")
    d = pd.read_csv(f"{D.C}/pjm_{z}.csv")
    s = pd.Series(d.iloc[:, 1].values.astype(float), index=pd.to_datetime(d.Datetime)).sort_index()
    s = s.groupby(level=0).mean()
    t = pd.date_range(s.index[0].ceil("D"), s.index[-1].floor("D") - pd.Timedelta(hours=1), freq="h")
    s = s.reindex(t).interpolate(limit_direction="both")
    y = np.log(s.values)
    y = np.clip((y - np.median(y)) / y.std(), -5, 5)
    t = t - pd.Timedelta(hours=1)  # the source files give the end of each hour
    return t, y[:, None], official(t, "America/New_York", -5), PLACE[z] + (-5,)


def sensors(t, S, place):
    lat, lon, std = place
    tt = pd.date_range(t[0] - pd.Timedelta(hours=S), periods=len(t) + 2 * S, freq="h")
    return sun(tt - pd.Timedelta(hours=std), lat, lon)[:, None]


def sundate(t, Y, place, S=3, end=None, A=240, **k):
    return X.crossdate(
        Y,
        sensors(t, S, place),
        S,
        end,
        A,
        clock=habits(t),
        trees=False,
        slides=False,
        reach=k.pop("reach", 0),
        starts=k.pop("starts", ("anchor", "window", "constant")),
        **k,
    )


def judge(v, true, days=7):
    """hourly accuracy, detected official changes (same direction, within seven days), false detections, and mean distance in days"""
    ch = np.where(np.diff(true) != 0)[0] + 1
    c = np.where(np.diff(v) != 0)[0] + 1
    used = set()
    err = []
    for b in ch:
        q = [
            x
            for x in c
            if abs(x - b) <= days * 24
            and x not in used
            and np.sign(v[x] - v[x - 1]) == np.sign(true[b] - true[b - 1])
        ]
        if q:
            x = min(q, key=lambda x: abs(x - b))
            used.add(x)
            err.append(abs(x - b) / 24)
    return dict(
        right=np.mean(v == true),
        found=len(err),
        official=len(ch),
        false=len(c) - len(used),
        days=np.mean(err) if err else np.nan,
    )


def steps(am, n, end, S=3):
    """daily shifts of PVAnalytics in whole hours, applied to all hours of the day"""
    am = np.asarray(am, float)
    o = np.floor(-(am - np.median(am[-max(len(end) // 24, 1) :])) / 60 + 0.5)
    o = np.repeat(o, 24)
    return np.clip(np.r_[o, np.full(n - len(o), o[-1])].astype(int) + int(np.median(end)), -S, S)


def pva(t, Y, place, end, pen=20):
    """time shifts of the PVAnalytics package from the evening rise of the demand and the time of sunset"""
    from pvanalytics.quality.time import shifts_ruptures

    lat, lon, std = place
    y = Y.mean(1)
    d = len(y) // 24
    M = y[: d * 24].reshape(d, 24)
    up = np.maximum(np.diff(M[:, 14:24], axis=1), 0)
    h = (up * (np.arange(14, 23) + 1.0)).sum(1) / (up.sum(1) + 1e-9)
    f = pd.date_range(t[0], periods=d * 288, freq="5min")
    el = sun(f - pd.Timedelta(minutes=30) - pd.Timedelta(hours=std), lat, lon).reshape(d, 288)
    dn = np.array([np.where((np.arange(288) >= 144) & (q < 0))[0][0] / 12 for q in el])
    ix = pd.date_range(t[0].normalize(), periods=d, freq="D")
    a = pd.Series(h * 60, ix).rolling(7, center=True, min_periods=1).median()
    _, am = shifts_ruptures(a, pd.Series(dn * 60, ix), shift_min=30, prediction_penalty=pen)
    return steps(am, len(y), end)


def others():
    """further records: bicycle rentals in Washington and Seoul, 20 roads in San Francisco, and a steelworks in Gwangyang"""
    std = lambda y: np.clip((y - np.median(y, 0)) / (y.std(0) + 1e-9), -5, 5)
    O = {}
    D.need("uci_275.csv", "uci_560.csv", "uci_851.csv")
    d = pd.read_csv(f"{D.C}/uci_275.csv")
    s = pd.Series(
        np.log1p(d["cnt"].values.astype(float)), index=pd.to_datetime(d.dteday) + pd.to_timedelta(d.hr, "h")
    )
    t = pd.date_range(s.index[0], s.index[-1], freq="h")
    O["bicycles, Washington"] = (
        t,
        std(s.reindex(t).interpolate().values[:, None]),
        official(t, "America/New_York", -5),
        (38.9, -77.0, -5),
    )
    e = np.sqrt(D.gz("traffic.gz"))
    t = pd.date_range("2015-01-01", periods=len(e), freq="h")
    r = np.random.default_rng(0).permutation(np.where((e > 0).mean(0) > 0.95)[0])
    O["20 roads, San Francisco"] = (
        t,
        std(e[:, np.sort(r[:20])]),
        official(t, "America/Los_Angeles", -8),
        (37.8, -122.3, -8),
    )
    d = pd.read_csv(f"{D.C}/uci_560.csv", encoding="latin-1")
    c = [k for k in d.columns if "ented" in k and "ike" in k][0]
    h = [k for k in d.columns if k.lower().startswith("hour")][0]
    s = pd.Series(
        np.log1p(d[c].values.astype(float)),
        index=pd.to_datetime(d["Date"], dayfirst=True) + pd.to_timedelta(d[h], "h"),
    )
    t = pd.date_range(s.index[0], s.index[-1], freq="h")
    O["bicycles, Seoul"] = (
        t,
        std(s.reindex(t).interpolate().values[:, None]),
        np.zeros(len(t), int),
        (37.57, 126.98, 9),
    )
    d = pd.read_csv(f"{D.C}/uci_851.csv")
    y = np.log1p(d["Usage_kWh"].values.astype(float))
    y = y[: len(y) // 4 * 4].reshape(-1, 4).mean(1)
    t = pd.date_range("2018-01-01", periods=len(y), freq="h")
    O["steelworks, Gwangyang"] = (t, std(y[:, None]), np.zeros(len(t), int), (34.94, 127.7, 9))
    return O


STATES = {
    "NSW": ("New South Wales", "Australia/Sydney", -33.9, 151.2),
    "VIC": ("Victoria", "Australia/Melbourne", -37.8, 145.0),
    "SA": ("South Australia", "Australia/Adelaide", -34.9, 138.6),
    "TAS": ("Tasmania", "Australia/Hobart", -42.9, 147.3),
    "QUN": ("Queensland", "Australia/Brisbane", -27.5, 153.0),
}


def australia(k):
    """hourly demand of an Australian state, recorded in standard time (UTC+10) all year; the offset describes the shift of the daily activities"""
    import zipfile

    D.need("australia.zip")
    z = zipfile.ZipFile(f"{D.C}/australia.zip")
    L = [l for l in z.read(z.namelist()[0]).decode("latin-1").splitlines() if f":{k}:" in l][0]
    v = np.array([float(q) for q in L.split(":")[-1].split(",")])
    v = v[: len(v) // 48 * 48].reshape(-1, 2).mean(1)
    t = pd.date_range("2002-01-01", periods=len(v), freq="h")
    y = np.log(np.maximum(v, 1.0))
    y = np.clip((y - np.median(y)) / y.std(), -5, 5)
    tz = STATES[k][1]
    u = pd.Series(t).dt.tz_localize("Etc/GMT-10")
    lo = u.dt.tz_convert(tz)
    w = np.array([q.dst().total_seconds() / 3600 for q in lo])
    return t, y[:, None], np.round(w).astype(int), STATES[k][2:] + (10,)


def peopledate(t, Y, place, S=3, end=None, A=240):
    """crossdating with solar elevation as a known term of the log and the hours of the day as the sensor"""
    lat, lon, std = place
    tt = pd.date_range(t[0] - pd.Timedelta(hours=S), periods=len(t) + 2 * S, freq="h")
    w = pd.DatetimeIndex(tt)
    H = np.zeros((len(tt), 48))
    H[np.arange(len(tt)), (w.dayofweek >= 5) * 24 + w.hour] = 1
    return X.crossdate(
        Y,
        H,
        S,
        end,
        A,
        clock=X.hats(sun(t - pd.Timedelta(hours=std), lat, lon)[:, None]),
        trees=False,
        reach=0,
        starts=("anchor", "window", "constant"),
    )


def solar_plant():
    """record of a solar power plant in the PVAnalytics package (15 minutes, April 2011 to December 2013); the timestamps are labeled as standard time and follow local time with daylight saving time"""
    import pvanalytics

    d = os.path.join(os.path.dirname(pvanalytics.__file__), "data") + os.sep
    a = pd.read_parquet(d + "system_50_ac_power_2_full_DST.parquet")
    b = pd.read_parquet(d + "system_50_ac_power_2_full_DST_psm3.parquet")
    t = pd.to_datetime(a.measured_on).dt.tz_localize(None)
    y = pd.Series(a.ac_power_2.values, index=t)
    y = y[~y.index.duplicated()]
    g = pd.date_range(y.index[0], y.index[-1], freq="15min")
    y = y.reindex(g).fillna(0.0)
    q = pd.to_datetime(b["index"]).dt.tz_localize(None)
    r = b[["ghi_clear", "ghi"]].set_index(pd.DatetimeIndex(q))
    r = r[~r.index.duplicated()]
    r = r.reindex(pd.date_range(r.index[0], r.index[-1], freq="15min")).interpolate()
    return g, np.clip(y.values, 0, np.quantile(y, 0.9995)), r


def plant_paths(S=3, A=240):
    """hourly means of the record with solar elevation, the hour angle of the sun, and the strength of the sunlight from satellite images as sensors; PVAnalytics uses the 15-minute record"""
    t, y, r = solar_plant()
    yh = pd.Series(y, t).resample("h").mean()
    th = yh.index
    tr = official(th, "America/Denver", -7)
    tt = pd.date_range(th[0] - pd.Timedelta(hours=S), periods=len(th) + 2 * S, freq="h")
    el = sun(tt + pd.Timedelta(hours=7), 39.7, -105.2)
    u = tt + pd.Timedelta(minutes=30)
    H = np.radians(((u.hour * 60 + u.minute) - 0.8) / 4 - 180)
    XX = np.c_[
        np.maximum(el, 0),
        np.where(el > 0, np.sin(H), 0),
        r.resample("h").mean().reindex(tt).bfill().ffill().ghi.values,
    ]
    o = X.crossdate(
        yh.values / yh.std(), XX, S, tr[-A:], A, trees=False, reach=0, starts=("anchor", "window", "constant")
    )["offset"]
    from pvanalytics.quality.time import shifts_ruptures

    n = len(t)
    d = n // 96
    M = y[: d * 96].reshape(d, 96)
    Q = r["ghi_clear"].reindex(t).values[: d * 96].reshape(d, 96)
    mid = lambda Z, c: np.array(
        [
            (
                np.nan
                if not np.nanmax(np.r_[v, 0]) > 0
                else np.where(v > c * np.nanmax(v))[0][[0, -1]].mean() * 15
            )
            for v in Z
        ]
    )
    ix = pd.date_range(t[0], periods=d, freq="D")
    a = pd.Series(mid(M, 0.05), ix)
    b = pd.Series(mid(Q, 0.05), ix)
    ok = a.notna() & b.notna()
    out = {"crossdating": o}
    for sm in (15, 30, 60):
        for p in (13, 20, 40):
            _, am = shifts_ruptures(a[ok], b[ok], shift_min=sm, prediction_penalty=p)
            out[f"PVAnalytics, step {sm}, penalty {p}"] = steps(
                pd.Series(np.asarray(am, float), ix[ok]).reindex(ix).ffill().bfill().values,
                len(th),
                tr[-A:],
                S,
            )
    return th, tr, out
