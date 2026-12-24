"""Public series. dev(): 22 development series. test(): 39 test series. Each entry: name -> (field, X, y) with regular steps and correct times"""

import os, io, gzip, zipfile, time, urllib.request, numpy as np, pandas as pd

C = os.environ.get("CROSSDATING_DATA") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)
os.makedirs(C, exist_ok=True)
L_ = "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/"
PJ = "https://raw.githubusercontent.com/panambY/Hourly_Energy_Consumption/master/data/"
FILES = {
    "elec.gz": L_ + "electricity/electricity.txt.gz",
    "traffic.gz": L_ + "traffic/traffic.txt.gz",
    "solar.gz": L_ + "solar-energy/solar_AL.txt.gz",
    "exch.gz": L_ + "exchange_rate/exchange_rate.txt.gz",
    "jena.zip": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
    "beijing.zip": "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
    "skab.csv": "https://raw.githubusercontent.com/waico/SKAB/master/data/anomaly-free/anomaly-free.csv",
    "eeg.arff": "https://www.openml.org/data/v1/download/1587924",
    "australia.zip": "https://zenodo.org/api/records/4659727/files/australian_electricity_demand_dataset.zip/content",
}
FILES.update(
    {
        f"{f}.csv": f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{f}.csv"
        for f in ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
    }
)
FILES.update(
    {
        f"uci_{i}.csv": f"https://archive.ics.uci.edu/static/public/{i}/data.csv"
        for i in (275, 360, 374, 381, 551, 560, 849, 851)
    }
)
FILES.update(
    {
        f"pjm_{k}.csv": PJ + k + "_hourly.csv"
        for k in (
            "PJM_Load",
            "PJME",
            "PJMW",
            "AEP",
            "COMED",
            "DAYTON",
            "DEOK",
            "DOM",
            "DUQ",
            "EKPC",
            "FE",
            "NI",
        )
    }
)


def need(*names):
    for n in names:
        p = os.path.join(C, n)
        if os.path.exists(p) and os.path.getsize(p) > 100:
            continue
        for k in range(4):
            try:
                b = urllib.request.urlopen(
                    urllib.request.Request(FILES[n], headers={"User-Agent": "python-urllib"}), timeout=120
                ).read()
                break
            except Exception as e:
                if k == 3:
                    raise
                time.sleep(2 * (k + 1))
        open(p, "wb").write(b)


def gz(n, **k):
    need(n)
    return np.loadtxt(gzip.open(f"{C}/{n}"), delimiter=",", **k)


clean = lambda o: {
    k: (d, np.nan_to_num(np.asarray(X, float)), np.nan_to_num(np.asarray(y, float)))
    for k, (d, X, y) in o.items()
}


def dev():
    o = {}
    need(
        "uci_551.csv",
        "uci_381.csv",
        "ETTh1.csv",
        "ETTh2.csv",
        "uci_374.csv",
        "uci_849.csv",
        "uci_360.csv",
        "uci_851.csv",
    )
    d = pd.read_csv(f"{C}/uci_551.csv")
    X = d[["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP"]].values
    o["turbine NOx"] = ("industry", X, d.NOX.values / 10)
    o["turbine CO"] = ("industry", X, np.log1p(d.CO.values))
    d = pd.read_csv(f"{C}/uci_381.csv").ffill().bfill()
    o["pm25"] = (
        "air",
        np.c_[d[["DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]], pd.get_dummies(d.cbwd)].astype(float),
        np.log1p(d["pm2.5"].values),
    )
    for f in ("ETTh1", "ETTh2"):
        d = pd.read_csv(f"{C}/{f}.csv")
        o[f] = ("transformer", d[["HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]].values, d.HUFL.values)
    d = pd.read_csv(f"{C}/uci_374.csv")
    o["house humidity"] = (
        "building",
        d.drop(
            columns=["date", "Appliances", "lights", "rv1", "rv2", "RH_out", "RH_1"], errors="ignore"
        ).values.astype(float),
        d["RH_1"].values,
    )
    d = pd.read_csv(f"{C}/uci_849.csv")
    z = [c for c in d if c.startswith("Zone")]
    w = ["Temperature", "Humidity", "Wind Speed", "general diffuse flows", "diffuse flows"]
    o["tetuan 1"] = ("electricity", d[w + [z[1], z[2]]].values[::3].astype(float), d[z[0]].values[::3] / 1e4)
    o["tetuan 3"] = ("electricity", d[w + [z[0], z[1]]].values[::3].astype(float), d[z[2]].values[::3] / 1e4)
    d = (
        pd.read_csv(f"{C}/uci_360.csv")
        .apply(pd.to_numeric, errors="coerce")
        .replace(-200, np.nan)
        .ffill()
        .bfill()
    )
    o["benzene"] = (
        "air",
        d[[c for c in d if c.startswith("PT08") or c in ("T", "RH", "AH")]].values,
        d["C6H6(GT)"].values,
    )
    d = pd.read_csv(f"{C}/uci_851.csv")
    o["steel"] = (
        "industry",
        d[
            [
                "Leading_Current_Reactive_Power_kVarh",
                "Lagging_Current_Power_Factor",
                "Leading_Current_Power_Factor",
                "NSM",
            ]
        ].values.astype(float),
        np.log1p(d["Usage_kWh"].values),
    )
    e = gz("elec.gz")
    for j, q in (
        (20, [21, 50, 80, 110]),
        (150, [151, 180, 210, 240]),
        (250, [30, 90, 170, 310]),
        (40, [41, 75, 120, 160]),
        (65, [66, 95, 190, 260]),
        (125, [126, 155, 205, 245]),
        (175, [176, 200, 235, 300]),
        (290, [291, 265, 45, 85]),
    ):
        o[f"elec {j}"] = ("electricity", np.log1p(e[:, q]), np.log1p(e[:, j]))
    e = np.sqrt(gz("traffic.gz", usecols=(10, 40, 90, 200, 300, 450, 600, 700, 50, 55, 65, 80, 240)))
    o["traffic a"] = ("road", e[:, 1:5], e[:, 0])
    o["traffic b"] = ("road", e[:, [0, 2, 5, 7]], e[:, 6])
    o["traffic c"] = ("road", e[:, 9:13], e[:, 8])
    s = gz("solar.gz", usecols=(1, 18, 35, 52, 69))
    o["solar dev"] = ("solar", s[:, 1:], s[:, 0])
    return clean(o)


def columns():
    """target and sensor columns of every series, counted from 0 in the source file or given by name; written to ../results/series_columns.csv"""
    R = []
    add = lambda st, n, f, t, q: R.append(
        dict(
            set=st, series=n, file=f, target=t, sensors=" ".join(map(str, q)) if not isinstance(q, str) else q
        )
    )
    add("development", "Turbine NOx", "uci_551", "NOX", "AT AP AH AFDP GTEP TIT TAT TEY CDP")
    add("development", "Turbine CO", "uci_551", "CO", "AT AP AH AFDP GTEP TIT TAT TEY CDP")
    add("development", "Particles Beijing", "uci_381", "pm2.5", "DEWP TEMP PRES Iws Is Ir cbwd")
    add("development", "Transformer h1", "ETTh1", "HUFL", "HULL MUFL MULL LUFL LULL OT")
    add("development", "Transformer h2", "ETTh2", "HUFL", "HULL MUFL MULL LUFL LULL OT")
    add(
        "development",
        "House humidity",
        "uci_374",
        "RH_1",
        "all columns except date, Appliances, lights, rv1, rv2, RH_out",
    )
    add("development", "Tetouan 1", "uci_849", "Zone 1", "weather columns, Zone 2, Zone 3; every third row")
    add("development", "Tetouan 3", "uci_849", "Zone 3", "weather columns, Zone 1, Zone 2; every third row")
    add("development", "Benzene", "uci_360", "C6H6(GT)", "PT08 columns, T, RH, AH")
    add(
        "development",
        "Steelworks",
        "uci_851",
        "Usage_kWh",
        "Leading_Current_Reactive_Power_kVarh Lagging_Current_Power_Factor Leading_Current_Power_Factor NSM",
    )
    for k, (j, q) in zip(
        "abcdefgh",
        (
            (20, [21, 50, 80, 110]),
            (150, [151, 180, 210, 240]),
            (250, [30, 90, 170, 310]),
            (40, [41, 75, 120, 160]),
            (65, [66, 95, 190, 260]),
            (125, [126, 155, 205, 245]),
            (175, [176, 200, 235, 300]),
            (290, [291, 265, 45, 85]),
        ),
    ):
        add("development", f"Electricity {k}", "elec", j, q)
    for k, (j, q) in zip(
        "abc", ((10, [40, 90, 200, 300]), (600, [10, 90, 450, 700]), (50, [55, 65, 80, 240]))
    ):
        add("development", f"Road {k}", "traffic", j, q)
    add("development", "Solar a", "solar", 1, [18, 35, 52, 69])
    e = np.log1p(gz("elec.gz"))
    used = {
        20,
        21,
        50,
        80,
        110,
        150,
        151,
        180,
        210,
        240,
        250,
        30,
        90,
        170,
        310,
        40,
        41,
        75,
        120,
        160,
        311,
        280,
        60,
        140,
        65,
        66,
        95,
        190,
        260,
        100,
        101,
        130,
        220,
        125,
        126,
        155,
        205,
        245,
        175,
        176,
        200,
        235,
        300,
        215,
        216,
        290,
        35,
        291,
        265,
        45,
        85,
    }
    free = [
        j for j in range(e.shape[1]) if j not in used and e[:, j].std() > 0 and (e[:, j] > 0).mean() > 0.9
    ]
    r = np.random.default_rng(5)
    r.shuffle(free)
    for k in range(10):
        b = free[5 * k : 5 * k + 5]
        add("test", f"Electricity {k+1}", "elec", b[0], b[1:])
    f = [
        15,
        25,
        35,
        105,
        115,
        125,
        215,
        225,
        235,
        325,
        335,
        345,
        435,
        445,
        455,
        545,
        555,
        565,
        645,
        655,
        665,
        755,
        765,
        775,
        825,
    ]
    for k in range(5):
        add("test", f"Road {k+1}", "traffic", f[5 * k], f[5 * k + 1 : 5 * k + 5])
    for k, b in enumerate(
        ([3, 20, 37, 54, 71], [12, 29, 46, 63, 80], [25, 42, 59, 76, 93], [90, 107, 124, 8, 33])
    ):
        add("test", f"Solar {k+1}", "solar", b[0], b[1:])
    add("test", "Transformer 1", "ETTm2", "HUFL", "HULL MULL LUFL LULL OT")
    add("test", "Transformer 2", "ETTm1", "MUFL", "HULL MULL LUFL LULL OT")
    add("test", "Bicycles", "uci_275", "casual", "temp hum windspeed weathersit registered")
    for n, z, q in (
        ("Grid Dayton", "DAYTON", "AEP DUQ DOM COMED"),
        ("Grid Dominion", "DOM", "PJMW DEOK DUQ AEP"),
        ("Grid ComEd", "COMED", "DAYTON PJMW PJME DEOK"),
    ):
        add("test", n, "pjm", z, q)
    add(
        "test",
        "Weather temperature",
        "jena",
        "T (degC)",
        "pressure, wind speed, wind components, relative humidity, H2OC; every sixth row",
    )
    add(
        "test",
        "Weather humidity",
        "jena",
        "rh (%)",
        "pressure, wind speed, wind components, temperature; every sixth row",
    )
    st = sorted(
        (
            "Aotizhongxin",
            "Changping",
            "Dingling",
            "Dongsi",
            "Guanyuan",
            "Gucheng",
            "Huairou",
            "Nongzhanguan",
            "Shunyi",
            "Tiantan",
            "Wanliu",
            "Wanshouxigong",
        )
    )
    for n, v, a, q in (
        ("Particles", "PM2.5", 0, (3, 5, 7)),
        ("Particles", "PM2.5", 2, (4, 8, 10)),
        ("Ozone", "O3", 1, (6, 9, 11)),
        ("Ozone", "O3", 5, (0, 3, 8)),
    ):
        add(
            "test",
            f"{n} {st[a]}",
            "uci_501",
            f"{v} {st[a]}",
            f"{v} at " + ", ".join(st[k] for k in q) + f"; TEMP and WSPM at {st[a]}",
        )
    nm = ["Australia", "Britain", "Canada", "Switzerland", "China", "Japan", "New Zealand", "Singapore"]
    for a, q in ((0, (1, 2, 6, 7)), (1, (0, 3, 5, 7)), (3, (1, 2, 5, 6))):
        add("test", f"Currency {nm[a]}", "exchange_rate", a, q)
    ch = "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split()
    for a, q in ((6, (5, 7, 8, 4)), (2, (0, 1, 3, 11)), (9, (8, 10, 12, 7))):
        add("test", f"Brain waves {ch[a]}", "openml_1471", ch[a], [ch[k] for k in q])
    c = [
        "Accelerometer1RMS",
        "Accelerometer2RMS",
        "Current",
        "Pressure",
        "Temperature",
        "Thermocouple",
        "Voltage",
        "Volume Flow RateRMS",
    ]
    for n, a in (("Pump vibration", "Accelerometer2RMS"), ("Pump thermocouple", "Thermocouple")):
        add("test", n, "SKAB anomaly-free", a, ", ".join(k for k in c if k != a))
    return pd.DataFrame(R)


def pjm(zones):
    """hourly demand of several areas in universal time (the source files are in the local time of the eastern United States; see daylight_saving.py)"""
    o = {}
    for z in zones:
        need(f"pjm_{z}.csv")
        d = pd.read_csv(f"{C}/pjm_{z}.csv")
        s = pd.Series(d.iloc[:, 1].values.astype(float), index=pd.to_datetime(d.Datetime)).sort_index()
        o[z] = s[~s.index.duplicated()]
    return pd.DataFrame(o)


def test():
    """39 test series from seven fields; transformer 1 and transformer 2 are 15-minute records of transformers with hourly records among the development series"""
    o = {}
    e = np.log1p(gz("elec.gz"))
    used = {
        20,
        21,
        50,
        80,
        110,
        150,
        151,
        180,
        210,
        240,
        250,
        30,
        90,
        170,
        310,
        40,
        41,
        75,
        120,
        160,
        311,
        280,
        60,
        140,
        65,
        66,
        95,
        190,
        260,
        100,
        101,
        130,
        220,
        125,
        126,
        155,
        205,
        245,
        175,
        176,
        200,
        235,
        300,
        215,
        216,
        290,
        35,
        291,
        265,
        45,
        85,
    }
    free = [
        j for j in range(e.shape[1]) if j not in used and e[:, j].std() > 0 and (e[:, j] > 0).mean() > 0.9
    ]
    r = np.random.default_rng(5)
    r.shuffle(free)
    for k in range(10):
        b = free[5 * k : 5 * k + 5]
        o[f"electricity {k+1}"] = ("electricity", e[:, b[1:]], e[:, b[0]])
    f = np.sqrt(
        gz(
            "traffic.gz",
            usecols=[
                15,
                25,
                35,
                105,
                115,
                125,
                215,
                225,
                235,
                325,
                335,
                345,
                435,
                445,
                455,
                545,
                555,
                565,
                645,
                655,
                665,
                755,
                765,
                775,
                825,
            ],
        )
    )
    for k in range(5):
        o[f"road {k+1}"] = ("road traffic", f[:, 5 * k + 1 : 5 * k + 5], f[:, 5 * k])
    s = gz("solar.gz")
    for k, b in enumerate(
        ([3, 20, 37, 54, 71], [12, 29, 46, 63, 80], [25, 42, 59, 76, 93], [90, 107, 124, 8, 33])
    ):
        o[f"solar {k+1}"] = ("solar plants", s[:, b[1:]], s[:, b[0]])
    need("ETTm2.csv", "uci_275.csv")
    d = pd.read_csv(f"{C}/ETTm2.csv")
    o["transformer"] = ("machines", d[["HULL", "MULL", "LUFL", "LULL", "OT"]].values, d.HUFL.values)
    d = pd.read_csv(f"{C}/uci_275.csv")
    o["bicycles"] = (
        "road traffic",
        d[["temp", "hum", "windspeed", "weathersit", "registered"]].values.astype(float),
        np.log1p(d["casual"].values.astype(float)),
    )
    P = np.log(
        pjm(["AEP", "DAYTON", "DEOK", "DOM", "DUQ", "COMED", "PJME", "PJMW"])
        .loc["2012-01-01":"2018-08-01"]
        .interpolate()
        .dropna()
    )
    for z, q in (
        ("DAYTON", ["AEP", "DUQ", "DOM", "COMED"]),
        ("DOM", ["PJMW", "DEOK", "DUQ", "AEP"]),
        ("COMED", ["DAYTON", "PJMW", "PJME", "DEOK"]),
    ):
        o[f"grid {z.title()}"] = ("electricity", P[q].values, P[z].values)
    need("jena.zip")
    d = pd.read_csv(zipfile.ZipFile(f"{C}/jena.zip").open("jena_climate_2009_2016.csv"))
    d = d.iloc[5::6]
    w = d["wv (m/s)"].clip(0)
    a = np.radians(d["wd (deg)"])
    base = np.c_[d["p (mbar)"], w, w * np.cos(a), w * np.sin(a)]
    o["weather temperature"] = (
        "weather and air",
        np.c_[base, d["rh (%)"], d["H2OC (mmol/mol)"]],
        d["T (degC)"].values,
    )
    o["weather humidity"] = ("weather and air", np.c_[base, d["T (degC)"]], d["rh (%)"].values)
    need("beijing.zip")
    z = zipfile.ZipFile(
        io.BytesIO(zipfile.ZipFile(f"{C}/beijing.zip").read("PRSA2017_Data_20130301-20170228.zip"))
    )
    B = {
        n.split("Data_")[2].split("_")[0]: pd.read_csv(z.open(n)) for n in z.namelist() if n.endswith(".csv")
    }
    st = sorted(B)
    pm = pd.DataFrame({k: np.log1p(B[k]["PM2.5"].interpolate(limit_direction="both")) for k in st})
    oz = pd.DataFrame({k: np.sqrt(B[k]["O3"].interpolate(limit_direction="both")) for k in st})
    for k, (T, a, q) in enumerate(
        ((pm, 0, (3, 5, 7)), (pm, 2, (4, 8, 10)), (oz, 1, (6, 9, 11)), (oz, 5, (0, 3, 8)))
    ):
        o[("particles " if T is pm else "ozone ") + st[a]] = (
            "weather and air",
            np.c_[T.iloc[:, list(q)], B[st[a]][["TEMP", "WSPM"]].interpolate(limit_direction="both")],
            T.iloc[:, a].values,
        )
    x = np.diff(np.log(np.maximum(gz("exch.gz"), 1e-6)), axis=0) * 100
    x = np.clip(x, -5, 5)
    names = ["Australia", "Britain", "Canada", "Switzerland", "China", "Japan", "New Zealand", "Singapore"]
    for a, q in ((0, (1, 2, 6, 7)), (1, (0, 3, 5, 7)), (3, (1, 2, 5, 6))):
        o[f"currency {names[a]}"] = ("currencies", x[:, q], x[:, a])
    need("eeg.arff")
    t = open(f"{C}/eeg.arff", errors="ignore").read()
    g = np.array(
        [
            [float(v) for v in l.split(",")[:14]]
            for l in t[t.lower().index("@data") + 5 :].strip().splitlines()
            if l.count(",") >= 14
        ]
    )
    g = np.clip(g, *np.quantile(g, [0.001, 0.999], axis=0))
    ch = "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split()
    for a, q in ((6, (5, 7, 8, 4)), (2, (0, 1, 3, 11)), (9, (8, 10, 12, 7))):
        o[f"brain {ch[a]}"] = ("brain waves", g[:, q], g[:, a])
    need("skab.csv")
    d = pd.read_csv(f"{C}/skab.csv", sep=";")
    q = [
        "Accelerometer1RMS",
        "Accelerometer2RMS",
        "Current",
        "Pressure",
        "Temperature",
        "Thermocouple",
        "Voltage",
        "Volume Flow RateRMS",
    ]
    for a in ("Accelerometer2RMS", "Thermocouple"):
        o["pump " + ("vibration" if a[0] == "A" else "heat")] = (
            "machines",
            d[[c for c in q if c != a]].values,
            d[a].values,
        )
    d = (
        pd.read_csv(f"{C}/ETTm1.csv")
        if os.path.exists(f"{C}/ETTm1.csv")
        else (need("ETTm1.csv"), pd.read_csv(f"{C}/ETTm1.csv"))[1]
    )
    o["transformer 2"] = ("machines", d[["HULL", "MULL", "LUFL", "LULL", "OT"]].values, d.MUFL.values)
    return clean(o)
