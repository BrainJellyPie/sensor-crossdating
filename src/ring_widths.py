"""Ring widths from the International Tree-Ring Data Bank (NOAA). A width of zero marks an absent ring"""

import os, re, glob, numpy as np

NOAA = "https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/"


def fetch(folder):
    """924 files of Arizona, California, Colorado, Nevada, New Mexico, and Utah (names in tree_files.txt), 79 MB"""
    import urllib.request, time
    from concurrent.futures import ThreadPoolExecutor

    os.makedirs(folder, exist_ok=True)
    L = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tree_files.txt")).read().split()

    def one(n):
        p = os.path.join(folder, n)
        if os.path.exists(p) and os.path.getsize(p) > 100:
            return
        for k in range(4):
            try:
                b = urllib.request.urlopen(NOAA + n, timeout=120).read()
                open(p, "wb").write(b)
                return
            except Exception as e:
                if k == 3:
                    print("not loaded:", n, e)
                time.sleep(2 * (k + 1))

    with ThreadPoolExecutor(4) as x:
        list(x.map(one, L))


def read_rwl(path):
    """Tucson decadal format: name, first year of the line, up to ten widths; 999 or -9999 ends a series"""
    S = {}
    closed = set()
    txt = open(path, encoding="latin-1").read().replace("\t", " ").splitlines()
    for l in txt:
        if len(l) < 14 or not l[:8].strip():
            continue
        m = re.match(r"^(.{8})(\s*-?\d{1,4})((?:\s+-?\d+)+)\s*$", l[:8] + l[8:].rstrip()) or re.match(
            r"^(.{7})(\s*-?\d{4,5})((?:\s+-?\d+)+)\s*$", l.rstrip()
        )
        if not m:
            continue
        k = m.group(1).strip()
        y = int(m.group(2))
        v = [int(q) for q in m.group(3).split()]
        if not (-6000 < y < 2030) or len(v) > 11:
            continue
        if v and v[-1] in (999, -9999):
            end = v[-1]
            v = v[:-1]
        else:
            end = None
        s = S.setdefault(k, dict(years=[], w=[], end=None))
        if s["years"] and y != s["years"][-1] + 1:
            s["bad"] = True
        s["years"] += list(range(y, y + len(v)))
        s["w"] += v
        if end is not None:
            s["end"] = end
    out = {}
    for k, s in S.items():
        if s.get("bad") or s["end"] is None or len(s["w"]) < 50:
            continue
        w = np.array(s["w"], float)
        y = np.array(s["years"])
        if (w < 0).any() or (w[-1] == 0):
            continue
        out[k] = (y, w * (0.01 if s["end"] == 999 else 0.001))
    return out


tree_of = lambda k: (
    re.sub(r"(?<=\d)[A-Za-z]+\d*$", "", re.sub(r"\s", "", k))
    if re.search(r"\d[A-Za-z]+\d*$", re.sub(r"\s", "", k))
    else re.sub(r"\s", "", k)[:-1]
)


def runs0(w):
    z = np.r_[0, (w == 0).astype(int), 0]
    d = np.diff(z)
    a = np.where(d == 1)[0]
    b = np.where(d == -1)[0]
    return b - a


def index(w, span=32):
    """standardized ring index: logarithm of the width minus the running mean"""
    x = np.log(w + 0.05 * w[w > 0].mean())
    k = np.ones(2 * span + 1)
    m = np.convolve(x, k, "same") / np.convolve(np.ones(len(x)), k, "same")
    r = x - m
    return np.clip(r / (r.std() + 1e-9), -4, 4)
