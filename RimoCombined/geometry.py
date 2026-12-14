"""The three Rimo generation stages, in the order used for sample A of the accepted combination.
All intermediate grids and native CPU libraries live in a per-run directory. No viewer or training imports.
One domain per worker process. N counts coarse nodes, fine grids have 2*N-1 nodes.
"""

import ctypes, heapq, os, json
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.fft import dctn, idctn
from scipy.spatial import cKDTree
from math import sin, cos, atan2
from ridge_relief import blur, smooth, guide, random_field

SEEDS = [8123, 1307, 4161]
X = Y = 0
DST = Path(__file__).resolve().parents[1] / "weights"


def read(path):
    return json.loads(path.read_bytes())


def work():
    return Path(os.environ["TMP_V"]).resolve(strict=True)


def surface(i):
    return np.load(work() / f"fine{i}.npy", mmap_mode="r")


def site():
    return dict(np.load(work() / "site.npz"))


def setup():
    global N
    N = len(np.load(work() / "site.npz")["base"])


# rimo-generative-20261213/synthesize.py
def expand(a, f):
    if f == 1:
        return a
    y, x = np.mgrid[:N, :N].astype("f4") / f
    return nd.map_coordinates(a, [y, x], order=3, mode="nearest")


# rimo-generative-20261213/cascade.py
def rough(g, index):
    t = work()
    base = g["base"] - 5500
    active = blur(g["activity"], 2.5)
    # distinguish a level crest between two steep flanks from an entire smooth snow shoulder
    steep = smooth((blur(g["slope"], 5.5) - 0.41) / 0.37)
    protect = blur(g["cap"], 4.0) * (1.0 - steep)
    w = (0.06 + 0.94 * active) * (1.0 - 0.86 * protect)
    d = np.zeros_like(base)
    for f, ma, sa in [(4, 0.11, 0.75), (2, 0.12, 0.87)]:
        raw = np.stack([np.load(t / f"s{f}-{seed}.npy") for seed in SEEDS])
        m = raw.mean(0)
        dt = expand(ma * m + sa * (raw[index] - m), f)
        d += dt - blur(dt, 11 * f)
    return blur(base, 0.82) + w * 37.0 * np.tanh(d / 37.0), protect, active, steep


def base8(index):
    t = work()
    g = dict(np.load(t / "site.npz"))
    low, protect, active, steep = rough(g, index)
    v = np.load(t / f"gen8-{index}.npy")
    target = v - (low - blur(low, 4.5))
    new = low + (0.16 + 0.81 * active) * (0.96 - 0.67 * protect) * (
        target - blur(target, 5.0)
    )
    return new, active, steep, protect, g


def zoom(z):
    return nd.zoom(z, 2.0 - 1.0 / len(z), order=3, mode="nearest")


# rimo-generative-20261213/relief.py
def along(q, z, steps):
    fn = ctypes.CDLL(str(work() / "flanks.dylib")).align
    P = ctypes.c_void_p
    fn.argtypes = [ctypes.c_int, P, P, P, P, ctypes.c_int]
    fn.restype = None
    y, x = np.gradient(z, 4.0)
    out = np.zeros_like(q)
    assert q.flags.c_contiguous and z.flags.c_contiguous and q.shape == z.shape
    fn(len(q), q.ctypes.data, x.ctypes.data, y.ctypes.data, out.ctypes.data, steps)
    return out


def geometry(index):
    base, active, steep, protect, g = base8(index)
    t = work()
    low = zoom(base)
    detail = np.load(t / f"gen4-{index}.npy")
    w = zoom((0.15 + 0.85 * active) * (1.0 - 0.90 * protect))
    diff = detail - (low - blur(low, 4.5))
    smooth_snow = zoom(g["snow"]) * (
        1.0 - smooth((blur(np.hypot(*np.gradient(low, 4.0)), 6.0) - 0.52) / 0.50)
    )
    z = low + w * (0.89 - 0.45 * smooth_snow) * (diff - blur(diff, 5.0))
    rng = np.random.default_rng(7441 + SEEDS[index])
    exposure = blur(np.hypot(*np.gradient(blur(z, 2.0), 4.0)), 2.5)
    rock = (
        (0.04 + 0.96 * smooth((exposure - 0.38) / 0.53))
        * w
        * (0.77 - 0.58 * smooth_snow)
    )
    for sig, distance, amplitude in [(3.6, 20, 1.48), (1.8, 12, 0.86), (0.78, 5, 0.44)]:
        q = rng.standard_normal(z.shape, dtype="f4")
        field = blur(q, sig) - blur(q, 2.65 * sig)
        v = along(field, blur(z, sig * 1.4), distance)
        v -= blur(v, 3.5 * sig)
        val = np.tanh(v / (2.0 * float(v.std())))
        z += amplitude * 2.0 * rock * (val + 0.28 * val**2 - 0.052)
    # Resolve convex breaks, suppress isolated high and low points.
    crest = np.maximum(z - blur(z, 4.8), 0.0)
    z += w * (
        0.30 * np.maximum(z - blur(z, 1.55), 0.0).clip(0.0, 3.6)
        + 0.42 * crest.clip(0.0, 14.0)
    )
    # Do not leave isolated holes or gravel on a shoulder.
    z -= 0.16 * (z - blur(z, 0.85)) * (1.0 + smooth_snow)
    footprint = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
    ref = zoom(g["base"] - 5500.0)
    mask = nd.zoom(g["mask"], 2.0 - 1.0 / N, order=1)
    z = ref + mask * (z - ref)
    for sign in (1.0, -1.0):
        rim = nd.maximum_filter(sign * z, footprint=footprint)
        z -= sign * np.maximum(0.0, sign * z - rim - 1.55) * (mask > 0)
    assert np.isfinite(z).all()
    # Keep narrow convex crests. Damp the excess of short-wavelength relief on broad faces.
    stronger = z + 5500.0
    if index == 0:
        np.save(t / "fine5.npy", stronger)
    spine = smooth((blur(z, 1.25) - blur(z, 10.0) - 7.0) / 15.0)
    z -= (0.64 - 0.40 * spine) * mask * (z - blur(z, 3.2))
    result = z + 5500.0
    assert np.array_equal(result[::2, ::2][~g["missing"]], g["base"][~g["missing"]])
    np.save(t / f"fine{index}.npy", result)
    if (mask > 0.99).any():
        print(
            index,
            "range",
            np.percentile((z - ref)[mask > 0.99], [0.1, 1, 50, 99, 99.9]),
        )


# rimo-generative-20261213/measure.py
def peaks(z):
    a = np.ascontiguousarray(z, dtype="f4")
    assert a.shape[0] == a.shape[1]
    result = np.zeros_like(a)
    fn = ctypes.CDLL(str(work() / "peaks.dylib")).peaks
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None
    fn(len(a), a.ctypes.data, result.ctypes.data)
    return result


# rimo-aretes-20261213/pilot.py
def gradient(a, m=4.0):
    return np.hypot(*np.gradient(a, m))


# rimo-aretes-20261213/diagnose.py
def at(z, y, x):
    return nd.map_coordinates(z, [y, x], order=1, mode="nearest")


def curves(z, sigma, step):
    g = blur(z - 5500.0, sigma / step)
    y, x = np.gradient(g, step)
    yy, xy = np.gradient(y, step)
    xx = np.gradient(x, step, axis=1)
    radius = np.hypot(yy - xx, 2 * xy)
    theta = 0.5 * np.arctan2(-2 * xy, yy - xx)
    return (
        g,
        y,
        x,
        0.5 * (radius - xx - yy),
        -0.5 * (radius + xx + yy),
        np.sin(theta),
        np.cos(theta),
    )


# rimo-aretes-20261213/shape.py
def flow(q, z, length, bias=1.5, step=1.6):
    fn = ctypes.CDLL(str(work() / "spurs.dylib")).transport
    P = ctypes.c_void_p
    I = ctypes.c_int
    F = ctypes.c_float
    fn.argtypes = [I, P, P, P, P, I, F, F]
    fn.restype = None
    y, x = np.gradient(z, 4.0)
    a = np.ascontiguousarray(q, "f4")
    out = np.empty_like(a)
    assert len(a) == a.shape[1] and y.dtype == x.dtype == np.float32
    fn(
        len(a),
        a.ctypes.data,
        x.ctypes.data,
        y.ctypes.data,
        out.ctypes.data,
        length,
        bias,
        step,
    )
    return out


def controls(g):
    b = g["base"] - 5500.0
    s = g["snow"]
    mask = g["mask"]
    slope = gradient(blur(b, 3.0), 8.0)
    convex = blur(b, 2.0) - blur(b, 8.0)
    local = blur(slope, 5.0)
    # Lock broad, gentle, snow-covered shoulders; distinguish them from steep snow arêtes.
    soft = (s > 0.9) & (slope < 0.45) & (convex > 4.0) & (local < 0.59)
    far = smooth((nd.distance_transform_edt(~soft) - 0.75) / 6.0).astype("f4")
    snow = smooth((s - 0.54) / 0.36) * smooth((0.71 - local) / 0.17)
    activity = smooth((local - 0.18) / 0.38) * (0.03 + 0.97 * far * (1.0 - 0.98 * snow))
    high = smooth((convex - 16.0) / 12.0) * smooth((local - 0.49) / 0.16)
    w = np.maximum(np.minimum(far, activity), high) * mask

    def interp(v):
        return nd.zoom(v, 2.0 - 1.0 / N, order=1)

    return dict(
        weight=interp(w),
        activity=interp(activity),
        soft=soft,
        mask=interp(mask),
        grade=interp(local),
        snow=interp(s),
        tip=interp(convex),
    )


def recover(z, dy, dx, scale=14.0):
    # Screened Poisson. The target gradient and its finite-volume divergence share the same faces.
    div = np.zeros_like(z)
    for axis, delta in enumerate([dy, dx]):
        d = np.moveaxis(delta, axis, 0)
        f = 0.5 * (d[1:] + d[:-1])
        v = np.moveaxis(div, axis, 0)
        v[1:] += f
        v[:-1] -= f
    l = 4 * np.sin(np.arange(len(z), dtype="f4") * (np.pi / (2 * len(z)))) ** 2
    d = dctn(div, type=2, norm="ortho", workers=4)
    d /= l[:, None] + l[None, :] + 1.0 / scale**2
    return idctn(d, type=2, norm="ortho", workers=4)


def edge(z, r, gain=1.1):
    # Sharpen the change of slope across a ridge, then project the field to a surface.
    q = blur(z, max(0.72, r * 0.13))
    y, x = np.gradient(q)
    my = blur(y, r)
    mx = blur(x, r)
    sd = np.sqrt(np.maximum(0.0001, blur(x * x + y * y, r) - my * my - mx * mx))
    vy = y - my
    vx = x - mx
    n = np.sqrt(vy * vy + vx * vx + (0.115 * sd + 0.032) ** 2)
    rate = np.clip(sd * gain / n - 1.0, -0.19, 5.8)
    return recover(z, rate * vy, rate * vx, r * 1.5)


def finish(z, v, c):
    w = c["weight"]
    new = z + np.tanh((v - z) / 38.0) * 38.0 * w
    return new


# rimo-aretes-20261213/ridgeline.py
def runnels(slope, steps, seed=80, inertia=0.50):
    fn = ctypes.CDLL(str(work() / "runoff.dylib")).runoff
    P = ctypes.c_void_p
    I = ctypes.c_int
    F = ctypes.c_float
    fn.argtypes = [I, P, P, P, I, F, I]
    fn.restype = None
    y, x = np.gradient(slope, 4.0)
    a = np.empty_like(y)
    assert (
        a.dtype == np.float32
        and a.flags.c_contiguous
        and y.flags.c_contiguous
        and x.flags.c_contiguous
    )
    fn(len(a), x.ctypes.data, y.ctypes.data, a.ctypes.data, steps, inertia, seed)
    return a


def channel(z, scale, steps, seed=80, inertia=0.50):
    q = blur(z, scale)
    u = runnels(q, steps, seed, inertia)
    r = blur(u, max(0.66, scale * 0.49)) / steps
    val = np.log(0.29 + r)
    return blur(val, scale * 2.65) - val


def layer(z, scale, seed, turn=0.8):
    fn = ctypes.CDLL(str(work() / "riblets.dylib")).ribs
    P = ctypes.c_void_p
    I = ctypes.c_int
    F = ctypes.c_float
    fn.argtypes = [I, P, P, P, F, I, F]
    fn.restype = None
    y, x = np.gradient(blur(z, scale * 0.115), 4.0)
    a = np.empty_like(y)
    assert (
        a.dtype == np.float32
        and a.flags.c_contiguous
        and y.flags.c_contiguous
        and x.flags.c_contiguous
    )
    fn(len(a), x.ctypes.data, y.ctypes.data, a.ctypes.data, scale, seed, turn)
    return a


def cascade(v, c, k, seed=42841):
    z = v.copy()
    rough = (0.28 + 0.72 * smooth((gradient(blur(z, 3.5)) - 0.48) / 0.55)) * (
        0.15 + 0.85 * c["weight"]
    )
    w = 0.85 + 0.15 * smooth((c["tip"] + 5.0) / 10.0)
    for n, (l, amp) in enumerate([(18.0, 3.36), (9.4, 1.82), (4.9, 0.87), (2.8, 0.42)]):
        d = layer(z, l, seed + n * 53, 1.02)
        d -= blur(d, l * 0.65)
        val = d + 0.22 * (d * d - 0.45)
        z += w * k * amp * rough * val
    return z


def planar(v, scale=4.7, length=11.0, power=1.0):
    # Penalize positive convexity in the second principal direction on a steep slope.
    # Solve a screened biharmonic equation to change the Hessian in least squares.
    z = blur(v, scale)
    y, x = np.gradient(z)
    yy, xy = np.gradient(y)
    xx = np.gradient(x, axis=1)
    r = np.hypot(yy - xx, 2.0 * xy)
    a = 0.5 * (-yy - xx + r)
    b = 0.5 * (-yy - xx - r)
    # For equal eigenvalues, taper continuously to a circular weight.
    side = smooth((np.hypot(x, y) / 4.0 - 0.26) / 0.46)
    u = side * np.maximum(0.0, b - 0.004) * smooth((a - 0.024) / 0.071) * power
    d = (yy - xx) / (r + 0.027)
    qxx = 0.5 * u * (1.0 - d)
    qyy = u - qxx
    qxy = u * (xy / (r + 0.027))
    rhs = np.zeros_like(z)
    for axis, q in enumerate([qyy, qxx]):
        f = np.moveaxis(q, axis, 0)
        g = np.moveaxis(rhs, axis, 0)
        g[1:] += f[:-1] - f[1:]
        g[:-1] += f[1:] - f[:-1]
    rhs += 2.0 * np.gradient(np.gradient(qxy, axis=1), axis=0)
    l = 4 * np.sin(np.arange(len(v), dtype="f4") * (np.pi / (2 * len(v)))) ** 2
    f = dctn(rhs, type=2, norm="ortho", workers=4)
    f /= (l[:, None] + l[None, :]) ** 2 + length ** (-4)
    return idctn(f, type=2, norm="ortho", workers=4)


def extend(z, pts=(18, 11, 7)):
    low = blur(z, 12.0)
    mid = blur(z, 4.7)
    high = blur(z, 1.4)
    d1 = flow(mid - low, blur(z, 7.0), pts[0], 1.42, 1.65)
    d2 = flow(high - mid, blur(z, 4.1), pts[1], 1.74, 1.45)
    d3 = flow(z - high, blur(z, 1.8), pts[2], 1.46, 1.1)
    return blur(low + 1.16 * d1 + 1.12 * d2 + 1.25 * d3, 0.88)


def compute(z, c, seed=42841):
    v = extend(z)
    for scale, p in [(11.0, 1.12), (5.0, 1.1), (2.0, 1.08)]:
        v += edge(v, scale, p)
    v = cascade(v, c, 0.73, seed)
    for r, L in [(5.5, 12.5), (2.6, 7)]:
        v += planar(v, r, L, 2.45)
    return v


def bends(z, c, k):
    # Only one family of shorter, curving ribs per location. Give steep, exposed areas more relief.
    z = z.copy()
    g = gradient(blur(z, 3.4))
    slope = smooth((g - 0.53) / 0.48)
    rocky = 1.0 - c["snow"] * 0.54 + 0.48 * smooth((g - 0.87) / 0.55) * c["snow"]
    w = slope * rocky * c["weight"]
    for i, (sigma, hops, depth, L, amp) in enumerate(
        [
            (3.3, 22, 2.6, 14.5, 1.25),
            (1.32, 12, 1.12, 7.4, 0.92),
            (0.75, 6, 0.47, 3.7, 0.55),
        ]
    ):
        f = layer(z, L, 77841 + i, 1.48)
        g = channel(z + amp * f, sigma, hops, seed=8314 + i)
        z += k * w * (depth * g + amp * f * 0.8)
    return z


# rimo-aretes-20261213/saddles.py
def connect(z, h, x, y, tip):
    # Find a short, high path to taller ground. Avoid narrow descents away from a divide.
    n = len(z)
    start = (y, x)
    low = z[y, x] - h[y, x] - 1.45
    high = z[y, x] + 3.0
    cost = {start: 0.0}
    prev = {}
    q = [(0.0, y, x)]
    while q:
        cur, j, i = heapq.heappop(q)
        if cost[j, i] < cur:
            continue
        if z[j, i] >= high:
            path = []
            while (j, i) != start:
                path.append((j, i))
                j, i = prev[j, i]
            path.append(start)
            return np.array(path[::-1], "f4")
        if abs(x - i) > 90 or abs(y - j) > 90 or min(j, i) < 1 or max(j, i) >= n - 1:
            continue
        for dy, dx, d in (
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, 1.414),
            (-1, 1, 1.414),
            (1, -1, 1.414),
            (1, 1, 1.414),
        ):
            a, b = j + dy, i + dx
            if z[a, b] < low:
                continue
            nd = (
                cur
                + d * (1.0 + 0.055 * max(0.0, 16.0 - float(tip[a, b])))
                + 0.18 * abs(float(z[a, b] - z[j, i]))
            )
            if nd >= cost.get((a, b), 1.0e20):
                continue
            cost[a, b] = nd
            prev[a, b] = (j, i)
            heapq.heappush(q, (nd, a, b))
    return None


def fit(z, c):
    g = blur(z, 2.0)[::2, ::2]
    h = peaks(g)
    tip = g - blur(g, 5.5)
    w = c["weight"][::2, ::2]
    q = np.zeros(z.shape, "f4")
    paths = []
    ys, xs = np.where((w > 0.36) & (h >= 3.0) & (h < 115.0))
    for y, x in zip(ys, xs):
        trace = connect(g, h, x, y, tip)
        if trace is None or len(trace) < 5:
            continue
        # Subcell-smoothed geodesic and a short extension over the outside flank.
        t = np.cumsum(np.r_[0.0, np.hypot(*np.diff(trace, axis=0).T)]) * 2.0
        d = np.arange(0.0, t[-1] + 0.1, 0.6)
        py, px = [
            nd.gaussian_filter1d(np.interp(d, t, a * 2.0), 2.3, mode="nearest")
            for a in trace.T
        ]
        length = d[-1]
        strength = float(smooth((h[y, x] - 2.0) / 9.0)) * (
            0.7 + 0.3 * smooth((tip[y, x] - 4.0) / 16.0)
        )
        if strength < 0.075:
            continue
        n = len(z)
        ct = min(len(d) - 1, 8)
        ty = py[ct] - py[0]
        tx = px[ct] - px[0]
        size = np.hypot(tx, ty)
        ty /= size
        tx /= size
        pad = np.arange(-17.0, 0.0, 0.6)
        py = np.r_[py[0] + pad * ty, py]
        px = np.r_[px[0] + pad * tx, px]
        s = np.r_[pad, d]
        # Connect the saddle at lower gain than the head. A short slope leads out from the summit.
        radius = 15.0 + 3.0 * strength
        peak = 8.0 + min(8.0, 0.34 * float(h[y, x]))
        uplift = (
            strength
            * peak
            * (0.43 + 0.57 * np.exp(-abs(s) / 8.0))
            * smooth((length - s) / min(20.0, length * 0.7))
            * smooth((s + 17.0) / 15.0)
        )
        # Swept distance to a segment projected on the centreline, no additive stacking at joins.
        y0 = max(0, int(py.min() - radius - 2))
        y1 = min(n, int(py.max() + radius + 3))
        x0 = max(0, int(px.min() - radius - 2))
        x1 = min(n, int(px.max() + radius + 3))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype("f4")
        from scipy.spatial import cKDTree

        dist, idx = cKDTree(np.stack([py, px], 1)).query(np.stack([yy, xx], -1))
        edge = np.sqrt(dist * dist + 0.40) - 0.63
        add = uplift[idx] * np.maximum(0.0, 1.0 - edge / radius) ** 1.82
        q[y0:y1, x0:x1] = np.maximum(q[y0:y1, x0:x1], add)
        paths.append(
            dict(
                i=int(x + X),
                j=int(y + Y),
                link_m=round(float(length * 4.0), 1),
                relief_m=float(h[y, x]),
                weight=float(w[y, x]),
                line_8m=(trace + [Y, X]).round().astype("i4"),
            )
        )
    return blur(q, 0.52), paths


# rimo-aretes-20261213/crown.py
def crown(z, c, links, rate=1.0):
    out = np.zeros_like(z)
    ph = np.linspace(0.0, np.pi, 24, endpoint=False)
    for link in links:
        cy = 2 * (link["j"] - Y)
        cx = 2 * (link["i"] - X)
        if min(cy, cx, len(z) - cx, len(z) - cy) < 24:
            continue
        patch = z[cy - 5 : cy + 6, cx - 5 : cx + 6]
        j, i = np.unravel_index(np.argmax(patch), patch.shape)
        if max(abs(j - 5), abs(i - 5)) >= 5:
            continue
        y = cy + j - 5
        x = cx + i - 5
        if z[y, x] < z[y - 3 : y + 4, x - 3 : x + 4].max():
            continue

        # Locate the shallowest pair of opposite sides around the current summit.
        def profile(k):
            return at(z, y + np.sin(ph) * k, x + np.cos(ph) * k)

        sep = z[y, x] - 0.5 * (profile(-3.0) + profile(3.0))
        a = np.argmin(sep)
        angle = ph[a]
        head = min(10.0, max(0.0, (8.1 - float(sep[a])) * 2.2)) * smooth(
            (link["relief_m"] - 2.0) / 9.0
        )
        link.update(
            head_i4=x, head_j4=y, weak_drop_12m=float(sep[a]), head_m=float(head)
        )
        yy, xx = np.mgrid[-15:16, -15:16].astype("f4")
        u = xx * np.cos(angle) + yy * np.sin(angle)
        v = -xx * np.sin(angle) + yy * np.cos(angle)
        # Keep the roof broad in the direction where the side slopes are already steep.
        l = (
            0.82 * np.sqrt(u * u + 0.18)
            + 0.47 * np.sqrt(v * v + 0.18)
            + 0.26 * np.hypot(u, v)
        )
        f = head * rate * np.maximum(0.0, 1.0 - l / 9.6) ** 1.62
        sl = np.s_[y - 15 : y + 16, x - 15 : x + 16]
        out[sl] = np.maximum(out[sl], f)
    return blur(out, 0.46) * c["weight"]


def cap(z, ref, c):
    hood = np.ones((3, 3), bool)
    hood[1, 1] = False
    for sign in (1.0, -1.0):
        for _ in range(2):
            rim = nd.maximum_filter(sign * z, footprint=hood)
            z -= sign * np.maximum(0.0, sign * z - rim - 1.53) * (c["weight"] > 0)
    return np.where(c["weight"] > 0, z, ref)


def connect_ridges(z, v, c, k=1.0, head=1.0):
    rise, links = fit(v, c)
    raw = v + c["weight"] * rise * k
    raw += crown(raw, c, links, head)
    delta = raw - z
    raw = z + np.sign(delta) * (
        np.minimum(35.0, abs(delta))
        + 10.0 * np.tanh(np.maximum(0.0, abs(delta) - 35.0) / 10.0)
    )
    r = cap(raw, z, c)
    return r, links


# rimo-aretes-20261213/refine.py
def varied(z, v, k):
    # Perturb only the smaller relief bands, keeping the large-scale ridge in place.
    parent = blur(z, 14.0)
    gy, gx = np.gradient(parent, 4.0)
    strength = smooth((np.hypot(gx, gy) - 0.38) / 0.49)
    beta = blur(z, 5.5) - parent
    # Lateral displacement of the *relief bands only*, guided by multi-scale correlations.
    h = v - blur(v, 9.3)
    q = layer(z, 29.8, 50153, 1.68)
    dr = 0.36 * q + 0.45 * layer(z, 15.5, 13211, 2.41) + 0.68 * np.tanh(beta / 10.0)
    dy, dx = np.gradient(blur(z, 4.0), 4.0)
    norm = np.sqrt(0.16 + dx**2 + dy**2)
    u = (3.6 * dr + 1.3 * layer(z, 6.9, 4161, 2.2)) * strength * k
    y, x = np.mgrid[0 : len(z), 0 : len(z)].astype("f4")
    curled = at(h, y + u * dx / norm, x - u * dy / norm)
    # Vary the amount of mid-frequency detail coming from the pre-existing generation.
    join = 0.11 + 0.38 * smooth(0.52 + 0.32 * q - 0.21 * dr)
    handover = strength * k * join
    return v + 0.62 * (curled - h) + handover * ((z - blur(z, 8.0)) - h)


def taper(z, v, c):
    # Redistribute abrupt flanks over neighbours to prevent isolated slivers.
    for r, limit, gain in [(2.6, 1.48, 0.78), (1.12, 1.62, 0.65)]:
        y, x = np.gradient(v)
        size = np.maximum(0.001, np.hypot(x, y))
        delta = np.clip((size - 4.0 * limit) / size, 0.0, 0.55)
        v += recover(v, -y * delta, -x * delta, r * 1.5) * gain * c["weight"]
    return cap(v, z, c)


def optimized(i, c):
    z = surface(i) - 5500.0
    a = varied(z, compute(z, c, 42841), 0.60)
    base = finish(z, a, c)
    geometry, paths = connect_ridges(z, base, c, 0.99, 0.95)
    geometry = taper(z, bends(geometry, c, 0.68), c)
    terrain = geometry + 5500.0
    assert np.isfinite(terrain).all()
    assert np.array_equal(terrain[c["mask"] == 0], surface(i)[c["mask"] == 0])
    return terrain, paths


# rimo-branching-20261213/branches.py
def ups(a):
    return nd.zoom(a, 2.0 - 1.0 / N, order=1)


def directions(z, hints):
    low = blur(z, 2.35)
    gy, gx = np.gradient(low, 8.0)
    a, b = -gy, -gx
    # Align gentle turns with the ridge tangent. Ignore orientation guidance at near-flat points.
    u, v = hints[..., 1], hints[..., 2]
    tilt = 0.5 * np.arctan2(v, u)
    tx = -np.sin(tilt)
    ty = np.cos(tilt)
    k = (
        (a * ty + b * tx)
        * np.minimum(0.53, 0.87 * np.hypot(u, v))
        * smooth((hints[..., 0] + 0.15) / 0.8)
    )
    return a + k * ty, b + k * tx


def tree(z, c, h, seed):
    rng = np.random.default_rng(seed)
    raw = z.copy()
    z = blur(z, 1.16)
    w = c["weight"][::2, ::2]
    grad = gradient(blur(z, 2.8), 8.0)
    exposure = smooth((grad - 0.37) / 0.5) * w
    crown = blur(z, 2.0) - blur(z, 9.0)
    bump = z - blur(z, 3.7)
    # Seeds vary in strength and separation. A trough or flat slope terminates a branch.
    broken = blur(h[..., 4], 1.35)
    potential = (
        exposure
        * smooth((crown + 3.0) / 17.0)
        * (0.3 + 0.7 * smooth((bump - 0.4) / 8.0))
    )
    q = rng.standard_normal(z.shape, dtype="f4")
    potential *= np.clip(1.0 + blur(q, 3.2) * 2.8 + 0.37 * broken, 0.15, 2.6)
    j, i = np.where(
        (potential == nd.maximum_filter(potential, 17)) & (potential > 0.23)
    )
    layer = read(DST / "angles.json")
    prob = np.array(layer["counts"], float)
    prob /= prob.sum()
    forks = np.deg2rad(rng.choice(layer["angles"], size=len(i) * 4 + 10, p=prob))
    sy, sx = directions(raw, h)
    flow = np.arctan2(sy, sx)
    slopes = np.hypot(sy, sx)
    paths = []
    parent = np.zeros_like(z)
    child = parent.copy()
    small = parent.copy()

    def trace(y, x, heading, steps, kick):
        a = heading
        path = [(y, x)]
        δ = rng.uniform(-0.14, 0.14)
        for n in range(steps):
            r = int(y + 0.5)
            u = int(x + 0.5)
            if not (3 <= r < N - 3 and 3 <= u < N - 3):
                break
            if (
                grad[r, u] < 0.25
                or w[r, u] < 0.13
                or crown[r, u] < -18.0
                or bump[r, u] < -10.0
            ):
                break
            theta = float(flow[r, u]) + δ
            alpha = atan2(sin(theta - a), cos(theta - a))
            if abs(alpha) > 1.62 or slopes[r, u] < 0.14:
                break
            a += min(
                0.24, max(-0.24, alpha * (0.16 if n < 4 else 0.32))
            ) + kick * np.exp(-0.48 * n)
            nn = y + sin(a)
            xx = x + cos(a)
            if z[round(nn), round(xx)] > z[r, u] + 2.7:
                break
            y, x = nn, xx
            path.append((y, x))
        return np.array(path)

    def record(points, width, amp, level, owner):
        # Sample in arc-length before evaluating the relief on the 4 m mesh.
        count = len(points)
        idx = np.linspace(0, count - 1, 4 * count)
        q = np.stack(
            [
                nd.gaussian_filter1d(
                    np.interp(idx, np.arange(count), v), 2.2, mode="nearest"
                )
                for v in points.T
            ],
            1,
        )
        y, x = q.T
        span = width / 8.0
        y0 = max(0, int(y.min() - span - 1))
        x0 = max(0, int(x.min() - span - 1))
        y1 = min(N, int(y.max() + span + 2))
        x1 = min(N, int(x.max() + span + 2))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d, ix = cKDTree(q).query(np.stack((yy, xx), -1))
        s = idx[ix] / (count - 1)
        a = smooth(s / 0.23) * smooth((1.0 - s) / 0.42)
        d = np.sqrt(d * d + 0.076) - 0.275
        r = (
            span
            * (1.0 - 0.36 * s)
            * (0.9 + 0.1 * np.cos(s * 7.1 + rng.uniform(-3.0, 3.0)))
        )
        relief = a * amp * np.maximum(0.0, 1.0 - d / r) ** 1.53
        target = (parent, child, small)[level][y0:y1, x0:x1]
        np.maximum(target, relief, out=target)
        paths.append(
            dict(
                level=level,
                parent=owner,
                width_m=round(width, 1),
                amplitude_m=round(amp, 2),
                xy_m=np.round(points[:, ::-1] * 8.0, 1),
            )
        )
        return len(paths) - 1

    for j0, i0 in zip(j, i):
        if not (15 < j0 < N - 15 and 15 < i0 < N - 15):
            continue
        # A primary buttress and optional narrower branches. Daughter roots lie on their parent.
        heading = flow[j0, i0] + rng.uniform(-0.33, 0.33)
        main = trace(j0, i0, heading, int(rng.uniform(18, 46)), 0.0)
        if len(main) < 9:
            continue
        width = rng.uniform(42.0, 84.0)
        amp = rng.uniform(6.7, 14.8)
        root = record(main, width, amp, 0, -1)
        sign = int(rng.choice([-1, 1]))
        if len(main) < 12 or rng.random() > 0.56 + 0.32 * broken[j0, i0]:
            continue
        for k in range(1 + int(rng.random() < 0.53 and len(main) > 18)):
            offset = int((rng.uniform(0.20, 0.38) + 0.25 * k) * len(main))
            y, x = main[offset]
            δy, δx = main[offset + 1] - main[offset - 1]
            turn = sign * ((-1) ** k) * min(1.12, 0.54 * float(forks[root]))
            arm = trace(
                y, x, atan2(δy, δx) + turn, int(rng.uniform(10, 28)), turn * 0.13
            )
            if len(arm) < 6:
                continue
            ident = record(
                arm,
                width * rng.uniform(0.43, 0.72),
                amp * rng.uniform(0.45, 0.84),
                1,
                root,
            )
            if len(arm) > 12 and rng.random() < 0.59:
                u = int(len(arm) * 0.43)
                δy, δx = arm[u + 1] - arm[u - 1]
                tip = trace(
                    *arm[u],
                    atan2(δy, δx) - 0.96 * turn,
                    int(rng.uniform(8, 15)),
                    -0.14 * turn,
                )
                if len(tip) > 5:
                    record(tip, width * 0.35, amp * 0.43, 2, ident)
    relief = np.sqrt(parent**2 + child**2 + small**2)
    return relief - 0.94 * blur(relief, 5.2), paths


def propose(i, c):
    # Compute unmasked proposals so snow and rock switches can be compared independently.
    prior = surface(30 + i)[::2, ::2] - 5500.0
    stack = np.load(work() / f"guidance{i}.npz")
    guide = blur(prior, 0.76)
    for f, m in [(4, 0.45), (2, 0.77), (1, 0.98)]:
        field = stack["relief" + str(f)]
        diff = field - (guide - blur(guide, 4.5 * f))
        guide += m * (diff - blur(diff, 4.8 * f))
    h = stack["hints1"]
    q, links = tree(guide, c, h, 21634 + 11 * i)
    return guide, q, links


# rimo-branching-20261213/facets.py
def sweep(field, z, angle, count, bias, spacing):
    fn = ctypes.CDLL(str(work() / "spurs.dylib")).transport
    P = ctypes.c_void_p
    I = ctypes.c_int
    F = ctypes.c_float
    fn.argtypes = [I, P, P, P, P, I, F, F]
    fn.restype = None
    y, x = np.gradient(z, 4.0)
    a, b = np.cos(angle), np.sin(angle)
    dy = y * a + x * b
    dx = x * a - y * b
    out = np.zeros_like(field)
    for v in (dy, dx, field, out):
        assert v.dtype == np.float32 and v.flags.c_contiguous
    fn(
        len(field),
        field.ctypes.data,
        dx.ctypes.data,
        dy.ctypes.data,
        out.ctypes.data,
        count,
        bias,
        spacing,
    )
    return out


def facet(i, c, strength=0.56, turn=0.7):
    z = surface(30 + i) - 5500.0
    tree = np.load(work() / f"tree{i}.npz")
    h = np.load(work() / f"guidance{i}.npz")["hints1"]
    guide = zoom(tree["guide"])
    exposure = gradient(blur(z, 6.5))
    steep = smooth((exposure - 0.38) / 0.45)
    crest = smooth((blur(z, 1.4) - blur(z, 10.0) - 10.0) / 18.0)
    w = c["weight"] * steep * (1.0 - 0.97 * crest)
    change = guide - z
    relief = change - blur(change, 19.5)
    g = zoom(tree["q"])
    spread = ups(blur(h[..., 4], 1.55))
    texture = 0.50 + 0.50 * smooth((spread - 0.18) / 0.72)
    v = z + texture * relief * strength + 1.24 * g
    # Low-frequency steering field, measured on the new geometry.
    gy, gx = np.gradient(blur(v, 4.5), 4.0)
    dy, dx = np.gradient(blur(guide + g * 2.0, 3.8), 4.0)
    diff = np.arctan2(gx * dy - gy * dx, 0.15 + dy * gy + dx * gx)
    field = layer(v, 52.0, 6431, 2.65)
    turnfield = turn * np.tanh(
        0.91 * field + 0.58 * layer(v, 25.0, 930, 2.02) + 1.35 * diff
    )
    low = blur(v, 10.0)
    mid = blur(v, 3.6)
    v = 0.20 * v + 0.80 * (
        low
        + 1.12 * sweep(mid - low, blur(v, 6.0), turnfield, 11, 1.45, 1.45)
        + 1.22 * sweep(v - mid, blur(v, 2.8), turnfield, 6, 1.38, 1.21)
    )
    v += 0.77 * edge(v, 6.0, 1.19)
    v += 0.84 * edge(v, 2.5, 1.17)
    for rad, dist in [(5.5, 12.5), (2.4, 6.3)]:
        v += planar(v, rad, dist, 2.35)
    # Short rock breaks with hierarchy set by parent facets.
    for scale, amp, l in [(11.5, 1.12, 5651), (5.6, 0.76, 4624), (2.9, 0.30, 93216)]:
        f = layer(v, scale, l, 2.18)
        f = sweep(f, blur(v, scale * 0.34), turnfield, 4, 1.33, 1.0)
        v += amp * (f - blur(f, scale * 0.58))
    return w * (v - z)


# rimo-branching-20261213/details.py
def facets(i, c):
    z = surface(30 + i) - 5500.0
    spr = facet(i, c, 0.55, 1.12)
    v = z + spr
    # Shield crests, introduce fractures across the sides at progressively shorter wavelengths.
    exposure = gradient(blur(z, 4.0))
    steep = smooth((exposure - 0.34) / 0.61)
    high = blur(z, 1.55) - blur(z, 8.0)
    shield = smooth((high - 8.0) / 16.0)
    w = c["weight"] * steep * (1.0 - 0.84 * shield)
    h = np.load(work() / f"guidance{i}.npz")["hints1"]
    group = ups(blur(h[..., 4], 2.7))
    r = 0.80 + 0.30 * smooth((group - 0.18) / 0.67)
    temp = v.copy()
    for k, (step, amp, len0) in enumerate(
        [(14.4, 1.84, 7), (7.4, 1.18, 5), (3.65, 0.73, 4), (2.15, 0.27, 3)]
    ):
        raw = layer(temp, step, 75063 + 37 * k, 1.64)
        til = 0.55 * layer(temp, step * 3.8, 5804 + 16 * k, 2.46)
        line = sweep(raw, blur(temp, step * 0.23), til, len0, 1.42, 1.05)
        u = line - blur(line, step * 0.75)
        temp += r * (u + 0.46 * (u * u - 0.2)) * amp
    breaks = temp - v
    return spr, w, breaks


# rimo-branching-20261213/layers.py
def broken(i, z):
    # Where an incoming and outgoing rib meet, change the relative strength of smaller ridges.
    f = np.load(work() / f"guidance{i}.npz")["hints1"]
    bend = ups(blur(f[..., 4], 1.6))
    noise = layer(z, 29.0, 743, 3.02)
    rugged = smooth(0.18 + 0.81 * bend + 0.43 * noise)
    z0 = blur(z, 13.0)
    a = layer(z, 22.5, 421, 2.15)
    y, x = np.mgrid[: len(z), : len(z)].astype("f4")
    # A variable inclination of the short steps, correlated within each outcrop.
    u = z0 + 0.42 * x - 0.77 * y + 4.5 * a
    # Irregular intervals along the inclined coordinate, avoiding repeated contour bands.
    knots = np.random.default_rng(1843).normal(0.0, 1.0, 1801).astype("f4")
    band = (
        nd.map_coordinates(
            knots, [u / 20.0 + 900.0 + 0.38 * noise], order=3, mode="nearest"
        )
        * 1.21
    )
    band -= blur(band, 4.5)
    rub = layer(z, 4.2, 9421, 3.85)
    detail = (0.42 + 0.71 * rugged) * rub + 0.74 * rugged * band
    grain = layer(z, 2.36, 9734, 3.58)
    return rugged, detail + 0.55 * grain


# rimo-branching-20261213/terrain.py
def belt(i, c):
    b = site()["base"] - 5500.0
    snow = site()["snow"]
    u = surface(i)[::2, ::2] - 5500.0
    h = np.load(work() / f"guidance{i}.npz")["hints1"]
    slope = gradient(blur(b, 3.0), 8.0)
    avg = c["grade"][::2, ::2]
    tip = c["tip"][::2, ::2]
    # Sample both sides of the convex break, allowing snow to run farther down the milder side.
    q, _, _, a, bb, ny, nx = curves(u + 5500.0, 22.0, 8.0)
    y, x = np.mgrid[:N, :N].astype("f4")

    def flank(r):
        return q - at(q, y + ny * r, x + nx * r)

    left = flank(-9.0)
    right = flank(9.0)
    strong = smooth((np.minimum(left, right) - 20.0) / 35.0)
    asym = smooth((abs(left - right) - 12.0) / 47.0)
    near = (u - blur(u, 2.45)) / np.maximum(5.0, u - blur(u, 7.0))
    capform = smooth((0.47 - near) / 0.33)
    # The oriented average suppresses single pixels. A fully sharp high divide retains its top.
    axis = blur(0.5 * capform + 0.5 * np.clip(h[..., 3], 0.0, 1.0), 0.95)
    support = axis * 0.45 + 0.275 * (
        at(axis, y + 3 * nx, x - 3 * ny) + at(axis, y - 3 * nx, x + 3 * ny)
    )
    shield = (
        smooth((snow - 0.50) / 0.43)
        * smooth((0.89 - avg) / 0.28)
        * smooth((tip + 5.0) / 17.0)
    )
    bulk = smooth((0.79 - slope) / 0.37) * (0.70 + 0.30 * asym) * (0.95 - 0.61 * strong)
    wide = smooth((0.735 - avg) / 0.20)
    weight = shield * (0.16 + 0.84 * bulk) * (0.70 + 0.42 * support + 0.16 * capform)
    weight = np.maximum(weight, 0.83 * wide * shield)
    w = ups(blur(np.clip(weight, 0.0, 1.0), 1.35))
    active = np.minimum(1.0, c["weight"] * 6.0)
    # Distinct secondary summits need a narrow top even when the surface is snow-covered.
    guard = np.zeros((N, N), "f4")
    for r in read(work() / f"connections{i}.json"):
        yy, xx = r["j"] - Y, r["i"] - X
        guard[yy, xx] = 0.68 + 0.32 * smooth((r["relief_m"] - 3.0) / 12.0)
    guard = ups(np.minimum(1.0, blur(guard, 3.4) * (2.0 * np.pi * 3.4**2)))
    return np.minimum(1.0, 1.34 * w) * active * (1.0 - 0.64 * guard)


def spur(i, c):
    z = surface(30 + i) - 5500.0
    branch, weight, detail = facets(i, c)
    rugged, chip = broken(i, z + branch)
    fine = z - blur(z, 1.55)
    proposal = 0.91 * branch + weight * (
        1.23 * (0.60 + 0.65 * rugged) * detail + 0.34 * fine + 0.81 * chip
    )
    base = (cap(z + proposal, z, c) + 5500.0) - 5500.0
    # Retain the transverse bend at the top, without amplifying a second convexity on a cliff.
    backed = c["weight"] * smooth((c["grade"] - 0.27) / 0.32)
    crest = smooth((c["tip"] - 9.0) / 17.0)
    protect = ups(
        smooth((0.70 - gradient(blur(site()["base"] - 5500.0, 3.0), 8.0)) / 0.24)
    )
    wall = planar(base, 5.7, 12.8, 1.0)
    pinch = edge(base, 8.25, 1.12)
    corr = backed * (
        wall * 1.75
        + pinch * 1.05 * (0.22 + 0.78 * crest) * (1.0 - 0.93 * c["snow"] * protect)
        - 0.31 * (base - blur(base, 1.34))
    )
    return base - z + 8.0 * np.tanh(corr / 8.0)


def snowcap(i, c):
    z = surface(30 + i) - 5500.0
    old = surface(i) - 5500.0
    w = belt(i, c)
    # Reduce excess lift close to the transition. Preserve the curvature of the older snow surface.
    goal = 0.82 * blur(old, 2.6) + 0.18 * blur(z, 3.85)
    return w * (goal - z), w


def variants(i, c, gain=1.0, snow_gain=0.87, combined_only=False):
    z = surface(30 + i) - 5500.0
    b = spur(i, c) * gain
    s, w = snowcap(i, c)
    s *= snow_gain
    for change in (
        [b * (1.0 - w * snow_gain) + s]
        if combined_only
        else [b, s, b * (1.0 - w * snow_gain) + s]
    ):
        result = cap(z + change, z, c) + 5500.0
        assert np.array_equal(
            surface(30 + i)[c["weight"] == 0], result[c["weight"] == 0]
        )
        assert np.isfinite(result).all()
        yield result
