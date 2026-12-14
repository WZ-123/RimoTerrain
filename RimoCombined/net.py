"""Fixed model replay. Apply each network to overlapping windows of the same global random field."""

from pathlib import Path
import numpy as np
from ridge_velocity import Relief, Landform, mx, integrate
from ridge_relief import blur, smooth, guide, random_field
from RimoCombined import geometry as g


def solve(net, c, n, steps=12):
    a = mx.array(n[None, ..., None])
    b = mx.array(c[None])

    def v(x, u):
        return net(x, b, mx.array([[[[float(u)]]]]))

    for j in range(steps):
        k = v(a, j / steps)
        if j + 1 == steps:
            a = a + k / steps
        else:
            a = a + v(a + k * (0.5 / steps), (j + 0.5) / steps) / steps
        mx.eval(a)
    return np.array(a)[0, :, :, 0]


def tiled(net, c, noise, *, small=False, heads=False):
    n = len(c)
    assert c.shape == (n, n, 9) and noise.shape == (n, n)

    def infer(c1, z):
        if not heads:
            return (solve(net, c1, z, 10 if small else 12) * (2.5 if small else 1.0),)
        h, r = integrate(net, c1[None], z[None])
        return h[0], r[0]

    side = min(n, 905 if small else 1152)
    if n == side:
        return infer(c, noise)
    stride = 699 if small else 960
    to = n - side
    loc = np.linspace(0, to, int(np.ceil(to / stride)) + 1).astype(int)
    k = np.arange(side, dtype="f4")

    def win(x):
        m = smooth((k - 30.0) / 125.0)
        return (m if x else np.ones_like(k)) * (m[::-1] if x < to else 1.0)

    den = np.zeros((n, n), "f4")
    outputs = [np.zeros_like(den)]
    if heads:
        outputs.append(np.zeros((n, n, 5), "f4"))
    for y in loc:
        for x in loc:
            s = np.s_[y : y + side, x : x + side]
            w = win(y)[:, None] * win(x)[None, :]
            for out, q in zip(outputs, infer(c[s], noise[s])):
                out[s] += q * (w if q.ndim == 2 else w[..., None])
            den[s] += w
        print("inference row", int(y), int(to), flush=True)
    assert den.min() > 0.5
    for grid in outputs:
        grid /= den if grid.ndim == 2 else den[..., None]
    return outputs


def first(i=0):
    t = g.work()
    b = g.site()
    net = Relief()
    net.load_weights(str(g.DST / "relief.npz"))
    net.eval()
    net = mx.compile(net)
    for f in [4, 2]:
        z = blur((b["base"] - 5500.0) / f, 3.35 * f)[::f, ::f]
        c = guide(z, b["snow"][::f, ::f] * 255.0)
        for seed in g.SEEDS:
            noise = random_field(np.random.default_rng(seed + f * 830), z.shape)
            v = tiled(net, c, noise)[0] * 5.0 * f
            assert np.isfinite(v).all()
            np.save(t / f"s{f}-{seed}.npy", v)
            print("rough", f, seed, flush=True)
        mx.clear_cache()
    low = g.rough(b, i)[0]
    c = guide(blur(low, 3.35), b["snow"] * 255.0)
    noise = random_field(np.random.default_rng(g.SEEDS[i] + 830), low.shape)
    np.save(t / f"gen8-{i}.npy", tiled(net, c, noise)[0] * 5.0)
    mx.clear_cache()
    high = g.zoom(g.base8(i)[0])
    c = guide(blur(high * 2.0, 3.35), g.zoom(b["snow"]) * 255.0)
    noise = random_field(np.random.default_rng(g.SEEDS[i] + 415), high.shape)
    np.save(t / f"gen4-{i}.npy", tiled(net, c, noise, small=True)[0])
    mx.clear_cache()


def second(i=0):
    net = Landform()
    net.load_weights(str(g.DST / "branch-flow.npz"))
    net.eval()
    net = mx.compile(net)
    z = g.surface(30 + i)[::2, ::2] - 5500.0
    s = g.site()["snow"]
    start = blur(z, 1.22)
    stack = {}
    for f in [4, 2, 1]:
        low = blur(start, 3.35 * f)[::f, ::f] / f
        c = guide(low, s[::f, ::f] * 255.0)
        noise = random_field(np.random.default_rng(g.SEEDS[i] + 830 * f), low.shape)
        y, h = tiled(net, c, noise, heads=True)
        field = g.expand(y, f) * (5.0 * f)
        residual = field - (start - blur(start, 4.5 * f))
        start += ({4: 0.24, 2: 0.39, 1: 0.57}[f]) * (residual - blur(residual, 5.5 * f))
        stack["relief" + str(f)] = field
        stack["hints" + str(f)] = h.astype("f4")
        mx.clear_cache()
    assert all(np.isfinite(x).all() for x in stack.values())
    np.savez(g.work() / f"guidance{i}.npz", **stack)
