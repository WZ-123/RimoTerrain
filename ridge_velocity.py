"""Rimo conditional flow, inference only. MLX is not used in UE or in frame timing."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class Relief(nn.Module):
    def __init__(self):
        super().__init__()
        # No resampling paths or transposed convolutions. Preserve the phase of the terrain grid.
        self.start = nn.Conv2d(13, 32, 3, padding=1)
        self.layers = [
            nn.Conv2d(32, 32, 3, padding=d, dilation=d)
            for d in (1, 1, 2, 1, 3, 1, 2, 1, 1, 1)
        ]
        self.time = nn.Linear(3, 32 * 5)
        self.finish = nn.Conv2d(32, 1, 3, padding=1)

    def __call__(self, z, c, t):
        w = mx.concatenate(
            [t * 2.0 - 1.0, mx.sin(3.14159265 * t), mx.cos(3.14159265 * t)], -1
        )
        emb = self.time(w)
        h = self.start(
            mx.concatenate([z, c, mx.broadcast_to(w, (*z.shape[:-1], 3))], -1)
        )
        for i in range(5):
            u = nn.silu(h + 0.25 * emb[..., 32 * i : 32 * (i + 1)])
            h = h + 0.54 * self.layers[2 * i + 1](nn.silu(self.layers[2 * i](u)))
        return self.finish(nn.silu(h))


class Landform(Relief):
    def __init__(self):
        super().__init__()
        self.profile = nn.Conv2d(32, 5, 3, padding=1)

    def __call__(self, z, c, t):
        w = mx.concatenate(
            [t * 2.0 - 1.0, mx.sin(3.14159265 * t), mx.cos(3.14159265 * t)], -1
        )
        emb = self.time(w)
        h = self.start(
            mx.concatenate([z, c, mx.broadcast_to(w, (*z.shape[:-1], 3))], -1)
        )
        for i in range(5):
            u = nn.silu(h + 0.25 * emb[..., 32 * i : 32 * (i + 1)])
            h = h + 0.54 * self.layers[2 * i + 1](nn.silu(self.layers[2 * i](u)))
        u = nn.silu(h)
        return self.finish(u), self.profile(u)


def integrate(net, c, noise, nsteps=12):
    # Midpoint integration of the learned velocity. Auxiliary geometry read at the last interior step.
    z = mx.array(noise[..., None])
    ctx = mx.array(c)

    def v(x, u):
        tm = mx.broadcast_to(mx.array([[[[float(u)]]]]), (len(c), 1, 1, 1))
        return net(x, ctx, tm)

    for j in range(nsteps):
        k, aux = v(z, j / nsteps)
        if j + 1 == nsteps:
            z = z + k / nsteps
        else:
            z = z + v(z + k * (0.5 / nsteps), (j + 0.5) / nsteps)[0] / nsteps
        mx.eval(z)
    return np.array(z)[..., 0], (None if aux is None else np.array(aux))
