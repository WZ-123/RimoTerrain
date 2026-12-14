"""Learned mountain relief and continuous grid processing. Grid rows increase northward.
The velocity, shape controls and branch tracer are from the accepted Rimo combination.
The caller supplies a domain mask, real snow prior, measured base and fixed random seed.
"""

import numpy as np
from scipy import ndimage as nd


def blur(z, s):
    return nd.gaussian_filter(
        z, s, axes=(z.ndim - 2, z.ndim - 1), mode="nearest", truncate=3.0
    )


def smooth(p):
    q = np.clip(p, 0, 1)
    return q * q * (3 - 2 * q)


def guide(z, snow):
    b = blur(z, 0.8)
    c = blur(b, 3.5)
    d = blur(c, 5.5)
    y, x = np.gradient(b, axis=(-2, -1))
    yy, xy = np.gradient(y, axis=(-2, -1))
    xx = np.gradient(x, axis=-1)
    return (
        np.stack(
            [
                x / 4.0,
                y / 4.0,
                xx / 0.66,
                yy / 0.66,
                xy / 0.44,
                (b - c) / 4.0,
                (c - d) / 7.0,
                np.hypot(x, y) / 3.0 - 1.0,
                blur(snow.astype("f4") / 127.5 - 1.0, 2.25),
            ],
            -1,
        )
        .clip(-5, 5)
        .astype("f4")
    )


def random_field(rng, shape):
    z = rng.standard_normal(shape, dtype=np.float32)
    field = 0.12 * z
    for sigma, amplitude in [(1.0, 0.32), (2.7, 0.66), (5.4, 0.6)]:
        a = rng.standard_normal(shape, dtype=np.float32)
        field += blur(a, sigma) * (3.53 * sigma * amplitude)
    return field
