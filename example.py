"""Generate a synthetic alpine test tile with a branching crest and a snow prior."""

import numpy as np

y, x = np.mgrid[-128:129, -128:129] * 8.0
ridge = x - 120 * np.sin(y / 310)
height = 5600 - 0.65 * np.abs(ridge) - 0.23 * np.abs(y)
spur = 5510 - 0.54 * np.abs(x + y) - 0.31 * np.abs(y)
height = np.maximum(height, spur) + 60 * np.cos(x / 130) * np.sin(y / 92)
snow = np.clip((height - 5290) / 190, 0, 1)
for name, data in [("demo.npy", height), ("snow.npy", snow)]:
    with open(name, "xb") as f:
        np.save(f, data.astype("f4"))
