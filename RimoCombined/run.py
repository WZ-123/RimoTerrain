"""Run each stage in a separate process. All terrain coordinates increase from south to north."""

import sys, subprocess, json, hashlib
from pathlib import Path
import numpy as np
from RimoCombined import geometry as g
from ridge_relief import blur, smooth

T = g.work()
SRC = Path(__file__).resolve().parent


def digest(f):
    h = hashlib.sha256()
    with open(f, "rb") as fp:
        for chunk in iter(lambda: fp.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(file, obj):
    def serialize(x):
        return x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)

    file.write_text(json.dumps(obj, default=serialize, allow_nan=False) + "\n")


def initialize():
    expected = {
        "relief.npz": "e7b3d70836c086951ceb3aca60004c7af73f6dce443673d488789f3a956ada5f",
        "branch-flow.npz": "08ee1528d3bc10c7a11ed6c438697f09002df87389af791c6d7f88e075152409",
        "angles.json": "b620eeb02db344d80ad194f9e287adb26ac22b4bf933906f9d80567ed2d7627d",
    }
    for name, sha in expected.items():
        if digest(g.DST / name) != sha:
            raise ValueError(f"Checksum mismatch for {name}")
    with np.load(T / "input.npz") as data:
        base, snow, mask = [data[k] for k in ("base", "snow", "mask")]
    missing = mask > 0
    z = base - 5500
    slope = np.hypot(*np.gradient(blur(z, 3.0), 8.0))
    tip = blur(z, 2.0) - blur(z, 8.0)
    activity = smooth((slope - 0.12) / 0.48 + 0.92 * smooth((abs(tip) - 2.5) / 17.0))
    np.savez(
        T / "site.npz",
        base=base,
        snow=snow,
        mask=mask,
        missing=missing,
        activity=activity,
        cap=snow * smooth((0.85 - slope) / 0.45),
        tip=tip,
        slope=slope,
    )
    for k in ["peaks", "flanks", "spurs", "riblets", "runoff"]:
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-dynamiclib",
                "-fmodules-cache-path=" + str(T / "cache"),
                str(SRC / (k + ".cpp")),
                "-o",
                str(T / (k + ".dylib")),
            ],
            check=True,
        )


def refine():
    g.geometry(0)
    c = g.controls(g.site())
    z, paths = g.optimized(0, c)
    np.save(T / "fine30.npy", z)
    save(T / "connections0.json", paths)
    print("summit connections", len(paths), flush=True)


def combine():
    c = g.controls(g.site())
    guide, q, links = g.propose(0, c)
    np.savez(T / "tree0.npz", guide=guide, q=q)
    save(T / "links0.json", links)
    print("branch counts", np.bincount([v["level"] for v in links]), flush=True)
    z = next(g.variants(0, c, combined_only=True))
    np.save(T / "combined.npy", z)


def stage(what):
    if what == "init":
        return initialize()
    g.setup()
    if what in ["first", "second"]:
        from RimoCombined import net

        return getattr(net, what)()
    if what == "refine":
        return refine()
    if what == "combine":
        return combine()
    raise ValueError(what)


if __name__ == "__main__":
    stage(sys.argv[1])
