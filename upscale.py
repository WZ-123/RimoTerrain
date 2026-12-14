"""Upsample a square 8 m elevation grid to 4 m with the Rimo models."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent


def grid(path):
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.dtype.kind not in "fiu":
        raise ValueError(f"{path}: expected a real numeric .npy array")
    data = np.ascontiguousarray(data, dtype=np.float32)
    if data.ndim != 2 or data.shape[0] != data.shape[1] or len(data) < 128:
        raise ValueError("Expected a square grid at least 128 nodes wide")
    if not np.isfinite(data).all():
        raise ValueError("Fill missing DEM values before processing")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dem", type=Path, help="South-to-north rows, metres, 8 m spacing"
    )
    parser.add_argument("output", type=Path, help="New .npy file")
    parser.add_argument(
        "--snow", type=Path, help="Snow coverage from 0 to 1 on the DEM grid"
    )
    args = parser.parse_args()
    if args.output.suffix != ".npy" or args.output.exists():
        parser.error("Choose a new .npy output path")
    base = grid(args.dem)
    snow = grid(args.snow) if args.snow else np.zeros_like(base)
    if snow.shape != base.shape or snow.min() < 0 or snow.max() > 1:
        parser.error("Snow must match the DEM and contain values in [0, 1]")
    with tempfile.TemporaryDirectory(prefix="rimo-") as tmp:
        work = Path(tmp)
        np.savez(work / "input.npz", base=base, snow=snow, mask=np.ones_like(base))
        for stage in ("init", "first", "refine", "second", "combine"):
            print(stage, flush=True)
            subprocess.run(
                [sys.executable, "-m", "RimoCombined.run", stage],
                cwd=ROOT,
                env={**os.environ, "TMP_V": tmp},
                check=True,
            )
        result = np.load(work / "combined.npy")
        side = 2 * len(base) - 1
        if result.shape != (side, side) or not np.isfinite(result).all():
            raise RuntimeError("Unexpected output dimensions or nonfinite heights")
        with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".npy") as out:
            np.save(out, result)
            out.flush()
            os.link(out.name, args.output)
    print(f"{args.output}: {side} x {side}, {result.min():.1f} to {result.max():.1f} m")


if __name__ == "__main__":
    main()
