"""Réduit un modèle 3D Gaussian Splatting en supprimant les gaussiennes peu opaques."""
import argparse
import os
import time

import numpy as np
from plyfile import PlyData, PlyElement


def load_time_ms(path, repeats=10):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        PlyData.read(path, mmap=False)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def prune(src, dst, threshold):
    ply = PlyData.read(src, mmap=False)
    v = ply["vertex"].data
    # Le .ply 3DGS stocke l'opacité avant sigmoïde
    opacity = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
    kept = v[opacity > threshold]
    PlyData([PlyElement.describe(kept, "vertex")], text=ply.text,
            byte_order=ply.byte_order).write(dst)
    return len(v), len(kept)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threshold", type=float, default=0.10)
    a = ap.parse_args()
    if os.path.abspath(a.input) == os.path.abspath(a.output):
        raise SystemExit("--output doit être différent de --input")

    before, after = prune(a.input, a.output, a.threshold)
    print(f"Gaussiennes : {before} -> {after} ({100 * (after / max(before, 1) - 1):+.1f} %)")
    for name, path in [("Original", a.input), ("Élagué", a.output)]:
        print(f"{name:9s}: {os.path.getsize(path) / 1024**2:6.2f} Mo | "
              f"chargement {load_time_ms(path):7.2f} ms")