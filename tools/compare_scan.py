"""Compare the tiles of two coarse-search runs (openEO vs local), within the valid area of both.

usage: python compare_scan.py OPENEO_DIR LOCAL_DIR
Per tile and in total: PV pixels, IoU, areas (≥ 20 px) found by both, and areas ≥ 1 ha missed by either.
"""
import glob
import os
import sys

import numpy as np
import rasterio
from scipy import ndimage


def areas(a, b, min_px=20):
    la, n = ndimage.label(a)
    if not n:
        return 0, 0, 0, 0
    idx = range(1, n + 1)
    sz = ndimage.sum(a, la, idx)
    hit = ndimage.maximum(b.astype(np.uint8), la, idx) > 0
    big = sz >= min_px
    ha = sz >= 100
    return int(big.sum()), int((big & hit).sum()), int(ha.sum()), int((ha & ~hit).sum())


def main(do, dl):
    tot = np.zeros(10, np.int64)
    print(f"{'tile':12} {'openEO':>7} {'local':>7} {'IoU':>5}  areas oE (both)  areas lok (both)  ≥1ha missed oE/lok")
    for fl in sorted(glob.glob(os.path.join(dl, "*.tif"))):
        fo = os.path.join(do, os.path.basename(fl))
        if not os.path.exists(fo):
            continue
        with rasterio.open(fo) as d:
            o = d.read(1)
            vo = np.isfinite(d.read(2)) if d.count > 1 else np.isfinite(o)
        with rasterio.open(fl) as d:
            lo = d.read(1)
            vl = np.isfinite(lo)
        if o.shape != lo.shape:
            print(os.path.basename(fl), "different grid", o.shape, lo.shape)
            continue
        v = vo & vl
        a, b = (o == 1) & v, (lo == 1) & v
        i, u = int((a & b).sum()), int((a | b).sum())
        n1, h1, g1, m1 = areas(a, b)
        n2, h2, g2, m2 = areas(b, a)
        tot += [a.sum(), b.sum(), i, u, n1, h1, n2, h2, m1, m2]
        print(f"{os.path.basename(fl)[:-4]:12} {a.sum():7d} {b.sum():7d} {i / max(u, 1):5.2f}  {n1:5d} ({h1:4d})     {n2:5d} ({h2:4d})       "
              f"{m1:3d}/{g1:<3d} {m2:3d}/{g2:<3d}")
    a, b, i, u, n1, h1, n2, h2, m1, m2 = tot
    print(f"{'total':12} {a:7d} {b:7d} {i / max(u, 1):5.2f}  {n1:5d} ({h1:4d})     {n2:5d} ({h2:4d})       {m1:3d}     {m2:3d}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
