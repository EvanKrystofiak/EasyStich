"""Synthetic pyFIB tile set: the Atlas one rewritten as 8 bit .bmp files with a tileset.json."""
import glob
import json
import os
import re

import cv2
import numpy as np
import tifffile

from synth import make_region

PX = 5.0                                    # nm, as in make_region
TEAR = ((0, 12, 60), (12, 44, 35))          # first line, end, sideways jump in px


def make_tileset(folder, rows=2, cols=3, size=3000, overlap=600, seed=0, torn="r00_c00", **kw):
    """Returns {tile name: true world position function of tile pixels}. Places are stored as pyFIB does: stage in
    meters, x running against the image, and a calibrated matrix."""
    truth, out = make_region(folder, rows, cols, size, overlap, seed, polygon=False, **kw), {}
    os.remove(os.path.join(folder, "MosaicInfo_test.ve-mif"))
    name, M, tiles, own = os.path.basename(folder), np.array([[-0.96, -0.002], [-0.01, 0.955]]), [], []
    for p in sorted(glob.glob(os.path.join(folder, "*.tif"))):
        r, c = (int(v) - 1 for v in re.search(r"_r(\d+)-c(\d+)_", p).groups())
        order = r * cols + (c if r % 2 == 0 else cols - 1 - c)
        a = np.clip(np.rint(tifffile.imread(p) / 257.0), 0, 255).astype(np.uint8)
        key = f"r{r:02d}_c{c:02d}"
        if key == torn:
            for y, e, dx in TEAR:
                a[y:e] = np.roll(a[y:e], dx, 1)
        t = f"{name}_{key}"
        cv2.imwrite(os.path.join(folder, t + ".bmp"), a)
        os.remove(p)
        at = np.array([c, r]) * (size - overlap)
        x, y = np.linalg.solve(M, at * PX * 1e-9) + [0.047, 0.05]
        tiles.append(dict(name=t, image=f"C:/elsewhere/{t}.bmp", width_px=size, height_px=size, valid_rows=size, pixel_size_m=PX * 1e-9,
                          stage=dict(x_m=x, y_m=y), info=dict(row=r, col=c, order=order, eht_v=5000.0, detector="BSD", frame_time_ms=9000.0,
                                                              captured_unix_s=1.79e9 + order)))
        own.append(dict(name=t, x_px=int(at[0]), y_px=int(at[1])))
        out[t] = truth[f"Tile_r{r + 1}-c{c + 1}_{name}"]
    tiles.sort(key=lambda t: t["info"]["order"])
    doc = dict(schema="pytile.tileset.v1", name=name, stage_model=dict(image_per_stage=M.tolist(), calibrated=True), pyfib=dict(version="0"),
               acquisition=dict(settle_s=2.0, plan=dict(targets=[dict(name=t["name"][len(name) + 1:]) for t in tiles])), tiles=tiles)
    os.makedirs(os.path.join(folder, "mosaic"))
    for p, d in (("tileset.json", doc), (f"mosaic/{name}_tileset.json", doc),
                 (f"mosaic/{name}_mosaic.json", dict(schema="pytile.mosaic.v1", mosaic=dict(pixel_size_m=PX * 1e-9), tiles=own))):
        with open(os.path.join(folder, p), "w", encoding="utf-8") as fh:
            json.dump(d, fh)
    return out
