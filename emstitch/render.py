"""Writes the mosaic in one interpolation step from the raw tiles, block by block."""
from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import tifffile
import zarr
from numcodecs import Blosc

from .cache import DBIN, SBIN

CHUNK = 1024
BLOCK = 2048
EDGE = 6.0          # px next to the edge of the imaged area that are never used


def stacked(mosaic):
    return all(t.stack is not None for t in mosaic.tiles)


def stacking_order(mosaic, inten, blurry=0.7):
    """Top first. The first scan of a spot is on top because it shows fresh tissue; clearly
    out-of-focus tiles go underneath everything else."""
    idx = sorted(range(len(mosaic.tiles)), key=lambda i: mosaic.tiles[i].order)
    if inten.detail is None or stacked(mosaic):         # stacks are compared area by area instead
        return idx, []
    soft = sorted((i for i in idx if inten.detail[i] < blurry), key=lambda i: -inten.detail[i])
    return [i for i in idx if i not in soft] + soft, soft


def extent(mosaic, sol):
    lo, hi = [], []
    for i, t in enumerate(mosaic.tiles):
        s = np.linspace(0, 1, 101)[:, None]
        e = np.concatenate([s * [t.width - 1, 0], s * [0, t.height - 1], s * [t.width - 1, 0] + [0, t.height - 1],
                            s * [0, t.height - 1] + [t.width - 1, 0]])
        w = sol.to_mosaic(i, e)
        lo.append(w.min(0)); hi.append(w.max(0))
    lo, hi = np.floor(np.array(lo)), np.ceil(np.array(hi))
    return lo, hi


def _upsample(n, step):
    """Matrix taking samples every ``step`` px to every px (linear)."""
    g = np.arange(n) / step
    i = np.minimum(g.astype(int), int(np.ceil((n - 1) / step)) - 1)
    U = np.zeros((n, i.max() + 2), np.float32)
    U[np.arange(n), i], U[np.arange(n), i + 1] = 1 - (g - i), g - i
    return U


class Renderer:
    def __init__(self, cache, sol, inten, feather=32):
        self.cache, self.sol, self.inten, self.feather = cache, sol, inten, feather
        self.mosaic = cache.mosaic
        self.order, self.soft = stacking_order(self.mosaic, inten)
        self.sharp = [cache.sharpness(i) for i in range(len(self.mosaic.tiles))] if stacked(self.mosaic) else None
        self.lo, self.hi = extent(self.mosaic, sol)
        self.origin = self.lo.min(0)
        self.shape = tuple(int(v) for v in (self.hi.max(0) - self.origin + 1)[::-1])
        self.inverted = None        # set by write_zarr: written value = inverted - rendered value

    def tile_map(self, i, x0, y0, w, h, step=16):
        """Tile coordinates (float32 x and y) of every pixel of a mosaic block."""
        Ux, Uy = _upsample(w, step), _upsample(h, step)
        gx, gy = np.meshgrid(np.arange(Ux.shape[1]) * step + x0, np.arange(Uy.shape[1]) * step + y0)
        p = self.sol.to_tile(i, np.stack([gx, gy], -1) + self.origin)
        c = np.floor(p.min((0, 1))) - 4          # subtract before going to float32
        return (Uy @ (p[..., 0] - c[0]).astype(np.float32) @ Ux.T,
                Uy @ (p[..., 1] - c[1]).astype(np.float32) @ Ux.T, c)

    def layer(self, i, x0, y0, w, h):
        """Tile i resampled onto a block: raw values, distance to its edge, y / H - 1/2, x / W - 1/2."""
        mx, my, c = self.tile_map(i, x0, y0, w, h)
        t = self.mosaic.tiles[i]
        x1, y1 = int(max(c[0], 0)), int(max(c[1], 0))
        x2 = int(min(c[0] + mx.max() + 6, t.width)); y2 = int(min(c[1] + my.max() + 6, t.height))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        d = self.cache.dist(i)
        dx, dy = x1 // DBIN, y1 // DBIN
        dc = np.array(d[dy:y2 // DBIN + 2, dx:x2 // DBIN + 2])
        if dc.size == 0 or not dc.any():
            return None
        half = (DBIN - 1) / 2
        dist = cv2.remap(dc, (mx + np.float32(c[0] - half)) / DBIN - dx,
                         (my + np.float32(c[1] - half)) / DBIN - dy, cv2.INTER_LINEAR)
        # the distance map stops at 0 outside, so also require being inside the frame
        fx, fy = mx + np.float32(c[0]), my + np.float32(c[1])
        dist = np.minimum(dist, np.minimum(np.minimum(fx, t.width - 1 - fx), np.minimum(fy, t.height - 1 - fy)))
        if dist.max() <= EDGE:
            return None
        for p, q in t.meta.get("torn", ()):          # shown only where no other tile covers it
            dist = np.minimum(dist, np.float32(EDGE) + np.maximum(np.maximum(p - fy, fy - q + 1), np.float32(1e-3)))
        for p, q in t.meta.get("repair", {}).get("blank", ()):              # rows nobody recorded
            away = np.maximum(p - 0.5 - fy, fy - (q - 0.5))
            dist = np.where(away >= 0, np.minimum(dist, np.float32(EDGE) + np.maximum(away, np.float32(1e-3))), 0)
        if dist.max() <= EDGE:
            return None
        src = self.cache.raw(i)[y1:y2, x1:x2].astype(np.float32)
        im = cv2.remap(src, mx + np.float32(c[0] - x1), my + np.float32(c[1] - y1), cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE)
        return im, dist, fy / t.height - 0.5, fx / t.width - 0.5

    def tiles_in(self, x0, y0, w, h):
        a = np.array([x0, y0]) + self.origin
        return [i for i in self.order if (self.lo[i] < a + [w, h]).all() and (self.hi[i] > a).all()]

    def block(self, x0, y0, w, h):
        layers = [(i, l) for i in self.tiles_in(x0, y0, w, h) if (l := self.layer(i, x0, y0, w, h)) is not None]
        if not layers:
            return None
        if not self.mosaic.scanned:
            return self._nearest(layers, h, w)
        scanned = {i: np.clip(l[1] / 4 + 0.5, 0, 1) * (l[1] > 0) for i, l in layers}
        acc, tot, left = (np.zeros((h, w), np.float32) for _ in range(3))
        left += 1
        for i, (im, dist, u, _) in layers:
            o = self.mosaic.tiles[i].order
            n = sum((scanned[j] for j in scanned if self.mosaic.tiles[j].order < o), np.zeros((1, 1), np.float32))
            im = self.inten.correct(i, im, u, n)
            a = np.clip((dist - EDGE) / self.feather, 0, 1)
            a = np.where(dist > EDGE, np.maximum(a, 1e-4), 0) * left   # tiny weight: lone edges stay filled
            acc += a * im; tot += a; left -= a
        return self._finish(acc, tot)

    @staticmethod
    def _finish(acc, tot):
        out = np.zeros(acc.shape, np.float32)
        np.divide(acc, tot, out=out, where=tot > 0)
        return np.where(tot > 0, np.clip(np.rint(out), 1, 65535), 0).astype(np.uint16)

    def _nearest(self, layers, h, w):
        """Camera images: show the tile whose edge is farthest away, so joins run along the middle of the
        overlaps, where lens distortion and frame-edge artefacts are smallest. Projected Z stacks can be
        sharp in one part and blurred in another; there a clearly sharper tile is shown up to its edge."""
        keep = [0.02 if i in self.soft else 1.0 for i, _ in layers]
        if self.sharp and len(layers) > 1:
            q = np.stack([np.where(l[1] > EDGE, cv2.remap(self.sharp[i], (l[3] + 0.5) * self.mosaic.tiles[i].width / SBIN - 0.5,
                                                          (l[2] + 0.5) * self.mosaic.tiles[i].height / SBIN - 0.5, cv2.INTER_LINEAR,
                                                          borderMode=cv2.BORDER_REPLICATE), 0) for i, l in layers])
            r = np.clip((q / np.maximum(q.max(0), 1e-6) - 0.5) / 0.3, 0, 1)        # below half as sharp: hidden
            keep = 0.02 + 0.98 * r * r * (3 - 2 * r)
        d = np.stack([np.where(l[1] > EDGE, (l[1] - EDGE) * k, -1e6) for k, (i, l) in zip(keep, layers)])
        top = np.sort(d, axis=0)
        acc, tot = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        for k, (i, (im, dist, v, u)) in enumerate(layers):
            rival = top[-1] if len(d) > 1 else np.full((h, w), -1e6, np.float32)
            if len(d) > 1:
                rival = np.where(d[k] >= top[-1], top[-2], top[-1])
            a = np.clip((d[k] - rival) / self.feather + 0.5, 0, 1) * (d[k] >= 0)
            a = np.where(d[k] >= 0, np.maximum(a, 1e-6), 0).astype(np.float32)
            acc += a * self.inten.correct(i, im, v, 0.0, u).astype(np.float32)
            tot += a
        return self._finish(acc, tot)


def _half(a):
    """Mean of the imaged pixels in each 2 x 2 block."""
    h, w = (a.shape[0] + 1) // 2 * 2, (a.shape[1] + 1) // 2 * 2
    a = np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1]))).astype(np.float32)
    s, n = (v.reshape(h // 2, 2, w // 2, 2).sum((1, 3)) for v in (a, (a > 0).astype(np.float32)))
    return np.where(n > 0, np.rint(s / np.maximum(n, 1)), 0).astype(np.uint16)


def _blocks(shape, size):
    for y in range(0, shape[0], size):
        for x in range(0, shape[1], size):
            yield x, y, min(size, shape[1] - x), min(size, shape[0] - y)


def invert(a, total):
    """Swap dark and bright; 0 still means not imaged."""
    return np.where(a > 0, total - a.astype(np.int32), 0).astype(np.uint16)


def write_zarr(rend, path, workers=4, log=print, progress=lambda *a: None, inverted=False):
    """OME-Zarr (v0.4) with a resolution pyramid. Written beside ``path`` and swapped in when complete.

    ``inverted`` mirrors the gray values within the range this mosaic uses, so nothing is clipped. The range is
    known only once everything is rendered, hence the second pass."""
    tmp = path + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    root = zarr.open_group(zarr.DirectoryStore(tmp, dimension_separator="/"), mode="w")
    comp = Blosc("zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    kw = dict(chunks=(CHUNK, CHUNK), dtype="u2", compressor=comp, fill_value=0, dimension_separator="/")
    base = root.create_dataset("0", shape=rend.shape, **kw)
    todo = list(_blocks(rend.shape, BLOCK))

    def job(b):
        r = rend.block(*b)
        if r is None or not r.any():
            return None
        x, y, w, h = b
        base[y:y + h, x:x + w] = r
        return int(r[r > 0].min()), int(r.max())

    def flip(b):
        x, y, w, h = b
        a = base[y:y + h, x:x + w]
        if a.any():
            base[y:y + h, x:x + w] = invert(a, rend.inverted)

    with ThreadPoolExecutor(workers) as ex:
        n, used = len(todo), []
        steps = 10 * n + (n if inverted else 0)         # flipping a block takes about a tenth of rendering it
        for k, r in enumerate(ex.map(job, todo), 1):
            if r:
                used.append(r)
            progress("render", 10 * k, steps)
            if k % max(1, n // 5) == 0:
                log(f"rendered {100 * k // n} %")
        if inverted and used:
            rend.inverted = min(lo for lo, _ in used) + max(hi for _, hi in used)
            log(f"inverting: new value = {rend.inverted} - old value")
            for k, _ in enumerate(ex.map(flip, todo), 1):
                progress("render", 10 * n + k, steps)
        levels = [base]
        area = base.shape[0] * base.shape[1]
        while max(levels[-1].shape) > 1024:
            src = levels[-1]
            progress("pyramid", area - src.shape[0] * src.shape[1], area)
            dst = root.create_dataset(str(len(levels)), shape=tuple((s + 1) // 2 for s in src.shape), **kw)

            def down(b, src=src, dst=dst):
                x, y, w, h = b
                a = src[2 * y:2 * (y + h), 2 * x:2 * (x + w)]
                if a.any():
                    dst[y:y + h, x:x + w] = _half(a)

            list(ex.map(down, _blocks(dst.shape, CHUNK)))
            levels.append(dst)
        progress("pyramid", 1, 1)
    um = rend.mosaic.pixel_size_nm / 1000
    root.attrs["multiscales"] = [dict(
        version="0.4", name=rend.mosaic.name,
        axes=[dict(name=a, type="space", unit="micrometer") for a in "yx"],
        datasets=[dict(path=str(k), coordinateTransformations=[dict(type="scale", scale=[um * 2 ** k] * 2)])
                  for k in range(len(levels))])]
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)
    root = zarr.open_group(zarr.DirectoryStore(path, dimension_separator="/"), mode="r")
    return [root[str(k)] for k in range(len(levels))]


def write_tiff(levels, path, pixel_size_nm, workers=4, progress=lambda *a: None):
    """Pyramidal BigTIFF (OME) for Fiji, QuPath and similar."""
    total = sum(-(-z.shape[0] // CHUNK) for z in levels)
    done = [0]

    def chunks(z):
        for y in range(0, z.shape[0], CHUNK):
            done[0] += 1
            progress("tiff", done[0], total)
            band = z[y:y + CHUNK]
            for x in range(0, z.shape[1], CHUNK):
                c = band[:, x:x + CHUNK]
                yield np.pad(c, ((0, CHUNK - c.shape[0]), (0, CHUNK - c.shape[1])))

    tmp = path + ".partial"
    um = pixel_size_nm / 1000
    with tifffile.TiffWriter(tmp, bigtiff=True, ome=True) as tw:
        for k, z in enumerate(levels):
            res = 1e4 / (um * 2 ** k)
            kw = dict(shape=z.shape, dtype="u2", tile=(CHUNK, CHUNK), compression="zlib", predictor=True,
                      photometric="minisblack", resolution=(res, res), resolutionunit="CENTIMETER", maxworkers=workers)
            if k == 0:
                tw.write(chunks(z), subifds=len(levels) - 1,
                         metadata=dict(axes="YX", PhysicalSizeX=um, PhysicalSizeXUnit="µm", PhysicalSizeY=um, PhysicalSizeYUnit="µm"), **kw)
            else:
                tw.write(chunks(z), subfiletype=1, **kw)
    os.replace(tmp, path)
