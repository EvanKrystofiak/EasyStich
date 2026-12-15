"""Serves pieces of a finished mosaic to the viewer, from OME-Zarr or, failing that, OME-TIFF."""
from __future__ import annotations

import os
import threading
from collections import OrderedDict

import cv2
import numpy as np
import tifffile
import zarr

TILE = 1024


class _Zarr:
    def __init__(self, path):
        root = zarr.open_group(zarr.DirectoryStore(path, dimension_separator="/"), mode="r")
        self.levels = [root[d["path"]] for d in root.attrs["multiscales"][0]["datasets"]]
        self.shapes = [z.shape for z in self.levels]

    def read(self, k, tx, ty):
        return self.levels[k][ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE]


class _Tiff:
    """Opens the file only while reading, so it can still be replaced or moved."""

    def __init__(self, path):
        self.path = path
        with tifffile.TiffFile(path) as tf:
            self.pages = list(tf.series[0].levels)
            self.pages = [lv.pages[0].aspage() for lv in self.pages]
            self.shapes = [p.shape for p in self.pages]
            if any(p.tilewidth != TILE or p.tilelength != TILE for p in self.pages):
                raise ValueError("unexpected tile size")

    def read(self, k, tx, ty):
        p, (h, w) = self.pages[k], self.shapes[k]
        sh = (min(TILE, h - ty * TILE), min(TILE, w - tx * TILE))
        i = ty * -(-w // TILE) + tx
        if not p.databytecounts[i]:
            return np.zeros(sh, np.uint16)
        with open(self.path, "rb") as fh:
            fh.seek(p.dataoffsets[i])
            raw = fh.read(p.databytecounts[i])
        return np.asarray(p.decode(raw, i)[0]).reshape(TILE, TILE)[:sh[0], :sh[1]]


class Pyramid:
    def __init__(self, path):
        self.path = path
        self.src = _Zarr(path) if path.endswith(".zarr") else _Tiff(path)
        self.shapes = self.src.shapes
        self._cache, self._lock = OrderedDict(), threading.Lock()
        k = next((k for k, s in enumerate(self.shapes) if max(s) <= 2048), len(self.shapes) - 1)
        ny, nx = (-(-n // TILE) for n in self.shapes[k])
        a = np.concatenate([self.read(k, x, y).ravel() for y in range(ny) for x in range(nx)])
        a = a[a > 0]
        if a.size == 0:
            a = np.array([1, 65535])
        self.lo, self.hi = (float(v) for v in np.percentile(a, (0.2, 99.8)))
        self.hist = np.histogram(a, 128, (0, 65536))[0].tolist()

    def read(self, k, tx, ty):
        key = (k, tx, ty)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        a = self.src.read(k, tx, ty)
        with self._lock:
            self._cache[key] = a
            while len(self._cache) > 64:
                self._cache.popitem(last=False)
        return a

    def jpeg(self, k, tx, ty, lo, hi):
        if not (0 <= k < len(self.shapes) and 0 <= tx * TILE < self.shapes[k][1] and 0 <= ty * TILE < self.shapes[k][0]):
            return None
        a = self.read(k, tx, ty).astype(np.float32)
        b = np.where(a > 0, np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255), 0).astype(np.uint8)
        return cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def info(self):
        return dict(shapes=[list(s) for s in self.shapes], tile=TILE, lo=self.lo, hi=self.hi, hist=self.hist)


class Pyramids:
    """The most recently viewed mosaics, reopened when their files change."""

    def __init__(self, keep=3):
        self.keep, self._open, self._lock = keep, OrderedDict(), threading.Lock()

    @staticmethod
    def locate(folder, name):
        for ext in (".ome.zarr", ".ome.tif"):
            p = os.path.join(folder, name + ext)
            if os.path.exists(p):
                return p
        return None

    @staticmethod
    def stamp(path):
        return str(os.stat(path).st_mtime_ns)

    def get(self, folder, name):
        path = self.locate(folder, name)
        if path is None:
            return None, None
        key = (path, self.stamp(path))
        with self._lock:
            if key not in self._open:
                self._open[key] = Pyramid(path)
                while len(self._open) > self.keep:
                    self._open.popitem(last=False)
            self._open.move_to_end(key)
            return self._open[key], key[1]
