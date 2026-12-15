"""Reads tiles and keeps a 2x-binned copy and an edge-distance map on disk."""
from __future__ import annotations

import os
import threading
from collections import OrderedDict

import cv2
import numpy as np
import tifffile

from . import mrc

BIN = 2        # binning of the matching copy
DBIN = 4       # binning of the edge-distance map


def read_raw(tile) -> np.ndarray:
    try:
        if tile.section is not None:
            a = mrc.section(tile.path, tile.section)
            if a.dtype != np.uint8 or tile.lift:
                a = np.clip(np.rint(a.astype(np.float32) + tile.lift), 1, 65535).astype(np.uint16)
        else:
            a = tifffile.imread(tile.path)
    except Exception as e:
        raise ValueError(f"The image of tile {tile.label} is damaged or incomplete: {tile.path} ({e})") from e
    if a.ndim != 2:
        raise ValueError(f"{tile.name}: expected one grey channel, got shape {a.shape}")
    if a.shape != (tile.height, tile.width):
        raise ValueError(f"{tile.name}: image is {a.shape}, metadata says {(tile.height, tile.width)}")
    if a.dtype == np.uint8:
        return a
    if a.dtype != np.uint16:
        raise ValueError(f"{tile.name}: unsupported pixel type {a.dtype}")
    return a


def valid_mask(a, fill) -> np.ndarray:
    if fill is None:
        return np.ones(a.shape, np.uint8)
    m = (a != fill).astype(np.uint8)
    # isolated fill-valued pixels inside the image are real data
    return m if m.all() else cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def bin_mean(a, f):
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return cv2.resize(a[:h, :w], (w // f, h // f), interpolation=cv2.INTER_AREA)


class TileCache:
    def __init__(self, mosaic, folder, max_raw=8):
        self.mosaic, self.folder, self.max_raw = mosaic, folder, max_raw
        os.makedirs(folder, exist_ok=True)
        self._raw, self._lock, self._loading = OrderedDict(), threading.Lock(), {}

    def _paths(self, t):
        b = os.path.join(self.folder, t.name)
        return b + ".bin2.npy", b + ".dist.npy"

    def prepare(self, i):
        t = self.mosaic.tiles[i]
        pb, pd = self._paths(t)
        src = os.path.getmtime(t.path)
        if all(os.path.isfile(p) and os.path.getmtime(p) > src for p in (pb, pd)):
            return
        a = read_raw(t)
        m = valid_mask(a, self.mosaic.fill_value)
        b = bin_mean(a.astype(np.float32), BIN)
        full = bin_mean(m.astype(np.float32), BIN) > 0.999
        b = np.where(full, np.clip(np.rint(b), 1, 65535), 0).astype(np.uint16)
        md = np.pad((bin_mean(m.astype(np.float32), DBIN) > 0.999).astype(np.uint8), 1)
        d = cv2.distanceTransform(md, cv2.DIST_L2, 5)[1:-1, 1:-1] * DBIN
        for p, arr in ((pb, b), (pd, d.astype(np.float32))):
            with open(p + ".tmp", "wb") as fh:      # never leave a half-written cache file behind
                np.save(fh, arr)
            os.replace(p + ".tmp", p)

    def binned(self, i):
        """2x-binned image, 0 where not imaged."""
        return np.load(self._paths(self.mosaic.tiles[i])[0], mmap_mode="r")

    def dist(self, i):
        """Distance in full-resolution pixels to the nearest edge of the imaged area, 4x binned."""
        return np.load(self._paths(self.mosaic.tiles[i])[1], mmap_mode="r")

    def raw(self, i):
        """Full-resolution tile; recently used tiles stay in memory."""
        with self._lock:
            if i in self._raw:
                self._raw.move_to_end(i)
                return self._raw[i]
            lk = self._loading.setdefault(i, threading.Lock())
        with lk:
            with self._lock:
                if i in self._raw:
                    self._raw.move_to_end(i)
                    return self._raw[i]
            a = read_raw(self.mosaic.tiles[i])
            with self._lock:
                self._raw[i] = a
                while len(self._raw) > self.max_raw:
                    self._raw.popitem(last=False)
            return a
