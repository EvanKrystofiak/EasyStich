"""Reads tiles and keeps a 2x-binned copy and an edge-distance map on disk."""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict

import cv2
import numpy as np
import tifffile

from . import mrc, project
from .torn import torn_lines

BIN = 2        # binning of the matching copy
DBIN = 4       # binning of the edge-distance map
SBIN = 32      # binning of the sharpness map of projected stacks


def _picture(path):
    if not path.lower().endswith((".bmp", ".png")):
        return tifffile.imread(path)
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)       # imread fails on some folder names
    if a is None:
        raise ValueError("not a readable image")
    return a


def _stretched(a, tile):
    return np.clip(np.rint(a.astype(np.float32) * tile.scale + tile.lift), 1, 65535).astype(np.uint16)


def read_raw(tile) -> np.ndarray:
    try:
        if tile.stack is not None:
            a, tile.meta["outside"] = project.project(tile.stack, tile.projection)
        elif tile.section is not None:
            a = mrc.section(tile.path, tile.section, bottom_up=tile.bottom_up)
            if a.dtype != np.uint8 or tile.lift or tile.scale != 1:
                a = _stretched(a, tile)
        else:
            a = _picture(tile.path)
            if a.dtype == np.uint8 and tile.scale != 1:
                a = _stretched(a, tile)
            if tile.rows_used is not None and tile.rows_used < tile.height:
                a = a.copy()
                a[tile.rows_used:] = 0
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
        b = os.path.join(self.folder, t.name + (f".{t.projection}" if t.stack is not None else ".repaired" if "repair" in t.meta else ""))
        return (b + ".bin2.npy", b + ".dist.npy") + ((b + ".torn.npy",) if self.mosaic.scanned else ())

    def _projected(self, t):
        """Files of a projected stack: image, sharpness map, what the stack misses."""
        b = os.path.join(self.folder, f"{t.name}.{t.projection}")
        return b + ".npy", b + ".sharp.npy", b + ".json"

    def prepare(self, i):
        t = self.mosaic.tiles[i]
        t.meta.pop("repair", None)
        pb, pd, *pt = self._paths(t)
        src = os.path.getmtime(t.path)
        want = (pb, pd, *pt) if t.stack is None else (pb, pd, *pt, *self._projected(t))
        if all(os.path.isfile(p) and os.path.getmtime(p) > src for p in want):
            if t.stack is not None:
                with open(want[-1], encoding="utf-8") as fh:
                    t.meta["outside"] = json.load(fh)
            if pt:
                t.meta["torn"] = np.load(pt[0]).tolist()
            return
        a = read_raw(t)
        if t.stack is not None:                     # projecting takes seconds, so do it once
            *maps, facts = self._projected(t)
            for p, arr in zip(maps, (a, project.sharpness(a, SBIN))):
                self._save(p, arr)
            with open(facts, "w", encoding="utf-8") as fh:
                json.dump(t.meta["outside"], fh)
        hide = []
        if pt:
            hide = t.meta["torn"] = torn_lines(a).tolist()
            self._save(pt[0], np.array(hide, int).reshape(-1, 2))
        self._derive(a, pb, pd, hide)

    @staticmethod
    def _save(path, arr):
        with open(path + ".tmp", "wb") as fh:       # never leave a half-written cache file behind
            np.save(fh, arr)
        os.replace(path + ".tmp", path)

    def _derive(self, a, pb, pd, hide):
        """Write the matching copy, without the lines in ``hide``, and the edge-distance map."""
        m = valid_mask(a, self.mosaic.fill_value)
        b = bin_mean(a.astype(np.float32), BIN)
        full = bin_mean(m.astype(np.float32), BIN) > 0.999
        b = np.where(full, np.clip(np.rint(b), 1, 65535), 0).astype(np.uint16)
        for p, q in hide:
            b[p // BIN:-(-q // BIN)] = 0
        md = np.pad((bin_mean(m.astype(np.float32), DBIN) > 0.999).astype(np.uint8), 1)
        d = cv2.distanceTransform(md, cv2.DIST_L2, 5)[1:-1, 1:-1] * DBIN
        self._save(pb, b)
        self._save(pd, d.astype(np.float32))

    def _repaired(self, t):
        return os.path.join(self.folder, t.name + ".repaired.npy")

    def replace(self, i, a, info):
        """Use ``a`` instead of the recorded image from now on. ``info["blank"]``: rows that nobody recorded."""
        t = self.mosaic.tiles[i]
        t.meta["repair"], t.meta["torn"] = info, []
        pb, pd, *_ = self._paths(t)
        self._save(self._repaired(t), a)
        self._derive(a, pb, pd, info["blank"])
        with self._lock:
            self._raw.pop(i, None)

    def binned(self, i):
        """2x-binned image, 0 where not imaged or torn."""
        return np.load(self._paths(self.mosaic.tiles[i])[0], mmap_mode="r")

    def dist(self, i):
        """Distance in full-resolution pixels to the nearest edge of the imaged area, 4x binned."""
        return np.load(self._paths(self.mosaic.tiles[i])[1], mmap_mode="r")

    def sharpness(self, i):
        """Sharpness map of a projected stack, 32x binned."""
        return np.load(self._projected(self.mosaic.tiles[i])[1])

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
            t = self.mosaic.tiles[i]
            if "repair" in t.meta:
                a = np.load(self._repaired(t))
            else:
                a = read_raw(t) if t.stack is None else np.load(self._projected(t)[0])
            with self._lock:
                self._raw[i] = a
                while len(self._raw) > self.max_raw:
                    self._raw.popitem(last=False)
            return a
