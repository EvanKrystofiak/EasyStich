"""Leica LAS X tile scans in .lif files, with or without Z stacks.

Two layouts are read: tiles stored as separate images in one folder of the file (Navigator and HCS scans), and
tiles stored as one dimension of a single image (tile scans of the confocal).
"""
from __future__ import annotations

import os
import re

import numpy as np

from ..lif import Lif
from ..model import Mosaic, Tile
from ..project import METHODS, Stack

NAME = "Leica tile scan (.lif)"
X, Y, Z, T, MOSAIC = "1", "2", "3", "4", "10"
_seen = {}


def _open(path):
    key = (os.path.abspath(path), os.path.getmtime(path), os.path.getsize(path))
    if key not in _seen:
        _seen.clear()
        _seen[key] = Lif(path)
    return _seen[key]


def _split(path):
    """'file.lif::2' is the second mosaic in the file."""
    m = re.match(r"(.*\.lif)(?:::(\d+))?$", path, re.I)
    return (m[1], int(m[2] or 1)) if m else (None, None)


class _Image:
    def __init__(self, el, parent):
        im = el.find("Data/Image")
        self.name, self.parent = el.get("Name") or "", parent
        self.block = el.find("Memory").get("MemoryBlockID")
        self.dims = {d.get("DimID"): d.attrib for d in im.findall("ImageDescription/Dimensions/DimensionDescription")}
        self.channels = [c.attrib for c in im.findall("ImageDescription/Channels/ChannelDescription")]
        self.scan = im.find("Attachment[@Name='TileScanInfo']")
        self.tiles = [t.attrib for t in self.scan.findall("Tile")] if self.scan is not None else []
        self.hw = im.find("Attachment[@Name='HardwareSetting']")
        self.at = {c.get("Name"): c.get("Value") for c in im.findall("Attachment[@Name='Coordinate']/Coordinate")}

    def count(self, dim):
        return int(self.dims[dim]["NumberOfElements"]) if dim in self.dims else 1

    def step(self, dim):
        """Distance between neighbors along a dimension. 'Length' runs from the first to the last."""
        n = self.count(dim)
        return abs(float(self.dims[dim]["Length"])) / (n - 1) if n > 1 else 0.0

    def inc(self, dim):
        return int(self.dims[dim]["BytesInc"]) if dim in self.dims else 0

    def usable(self):
        return X in self.dims and Y in self.dims and self.count(X) > 1 and self.count(Y) > 1 and self.tiles


def _mosaics(lif):
    """[(name, [(image, tile attributes, index along the mosaic dimension)])] for every tile scan in the file."""
    groups, out = {}, []

    def walk(el, trail):
        for c in el.findall("Children/Element") + el.findall("Element"):
            name = c.get("Name") or ""
            if c.find("Data/Image") is not None and c.find("Memory") is not None:
                im = _Image(c, trail)
                if im.usable():
                    if im.count(MOSAIC) > 1:
                        out.append((name, [(im, t, k) for k, t in enumerate(im.tiles[:im.count(MOSAIC)])]))
                    elif len(im.tiles) == 1:
                        key = (trail, im.at.get("ChamberU"), im.at.get("ChamberV"), im.count(X), im.count(Y))
                        groups.setdefault(key, []).append((im, im.tiles[0], 0))
            walk(c, trail + (name,))

    walk(lif.root, ())
    for (trail, u, v, *_), g in groups.items():
        if len({(t["PosX"], t["PosY"]) for _, t, _ in g}) > 1:
            many = len({k[1:3] for k in groups if k[0] == trail}) > 1
            out.append(((trail[-1] if trail else "tiles") + (f"_U{u}_V{v}" if many else ""), g))
    return out


def find(folder, files):
    out = []
    for f in sorted(files):
        if f.lower().endswith(".lif"):
            p = os.path.join(folder, f)
            try:
                n = len(_mosaics(_open(p)))
            except (OSError, ValueError):
                n = 1                                       # listed, so that opening it can say what is wrong
            out += [p] if n == 1 else [f"{p}::{k + 1}" for k in range(n)]
    return out


def can_read(path):
    f, _ = _split(path)
    return f is not None and os.path.isfile(f)


def read(path, projection=None, channel=1) -> Mosaic:
    """``projection``: 'focus', 'max', or None to choose by the kind of image."""
    file, number = _split(os.path.abspath(path))
    lif = _open(file)
    found = _mosaics(lif)
    if not found:
        raise ValueError(f"{os.path.basename(file)} holds no tile scan")
    if not 1 <= number <= len(found):
        raise ValueError(f"{os.path.basename(file)} holds {len(found)} tile scans, so there is no number {number}")
    title, group = found[number - 1]
    im = group[0][0]
    if not 1 <= channel <= len(im.channels):
        raise ValueError(f"This scan has {len(im.channels)} channels, so there is no channel {channel}")
    if im.count(T) > 1:
        raise ValueError("Time series cannot be stitched yet")
    px = im.step(X)
    if not px > 0 or abs(im.step(Y) / px - 1) > 0.01:
        raise ValueError("The pixel size is missing, or differs between x and y")
    hw = im.hw.attrib if im.hw is not None else {}
    camera = hw.get("DataSourceTypeName") == "Camera" or (im.hw is not None and im.hw.find(".//ATLCameraSettingDefinition") is not None)
    method = projection or ("focus" if camera else "max")
    if method not in METHODS:
        raise ValueError(f"Unknown projection {method!r}")
    # Tile positions are stage positions, whose axes may run along the image's the other way round.
    yes = lambda k: im.scan.get(k) in ("1", "true", "True")
    pos = np.array([[float(t["PosX"]), float(t["PosY"])] for _, t, _ in group])
    pos *= [-1 if yes("FlipX") else 1, -1 if yes("FlipY") else 1]
    if yes("SwapXY"):
        pos = pos[:, ::-1]
    pos = (pos - pos.min(0)) / px
    h, w = im.count(Y), im.count(X)
    rank = lambda v, size: np.searchsorted(_levels(v, size / 2), v - size / 4) + 1
    cols, rows = rank(pos[:, 0], w), rank(pos[:, 1], h)
    ch = im.channels[channel - 1]
    bits = int(ch.get("Resolution", 16))
    tiles, missing, notes = [], [], []
    for k, ((g, t, m), p, r, c) in enumerate(zip(group, pos, rows, cols)):
        label, n = f"r{r}-c{c}", g.count(Z)
        start, size = lif.blocks.get(g.block, (None, 0))
        base = (start or 0) + int(ch.get("BytesInc", 0)) + m * g.inc(MOSAIC)
        strides = (g.inc(Y), g.inc(X))
        need = strides[0] * (h - 1) + strides[1] * (w - 1) + (1 if bits <= 8 else 2)
        off = [base + z * g.inc(Z) for z in range(n)]
        good = [o for o in off if start is not None and size and o + need <= min(start + size, lif.end)]
        if not good:
            missing.append(label)
            continue
        if len(good) < n:
            notes.append(f"{label} has only {len(good)} of its {n} slices")
        tiles.append(Tile(name=f"tile_{k:04d}", path=file, width=w, height=h, order=k, nominal=tuple(p), row=int(r), col=int(c),
                          meta=dict(stage=[float(t["PosX"]), float(t["PosY"])]), projection=method,
                          stack=Stack(file, good, (h, w), strides, "u1" if bits <= 8 else "<u2", n)))
    if not tiles:
        raise ValueError("The file holds no image data for this scan. It may not have been copied completely.")
    if missing or notes:
        what = ([f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing"] if missing else []) + notes
        notes = [f"Image data is missing from the file, probably because copying it was interrupted: {'; '.join(what)}."]
    if len(im.channels) > 1:
        notes.append(f"The scan has {len(im.channels)} channels; this is channel {channel}.")
    num = lambda v: float(v) if v not in (None, "") else None
    cam = im.hw.find(".//ATLCameraSettingDefinition") if im.hw is not None else None
    optic = cam if cam is not None else im.hw.find(".//ATLConfocalSettingDefinition") if im.hw is not None else None
    optic = optic.attrib if optic is not None else {}
    shot = im.hw.find(".//IndividualCameraInfo") if camera and im.hw is not None else None
    sensor = im.hw.find(".//WideFieldChannelConfigurator") if camera and im.hw is not None else None
    info = dict(microscope=hw.get("SystemTypeName"), mode="Widefield (camera)" if camera else "Confocal",
                detector=sensor.get("CameraNamePure") if sensor is not None else None,
                objective=re.sub(r"\s+", " ", optic.get("ObjectiveName", "")).strip() or None,
                slices=im.count(Z) if im.count(Z) > 1 else None, z_step_um=im.step(Z) * 1e6 if im.count(Z) > 1 else None,
                projection=METHODS[method] if im.count(Z) > 1 else None,
                exposure_s=num(shot.get("ExposureTime")) if shot is not None else None,
                channels=len(im.channels), channel=channel, started=im.at.get("ExperimentCreationTime"), software=hw.get("Software"),
                missing=missing, notes=notes)
    name = os.path.splitext(os.path.basename(file))[0]
    if len(found) > 1:
        name += "_" + (re.sub(r"[^\w\-]+", "_", title).strip("_") or str(number)) + (f"_{number}" if [t for t, _ in found].count(title) > 1 else "")
    return Mosaic(name=name, source="leica", pixel_size_nm=px * 1e9, tiles=tiles, scanned=False, fill_value=None,
                  info={k: v for k, v in info.items() if v is not None})


def _levels(v, gap):
    """Rows or columns: the distinct positions, given that neighbors differ by more than ``gap``."""
    out = []
    for x in np.sort(v):
        if not out or x - out[-1] > gap:
            out.append(x)
    return np.array(out)
