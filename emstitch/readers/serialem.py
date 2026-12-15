"""SerialEM montages: an MRC stack of pieces described by an .mdoc file of the same name."""
from __future__ import annotations

import math
import os
import re
from datetime import datetime

import numpy as np

from .. import mrc
from ..model import Mosaic, Tile

NAME = "SerialEM montage (.mrc with .mdoc)"


def _is_montage(path):
    try:
        with open(path, encoding="latin-1") as fh:
            head = fh.read(4096).split("[ZValue")[0]
        return re.search(r"(?m)^Montage\s*=\s*1\s*$", head) is not None
    except OSError:
        return False


def find(folder, files):
    """Montages in one folder, given the names of the files in it."""
    return [os.path.join(folder, f) for f in sorted(files) if f.lower().endswith(".mdoc") and _is_montage(os.path.join(folder, f))]


def _mdoc(path):
    """The .mdoc for a path given as .mdoc, as the stack itself, or as a folder with one montage."""
    if os.path.isdir(path):
        hits = find(path, os.listdir(path))
        if len(hits) > 1:
            raise ValueError(f"Several SerialEM montages in {path!r}; pass the .mdoc file of the one you want")
        return hits[0] if hits else None
    if path.lower().endswith(".mdoc"):
        return path if _is_montage(path) else None
    return path + ".mdoc" if _is_montage(path + ".mdoc") else None


def can_read(path):
    return _mdoc(path) is not None


def parse(text):
    """(global values, title lines, {section: values}, montage-wide values)."""
    top, titles, sections, mont = {}, [], {}, {}
    cur = top
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("["):
            m = re.match(r"\[\s*(\w+)\s*=\s*(.*?)\s*\]$", line)
            if not m:
                continue
            if m[1] == "T":
                titles.append(m[2])
            elif m[1] == "ZValue":
                cur = sections.setdefault(int(m[2]), {})
            elif m[1] == "MontSection":
                cur = mont.setdefault(int(m[2]), {})
            else:
                cur = {}
        elif "=" in line:
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip()
    return top, titles, sections, mont


def _nums(d, key, n):
    try:
        v = [float(x) for x in d[key].split()]
        return v if len(v) >= n else None
    except (KeyError, ValueError):
        return None


def _time(s):
    for f in ("%d-%b-%y  %H:%M:%S", "%d-%b-%Y  %H:%M:%S", "%d-%b-%y %H:%M:%S", "%d-%b-%Y %H:%M:%S"):
        try:
            return datetime.strptime(s or "", f).isoformat()
        except ValueError:
            pass
    return s


def read(path) -> Mosaic:
    doc = os.path.abspath(_mdoc(path))
    with open(doc, encoding="latin-1") as fh:
        top, titles, secs, mont = parse(fh.read())
    folder = os.path.dirname(doc)
    # Next to the .mdoc under the same name; the recorded name is only right if nobody renamed the pair.
    stack = next((p for p in (doc[:-5], os.path.join(folder, os.path.basename(top.get("ImageFile", "").replace("\\", "/"))))
                  if os.path.isfile(p)), None)
    if stack is None:
        raise ValueError(f"The image stack belonging to {doc!r} was not found next to it")
    h = mrc.header(stack)
    px = _nums(top, "PixelSpacing", 1) or ([h.angstrom] if h.angstrom > 0 else None)
    if not px:
        raise ValueError(f"No pixel size in {doc!r}")
    pieces, missing = {}, []
    for z, s in sorted(secs.items()):
        p = _nums(s, "PieceCoordinates", 2)
        if p is None:
            continue
        if z >= h.nz:
            missing.append(f"section {z}")
            continue
        pieces[z] = p + [0.0] * (3 - len(p))
    if not pieces:
        raise ValueError(f"{doc!r} gives no piece coordinates, so the layout of the tiles is unknown")
    planes = {p[2] for p in pieces.values()}
    if len(planes) > 1:
        raise ValueError(f"This file holds {len(planes)} montages. Only files with a single montage can be stitched so far.")
    xs, ys = sorted({p[0] for p in pieces.values()}), sorted({p[1] for p in pieces.values()}, reverse=True)
    lift = float(max(0, 1 - math.floor(h.minimum)))            # 0 is reserved for "not imaged"
    tiles, ref = [], {}
    for k, (z, p) in enumerate(pieces.items()):
        s = secs[z]
        stage = _nums(s, "StagePosition", 2)
        t = Tile(name=f"section_{z:04d}", path=stack, section=z, lift=lift, width=h.nx, height=h.ny, order=k,
                 nominal=(p[0] - xs[0], ys[0] - p[1]), row=ys.index(p[1]) + 1, col=xs.index(p[0]) + 1,
                 meta=dict(start=_time(s.get("DateTime")), stage=stage))
        tiles.append(t)
        a = _nums(s, "AlignedPieceCoords", 2)
        if a:
            ref[t.name] = (np.eye(2), np.array([a[0], -a[1]]))
    first, last = (secs[z] for z in (min(pieces), max(pieces)))
    val = lambda d, k: (_nums(d, k, 1) or [None])[0]
    scope = next((m[1].strip() for m in (re.match(r"SerialEM:\s*(?:Acquired on\s+)?(\S.*?)(?:\s{2,}|$)", t) for t in titles) if m), None)
    info = dict(kv=val(top, "Voltage"), microscope=scope, magnification=val(first, "Magnification"), exposure_s=val(first, "ExposureTime"),
                binning=val(first, "Binning"), spot=val(first, "SpotSize"), defocus_um=val(first, "Defocus"),
                started=_time(first.get("DateTime")), finished=_time(last.get("DateTime")), software="SerialEM", missing=missing, lift=lift or None)
    name = os.path.splitext(os.path.basename(doc[:-5]))[0]
    return Mosaic(name=name, source="serialem", pixel_size_nm=px[0] / 10, tiles=tiles, scanned=False, fill_value=None,
                  info={k: v for k, v in info.items() if v is not None}, reference=ref if len(ref) == len(tiles) else None)
