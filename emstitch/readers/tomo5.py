"""Search maps of Thermo Fisher Tomography 5 (Krios, Glacios): a folder with one .mrc per tile and SearchMap.dm."""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET

from .. import mrc
from ..model import Mosaic, Tile

NAME = "Tomo5 search map (SearchMap.dm with Tile_*.mrc)"
DOC = "searchmap.dm"


def _kid(e, *names):
    """Descendant reached by tag names, whatever their namespaces, or None."""
    for n in names:
        e = next((c for c in e if c.tag.rpartition("}")[2] == n), None) if e is not None else None
    return e


def _text(e, *names):
    e = _kid(e, *names)
    return e.text if e is not None else None


def _num(e, *names):
    try:
        return float(_text(e, *names))
    except (TypeError, ValueError):
        return None


def _all(e, *names):
    """The entries of the list reached by tag names, none if it is not there."""
    e = _kid(e, *names)
    return [] if e is None else list(e)


def _listed(root):
    """(file name without .mrc, place in Tomo5's own map as x, y, width, height, stage x and y in µm) per tile, as acquired."""
    out = []
    for t in _all(root, "Tiles", "_items"):
        name = _text(t, "TileImageReference", "BaseFileName")
        at = [_num(t, "AtlasPixelPosition", k) for k in ("x", "y", "width", "height")]
        if name and None not in at and min(at[2:]) > 0:             # the list is padded with empty entries
            stage = [_num(t, "StagePosition", k) for k in "XY"]
            out.append((os.path.basename(name.replace("\\", "/")), at, None if None in stage else [v * 1e6 for v in stage]))
    return out


def _doc(path):
    """The SearchMap.dm for a path given as that file, as a tile next to it, or as the folder."""
    folder = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(path) and not os.path.basename(path).lower().startswith(("searchmap.", "tile_")):
        return None
    p = os.path.join(folder, "SearchMap.dm")
    return p if os.path.isfile(p) else None


def find(folder, files):
    """The search map in one folder. Maps of a single tile have nothing to stitch and are left out."""
    for f in files:
        if f.lower() == DOC:
            p = os.path.join(folder, f)
            try:
                return [] if len(_listed(ET.parse(p).getroot())) == 1 else [p]
            except (OSError, ET.ParseError):
                return [p]                                          # listed, so that reading it can say what is wrong
    return []


def can_read(path):
    return _doc(path) is not None


def _ranks(v, gap):
    """Row or column number of each position, from 1. Positions closer than ``gap`` share a number."""
    order = sorted(range(len(v)), key=v.__getitem__)
    out, n = [1] * len(v), 1
    for a, b in zip(order, order[1:]):
        n += v[b] - v[a] > gap
        out[b] = n
    return out


def _smooth(dose):
    """Blur (px) that gathers about 250 electrons, for a 6 % noise level; 0 when the usual filter gathers more anyway."""
    s = math.sqrt(250 / (4 * math.pi * dose)) if dose and dose > 0 else 0.0
    return min(s, 8.0) if s > 2 else 0.0


def _facts(folder, name):
    """Root of a tile's own .xml file, or None."""
    try:
        return ET.parse(os.path.join(folder, name + ".xml")).getroot()
    except (OSError, ET.ParseError):
        return None


def read(path) -> Mosaic:
    doc = os.path.abspath(_doc(path))
    folder = os.path.dirname(doc)
    try:
        root = ET.parse(doc).getroot()
    except ET.ParseError as e:
        raise ValueError(f"{doc!r} is damaged or incomplete ({e})") from e
    listed = _listed(root)
    if not listed:
        raise ValueError(f"{doc!r} lists no tiles, so their layout is unknown")
    if len(listed) == 1:
        raise ValueError("This search map is a single image, so there is nothing to stitch")
    found, missing = [], []
    for k, (name, at, stage) in enumerate(listed):
        p = os.path.join(folder, name + ".mrc")
        try:
            found.append((k, name, p, at, stage, mrc.header(p)))
        except (OSError, ValueError):                               # not copied, or only in part
            missing.append(name)
    if len(found) < 2:
        raise ValueError(f"Only {len(found)} of the {len(listed)} tiles of this search map can be read in {folder!r}")
    h = found[0][5]
    if any((f[5].nx, f[5].ny) != (h.nx, h.ny) for f in found):
        raise ValueError(f"The tiles in {folder!r} differ in size, which is not supported")
    first, last = (_facts(folder, f[1]) for f in (found[0], found[-1]))
    size = _num(first, "SpatialScale", "pixelSize", "x", "numericValue")
    px = size * 1e9 if size else h.angstrom / 10
    if not px > 0:
        raise ValueError(f"No pixel size in {folder!r}")
    # Dark areas hold only a few counts per pixel. Whole numbers are too coarse for their averages, so use more of the 16 bits.
    top, low = max(f[5].maximum for f in found), min(f[5].minimum for f in found)
    scale = float(min(10, max(1, 60000 // max(top, 1))))
    lift = float(1 - math.floor(low * scale)) if low < 0 else 0.0
    # Tomo5 shrinks large maps, so its positions are in pixels of that size.
    pos = [(at[0] * h.nx / at[2], at[1] * h.ny / at[3]) for _, _, _, at, _, _ in found]
    x0, y0 = min(p[0] for p in pos), min(p[1] for p in pos)
    rows, cols = _ranks([p[1] for p in pos], h.ny / 2), _ranks([p[0] for p in pos], h.nx / 2)
    tiles = [Tile(name=name, path=p, section=0, bottom_up=False, scale=scale, lift=lift, width=h.nx, height=h.ny, order=k,
                  nominal=(x - x0, y - y0), row=r, col=c, meta=dict(stage=stage))
             for (k, name, p, _, stage, _), (x, y), r, c in zip(found, pos, rows, cols)]
    scope = ("microscopeData",)
    optics, when = (*scope, "optics"), (*scope, "acquisition", "acquisitionDateTime")
    volts, defocus = _num(first, *scope, "gun", "AccelerationVoltage"), _num(first, *optics, "Defocus")
    custom = {_text(c, "Key"): _kid(c, "Value") for c in _all(first, "CustomData")}
    detector = next((v.text for k, v in custom.items() if k and k.endswith("CommercialName") and v is not None), None)
    dose = _num(custom.get("DoseOnCamera"))                         # electrons per pixel
    info = dict(kv=volts / 1000 if volts else None, detector=detector or _text(first, *scope, "acquisition", "camera", "Name"),
                magnification=_num(first, *optics, "TemMagnification", "NominalMagnification"),
                exposure_s=_num(first, *scope, "acquisition", "camera", "ExposureTime"),
                binning=_num(first, *scope, "acquisition", "camera", "Binning", "x"), spot=_num(first, *optics, "SpotIndex"),
                defocus_um=defocus * 1e6 if defocus is not None else None, electrons_px=dose, started=_text(first, *when), finished=_text(last, *when),
                software="Tomography 5", missing=missing, lift=lift or None, value_scale=scale)
    return Mosaic(name=os.path.basename(folder), source="tomo5", pixel_size_nm=px, tiles=tiles, scanned=False, fill_value=None, bends=True, smooth=_smooth(dose),
                  info={k: v for k, v in info.items() if v is not None})
