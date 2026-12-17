"""Fibics/Zeiss Atlas 5 mosaics: a region folder holding MosaicInfo_*.ve-mif and Tile_r*-c*.tif."""
from __future__ import annotations

import glob
import ntpath
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

from ..model import Mosaic, Tile

NAME = "Atlas 5 region folder (.ve-mif)"


def _mif(path):
    if path.lower().endswith(".ve-mif"):
        return path if os.path.isfile(path) else None
    hits = sorted(glob.glob(os.path.join(glob.escape(path), "*.ve-mif")))
    if len(hits) > 1:
        raise ValueError(f"Several .ve-mif files in {path!r}; pass the one you want")
    return hits[0] if hits else None


def find(folder, files):
    """Mosaics in one folder, given the names of the files in it."""
    return [os.path.join(folder, f) for f in sorted(files) if f.lower().endswith(".ve-mif")]


def can_read(path):
    return _mif(path) is not None


def read(path) -> Mosaic:
    mif = _mif(path)
    folder = os.path.dirname(os.path.abspath(mif))
    try:
        root = ET.parse(mif).getroot()
        px_nm = float(root.findtext("PixelSize"))
        w = int(root.findtext("TileInfo/TileWidth"))
        h = int(root.findtext("TileInfo/TileHeight"))
    except (ET.ParseError, TypeError, ValueError) as e:
        raise ValueError(f"The Atlas file is damaged or not a mosaic description: {mif} ({e})") from e
    tiles, missing = [], []
    for t in root.find("Tiles").iter("Tile"):
        # The file records the path on the acquisition computer; only the name is still valid.
        base = ntpath.basename(t.findtext("Filename"))
        p = os.path.join(folder, base)
        if not os.path.isfile(p):
            missing.append(base)
            continue
        sx, sy = (float(t.findtext(k)) * 1000.0 / px_nm for k in ("StageX", "StageY"))
        tiles.append(Tile(name=os.path.splitext(base)[0], path=p, width=w, height=h,
                          nominal=(sx, -sy), order=0, row=int(t.get("row")), col=int(t.get("col")),
                          meta={"start": t.findtext("StartTime"), "wd": float(t.findtext("WD") or "nan")}))
    if not tiles:
        raise ValueError(f"No tile images found next to {mif!r}")
    if missing:
        print(f"WARNING: {len(missing)} tile(s) listed in the .ve-mif are not on disk: {', '.join(missing)}")
    tiles.sort(key=lambda t: t.meta["start"])
    ox = min(t.nominal[0] for t in tiles)
    oy = min(t.nominal[1] for t in tiles)
    for i, t in enumerate(tiles):
        t.order = i
        t.nominal = (t.nominal[0] - ox, t.nominal[1] - oy)
    _landing_groups(tiles)
    # the name becomes a folder name
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", root.findtext("ReferenceInfo/Name") or "").strip(". ")
    return Mosaic(name=name or os.path.basename(folder), source="atlas5",
                  pixel_size_nm=px_nm, tiles=tiles, scanned=True, fill_value=0, info=dict(_info(root), missing=missing),
                  preview=next(iter(glob.glob(os.path.join(glob.escape(folder), "StageStitchedOverview*.jpg"))), None),
                  reference=_reference(os.path.splitext(mif)[0] + ".ve-updates", px_nm))


def _info(root):
    """Acquisition facts for display; anything missing is left out."""
    def num(path, scale=1.0):
        try:
            return float(root.findtext(path)) * scale
        except (TypeError, ValueError):
            return None

    out = dict(dwell_us=num("DwellTime", 1e-3), line_average=num("LineAveraging"), kv=num("SetupInfo/Beam/AccV", 1e-3),
               current_na=num("SetupInfo/Beam/BeamI", 1e-3), settle_s=num("StageSettleTime"),
               detector=root.findtext("SetupInfo/Signal/Detector"), started=root.findtext("Date"),
               finished=root.findtext("DateFinished"), software=root.findtext("Application"))
    return {k: v for k, v in out.items() if v is not None}


def _landing_groups(tiles, least=1.0):
    """Stage backlash depends on the last x move, which a row change does not reset. ``least``: px that count as a move."""
    move = [b.nominal[0] - a.nominal[0] for a, b in zip(tiles, tiles[1:])]
    moves = [m for m in move if abs(m) > least]
    last = moves[0] if moves else 0.0
    for t, m in zip(tiles, [0.0] + move):
        if abs(m) > least:
            last = m
        t.group = "+x" if last > 0 else "-x" if last < 0 else "all"


def _reference(path, px_nm):
    """Atlas's own solution, used only for comparison in the report."""
    if not os.path.isfile(path):
        return None
    try:
        out = {}
        for t in ET.parse(path).getroot().findall("Tile"):
            g = {k: float(t.findtext(f"ParentTransform/{k}")) for k in ("M11", "M12", "M21", "M22", "M41", "M42")}
            w, h = int(t.findtext("Width")), int(t.findtext("Height"))
            s = 1000.0 / px_nm
            # Atlas: row vectors, unit-square tile with v up, micrometres, y up. Here: pixels, y down.
            m = s * np.array([[g["M11"] / w, -g["M21"] / h], [-g["M12"] / w, g["M22"] / h]])
            off = s * np.array([g["M41"] + g["M21"], -(g["M42"] + g["M22"])])
            out[t.findtext("Name")] = (m, off)
        return out or None
    except (ET.ParseError, TypeError, ValueError) as e:
        print(f"WARNING: could not read Atlas's solution for comparison ({e})")
        return None
