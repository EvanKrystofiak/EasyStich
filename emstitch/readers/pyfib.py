"""pyFIB tile sets (Zeiss SEM): a folder with tileset.json and one 8 bit image per tile."""
from __future__ import annotations

import json
import math
import ntpath
import os
import re
from datetime import datetime, timezone

import numpy as np

from ..model import Mosaic, Tile
from .atlas import _landing_groups

NAME = "pyFIB tile set (tileset.json)"
DOC = "tileset.json"
SCHEMA = "pytile.tileset."
EIGHT_BIT = 257.0           # 255 becomes 65535, so averages at joins and between pixels keep their fractions


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _ours(path):
    """Other programs also write files called tileset.json. One that cannot be read counts, so that ``read`` can say why."""
    try:
        d = _load(path)
    except OSError:
        return False
    except ValueError:
        return True
    return isinstance(d, dict) and str(d.get("schema", "")).startswith(SCHEMA)


def _doc(path):
    """tileset.json for a path given as that file or as its folder."""
    p = os.path.join(path, DOC) if os.path.isdir(path) else path
    return p if os.path.basename(p).lower() == DOC and os.path.isfile(p) and _ours(p) else None


def find(folder, files):
    return [p for f in files if f.lower() == DOC and _ours(p := os.path.join(folder, f))]


def can_read(path):
    return _doc(path) is not None


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _matrix(d):
    """How far the picture moves (right, down) per stage movement (x, y), and whether pyFIB measured it."""
    for m in ((d.get("stage_model") or {}).get("image_per_stage"),
              ((d.get("acquisition") or {}).get("plan") or {}).get("image_per_stage")):
        try:
            m = np.array(m, float)
        except (TypeError, ValueError):
            continue
        if m.shape == (2, 2) and np.isfinite(m).all() and abs(np.linalg.det(m)) > 0.1:
            return m, bool((d.get("stage_model") or {}).get("calibrated"))
    return np.diag([-1.0, 1.0]), False


def read(path) -> Mosaic:
    doc = os.path.abspath(_doc(path))
    folder = os.path.dirname(doc)
    try:
        d = _load(doc)
        listed = [dict(name=str(t["name"]), file=ntpath.basename(t["image"]), width=int(t["width_px"]), height=int(t["height_px"]),
                       rows=int(t.get("valid_rows") or t["height_px"]), px=float(t["pixel_size_m"]) * 1e9,
                       stage=(float(t["stage"]["x_m"]), float(t["stage"]["y_m"])), info=t.get("info") or {}) for t in d["tiles"]]
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{doc!r} is damaged or incomplete ({type(e).__name__}: {e})") from e
    found = [t for t in listed if os.path.isfile(os.path.join(folder, t["file"]))]
    if len(found) < 2:
        raise ValueError(f"Only {len(found)} of the {len(listed)} tile images listed in {doc!r} can be found next to it")
    px = found[0]["px"]
    if not px > 0 or any(abs(t["px"] / px - 1) > 1e-3 for t in found):
        raise ValueError(f"The tiles in {folder!r} were recorded at different pixel sizes, which is not supported")
    order = {id(t): t["info"].get("order", k) for k, t in enumerate(listed)}
    found.sort(key=lambda t: order[id(t)])
    M, calibrated = _matrix(d)
    pos = np.array([t["stage"] for t in found]) @ M.T * 1e9 / px
    pos -= pos.min(0)
    tiles = [Tile(name=t["name"], path=os.path.join(folder, t["file"]), width=t["width"], height=t["height"], nominal=(float(x), float(y)), order=k,
                  row=int(t["info"].get("row", 0)), col=int(t["info"].get("col", 0)), rows_used=min(t["rows"], t["height"]), scale=EIGHT_BIT)
             for k, (t, (x, y)) in enumerate(zip(found, pos))]
    _landing_groups(tiles, tiles[0].width / 4)
    have = {t["name"] for t in found}
    name = str(d.get("name") or os.path.basename(folder))
    plan = (d.get("acquisition") or {}).get("plan") or {}
    names = [t["name"] for t in listed] + [f"{name}_{t['name']}" for t in plan.get("targets") or [] if isinstance(t, dict) and "name" in t]
    missing = [n for n in dict.fromkeys(names) if n not in have]
    return Mosaic(name=re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(". ") or os.path.basename(folder), source="pyfib", pixel_size_nm=px, tiles=tiles,
                  scanned=True, fill_value=0, info=_info(d, found, missing, M if calibrated else None, px),
                  preview=next((p for p in [os.path.join(folder, "mosaic", name + "_preview.png")] if os.path.isfile(p)), None),
                  reference=_reference(os.path.join(folder, "mosaic", name + "_mosaic.json"), px))


def _info(d, found, missing, calibration, px):
    """Acquisition facts for display; anything missing is left out."""
    first, acq, version = found[0]["info"], d.get("acquisition") or {}, (d.get("pyfib") or {}).get("version")

    def num(v, scale=1.0):
        return v * scale if _is_number(v) else None

    def when(t):
        s = t["info"].get("captured_unix_s")
        return datetime.fromtimestamp(s, timezone.utc).isoformat() if _is_number(s) else None

    out = dict(kv=num(first.get("eht_v"), 1e-3), detector=first.get("detector"), magnification=num(first.get("sem_magnification_x")),
               dwell_us=num(first.get("frame_time_ms"), 1e3 / (found[0]["width"] * found[0]["height"])), settle_s=num(acq.get("settle_s")),
               started=when(found[0]), finished=when(found[-1]), software=f"pyFIB {version}" if version else "pyFIB", missing=missing, value_scale=EIGHT_BIT)
    notes = []
    if calibration is not None:
        s = math.sqrt(abs(np.linalg.det(calibration)))
        if abs(s - 1) > 0.03:
            notes.append(f"Stage and pixel size disagree: in pyFIB's stage calibration the picture moves {100 * abs(1 - s):.1f} % {'less' if s < 1 else 'more'} "
                         f"than the stage. If the stage is right, one pixel is {px / s:.4g} nm and not {px:.4g} nm. The joins are not affected, "
                         "but the scale in the saved files may be off by this much.")
    cut = [t["name"] for t in found if t["rows"] < t["height"]]
    if cut:
        notes.append(f"Scans that stopped before the last line, used as far as they go: {', '.join(cut)}.")
    if notes:
        out["notes"] = notes
    return {k: v for k, v in out.items() if v is not None}


def _reference(path, px_nm):
    """pyFIB's own stitch (one whole-pixel shift per tile), used only for comparison in the report."""
    try:
        m = _load(path)
        if abs(m["mosaic"]["pixel_size_m"] * 1e9 / px_nm - 1) > 1e-3:
            return None
        return {t["name"]: (np.eye(2), np.array([float(t["x_px"]), float(t["y_px"])])) for t in m["tiles"]} or None
    except OSError:
        return None
    except (ValueError, KeyError, TypeError) as e:
        print(f"WARNING: could not read pyFIB's own stitch for comparison ({e})")
        return None
