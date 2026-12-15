"""Measures displacement at many points inside each tile overlap.

For a pair (a, b) a feature at p in tile b is found in tile a at p + d0 + s, where d0 is
the nominal offset between the tiles and s is what we measure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import camera
from .cache import BIN
from .model import overlap_in_b


@dataclass
class MatchConfig:
    search: int = 600            # coarse search radius, px
    coarse_len: int = 1500       # coarse window length along the seam
    coarse_step: int = 500
    # Fine patches. On a scanned image everything in one line shares the same drift, so patches are
    # wide and short: that follows fast drift and reaches the first scan lines, where it is fastest.
    patch: tuple = (700, 140)    # width, height
    step: tuple = (700, 100)     # largest spacing in x and y
    camera_search: int = 400               # for images exposed all at once
    camera_patch: tuple = (200, 200)       # overlaps of TEM montages are often no wider than this
    camera_step: tuple = (100, 100)
    camera_rescue: int = 60
    fine_search: int = 48
    min_score: float = 0.5
    min_gap: float = 0.08        # best score minus best score elsewhere
    rescue_patch: tuple = (400, 160)
    rescue_search: int = 240


@dataclass
class Seam:
    a: int
    b: int
    pa: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    pb: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    score: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stats: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))  # mean a,b; sd a,b; fine detail a,b
    status: str = "unmatched"    # matched | rescued | unmatched | rejected

    @property
    def ok(self):
        return self.status in ("matched", "rescued") and len(self.pa) > 0


def _filtered(binned, x0, x1, y0, y1, f):
    """Band-passed crop (full-res bounds, multiples of f) at binning f, plus validity."""
    k = f // BIN
    raw = np.asarray(binned[y0 // BIN:y1 // BIN, x0 // BIN:x1 // BIN])
    m = (raw > 0).astype(np.float32)
    a = raw.astype(np.float32)
    if k > 1:
        size = (a.shape[1] // k, a.shape[0] // k)
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        m = (cv2.resize(m, size, interpolation=cv2.INTER_AREA) > 0.999).astype(np.float32)
    a = a * m

    def blur(s):
        # normalised by the mask so that the polygon edge does not become a feature
        return cv2.GaussianBlur(a, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)

    return (blur(0.7 if f >= 4 else 1.0) - blur(80.0 / f)) * m, m


def _ncc(search, templ, min_std=1.0):
    """Best position (sub-pixel), score, score gap to the runner-up, and on-border flag."""
    if templ.std() < min_std or search.shape[0] < templ.shape[0] or search.shape[1] < templ.shape[1]:
        return None
    c = cv2.matchTemplate(search, templ, cv2.TM_CCOEFF_NORMED)
    c[~np.isfinite(c)] = -1
    _, v, _, (x, y) = cv2.minMaxLoc(c)
    rest = c.copy()
    rest[max(0, y - 6):y + 7, max(0, x - 6):x + 7] = -1
    gap = v - float(rest.max())
    if x < 1 or y < 1 or x >= c.shape[1] - 1 or y >= c.shape[0] - 1:
        return x, y, v, gap, True

    def sub(l, r):
        q = l - 2 * v + r
        return float(np.clip(0.5 * (l - r) / q, -0.5, 0.5)) if q < -1e-12 else 0.0

    return x + sub(c[y, x - 1], c[y, x + 1]), y + sub(c[y - 1, x], c[y + 1, x]), v, gap, False


class _Band:
    """The part of a tile that can matter for one overlap, filtered at one binning."""

    def __init__(self, binned, tile, box, f):
        g = 4 * BIN
        self.x0 = int(max(0, np.floor(box[0] / g) * g))
        self.y0 = int(max(0, np.floor(box[2] / g) * g))
        x1 = int(min(tile.width, np.ceil(box[1] / g) * g))
        y1 = int(min(tile.height, np.ceil(box[3] / g) * g))
        self.f = f
        self.im, self.m = _filtered(binned, self.x0, x1, self.y0, y1, f)

    def crop(self, x0, x1, y0, y1):
        """Crop clipped to the band. Returns image, mask and the full-res origin actually used."""
        f, h, w = self.f, *self.im.shape
        i0, j0 = max(0, int(round((x0 - self.x0) / f))), max(0, int(round((y0 - self.y0) / f)))
        i1, j1 = min(w, int(round((x1 - self.x0) / f))), min(h, int(round((y1 - self.y0) / f)))
        return self.im[j0:j1, i0:i1], self.m[j0:j1, i0:i1], self.x0 + i0 * f, self.y0 + j0 * f


def _match_window(A, B, x0, y0, w, h, d, search, min_valid):
    """Match window (x0, y0, w, h) of tile b near p + d in tile a; returns the full offset."""
    t, tm, bx, by = B.crop(x0, x0 + w, y0, y0 + h)
    if t.size == 0 or t.shape[0] * B.f < h - 2 * B.f or t.shape[1] * B.f < w - 2 * B.f or tm.mean() < min_valid:
        return None
    s, sm, ax, ay = A.crop(bx + d[0] - search, bx + d[0] + w + search, by + d[1] - search, by + d[1] + h + search)
    if s.size == 0 or sm.mean() < 0.2:
        return None
    r = _ncc(s, t)
    if r is None or r[4]:
        return None
    return np.array([ax + r[0] * A.f - bx, ay + r[1] * A.f - by]), r[2], r[3]


def _consensus(shifts, weights, tol):
    """Largest group of mutually agreeing shifts."""
    d = np.hypot(*(shifts[:, None] - shifts[None]).transpose(2, 0, 1)) < tol
    return d[np.argmax(d @ weights)]


def _starts(lo, hi, size, step):
    """Evenly spaced window starts from edge to edge, at most ``step`` apart."""
    if hi - lo < size:
        return []
    n = int(np.ceil((hi - lo - size) / step)) + 1
    return np.linspace(lo, hi - size, n) if n > 1 else [(lo + hi - size) / 2]


def _fine(A, B, box, guess, cfg, patch, step, search, min_valid=0.9):
    """Grid of patches filling the true overlap edge to edge. ``guess(p)`` gives the expected
    full offset at p."""
    w, h = min(patch[0], int(box[1] - box[0])), min(patch[1], int(box[3] - box[2]))
    out = []
    for y in _starts(box[2], box[3], h, step[1]):
        for x in _starts(box[0], box[1], w, step[0]):
            c = np.array([x + w / 2, y + h / 2])
            r = _match_window(A, B, x, y, w, h, guess(c), search, min_valid)
            if r is not None and r[1] >= cfg.min_score and r[2] >= cfg.min_gap:
                out.append((*(c - 0.5), *r[0], r[1]))
    return np.array(out).reshape(-1, 5)


def _true_overlap(a, b, d, margin=8):
    return (max(0.0, -d[0]) + margin, min(b.width, a.width - d[0]) - margin,
            max(0.0, -d[1]) + margin, min(b.height, a.height - d[1]) - margin)


def _bands(cache, a, b, box, d0, reach, f):
    ta, tb = cache.mosaic.tiles[a], cache.mosaic.tiles[b]
    bb = (box[0] - reach, box[1] + reach, box[2] - reach, box[3] + reach)
    ab = (bb[0] + d0[0], bb[1] + d0[0], bb[2] + d0[1], bb[3] + d0[1])
    return _Band(cache.binned(a), ta, ab, f), _Band(cache.binned(b), tb, bb, f)


def _match_camera(cache, a, b, d0, reach, cfg, status) -> Seam:
    """Camera images: correlate the whole overlap, however narrow it turns out to be, then refine."""
    ta, tb = cache.mosaic.tiles[a], cache.mosaic.tiles[b]
    seam = Seam(a, b)
    box = _true_overlap(ta, tb, d0, 0)
    if box[1] - box[0] < -reach or box[3] - box[2] < -reach:
        return seam
    r = camera.coarse(*_bands(cache, a, b, box, d0, reach, 4), d0, reach, max(box[1] - box[0], box[3] - box[2]))
    if r is None or r[1] < 0.25 or r[2] < 0.03:
        return seam
    d = r[0]
    tbox = _true_overlap(ta, tb, d)
    if min(tbox[1] - tbox[0], tbox[3] - tbox[2]) < 40:
        return seam
    A, B = _bands(cache, a, b, tbox, d, 160, 2)
    return _finish(cache, seam, _fine(A, B, tbox, lambda p: d, cfg, cfg.camera_patch, cfg.camera_step, 24), 3, status)


def match_pair(cache, a, b, cfg=MatchConfig()) -> Seam:
    """Match with no prior beyond the stage position."""
    ta, tb = cache.mosaic.tiles[a], cache.mosaic.tiles[b]
    if not cache.mosaic.scanned:
        return _match_camera(cache, a, b, np.array(tb.nominal) - np.array(ta.nominal), cfg.camera_search, cfg, "matched")
    d0 = np.array(tb.nominal) - np.array(ta.nominal)
    box = overlap_in_b(ta, tb)
    ex = (box[1] - box[0], box[3] - box[2])
    seam = Seam(a, b)
    A, B = _bands(cache, a, b, box, d0, cfg.search, 4)
    wide = ex[0] >= ex[1]
    ln, wd = min(cfg.coarse_len, max(ex)), min(500, min(ex))
    got = []
    for al in _starts(*(box[:2] if wide else box[2:]), ln, cfg.coarse_step):
        for frac in (0.2, 0.6):
            ac = (box[2] if wide else box[0]) + frac * (min(ex) - wd)
            x, y, w, h = (al, ac, ln, wd) if wide else (ac, al, wd, ln)
            r = _match_window(A, B, x, y, w, h, d0, cfg.search, 0.5)
            if r and r[1] > 0.12 and r[2] > 0.03:
                got.append((x + w / 2, y + h / 2, *r[0], r[1]))
    if not got:
        return seam
    got = np.array(got)
    keep = _consensus(got[:, 2:4], got[:, 4], 40)
    g = got[keep]
    if len(g) < 2 and g[0, 4] < 0.4:
        return seam

    def guess(p):
        near = np.argsort(np.hypot(g[:, 0] - p[0], g[:, 1] - p[1]))[:4]
        return np.median(g[near, 2:4], axis=0)

    d = np.median(g[:, 2:4], axis=0)
    tbox = _true_overlap(ta, tb, d)
    if min(tbox[1] - tbox[0], tbox[3] - tbox[2]) < cfg.patch[1]:
        return seam
    A, B = _bands(cache, a, b, tbox, d, 160, 2)
    return _finish(cache, seam, _fine(A, B, tbox, guess, cfg, cfg.patch, cfg.step, cfg.fine_search), 4, "matched")


def rescue_pair(cache, a, b, d, cfg=MatchConfig()) -> Seam:
    """Retry with smaller patches around offset ``d`` predicted from the rest of the mosaic."""
    if not cache.mosaic.scanned:
        return _match_camera(cache, a, b, d, cfg.camera_rescue, cfg, "rescued")
    ta, tb = cache.mosaic.tiles[a], cache.mosaic.tiles[b]
    seam = Seam(a, b)
    box = _true_overlap(ta, tb, d)
    n = cfg.rescue_patch
    if box[1] - box[0] < n[0] / 2 or box[3] - box[2] < n[1]:
        return seam
    A, B = _bands(cache, a, b, box, d, cfg.rescue_search + 100, 2)
    f = _fine(A, B, box, lambda p: d, cfg, n, (n[0] / 3, n[1] / 2), cfg.rescue_search, min_valid=0.7)
    if len(f):
        f = f[_consensus(f[:, 2:4], f[:, 4], 8)]
    return _finish(cache, seam, f, 3, "rescued")


def _finish(cache, seam, f, need, status):
    if len(f) < need:
        return seam
    # drift is smooth, so a true match has neighbours that agree with it
    near = np.argsort(np.hypot(*(f[:, None, :2] - f[None, :, :2]).transpose(2, 0, 1)), axis=1)[:, 1:7]
    allowed = 4 + 0.06 * np.abs(f[near, 1] - f[:, None, 1])      # fast drift changes over a few lines
    keep = (np.hypot(*(f[near, 2:4] - f[:, None, 2:4]).transpose(2, 0, 1)) < allowed).sum(1) >= 2
    f = f[keep]
    if len(f) < need:
        return seam
    seam.pb, seam.pa, seam.score, seam.status = f[:, :2], f[:, :2] + f[:, 2:4], f[:, 4], status
    seam.stats = _patch_stats(cache, seam, 100 if cache.mosaic.scanned else 50)
    return seam


def _patch_stats(cache, seam, half=100):
    """Brightness, contrast and fine detail of the same tissue as seen by each tile."""
    out = np.full((len(seam.pa), 6), np.nan)
    A, B = cache.binned(seam.a), cache.binned(seam.b)
    h = half // BIN
    for i, (pa, pb) in enumerate(zip(seam.pa, seam.pb)):
        c = []
        for im, p in ((A, pa), (B, pb)):
            x, y = int(p[0] / BIN), int(p[1] / BIN)
            q = np.asarray(im[max(0, y - h):y + h, max(0, x - h):x + h]).astype(np.float32)
            c.append(q if q.shape == (2 * h, 2 * h) and q.min() > 0 and np.mean(q > 64000) < 0.01 else None)
        if c[0] is None or c[1] is None:
            continue
        det = [float((cv2.GaussianBlur(q, (0, 0), 1.2) - cv2.GaussianBlur(q, (0, 0), 2.4)).std()) for q in c]
        out[i] = (c[0].mean(), c[1].mean(), c[0].std(), c[1].std(), *det)
    return out
