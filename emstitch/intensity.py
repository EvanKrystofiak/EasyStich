"""Brightness model fitted from the same tissue seen by two tiles.

    recorded = true + offset_k + ramp_k * (y / H - 1/2) + exposure(n, true)

n is how many times the beam had already scanned that spot. Exposure is its own term because
every later tile is brighter in its overlaps; treating that as a tile offset would build up
into a false brightness ramp across the mosaic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import camera

FADE = 5000.0       # counts below saturation over which the correction fades out


@dataclass
class Intensity:
    offset: np.ndarray
    ramp: np.ndarray
    first: float = 0.0          # added by one earlier scan, at brightness ``ref``
    second: float = 0.0         # added by a second earlier scan
    slope: float = 0.0          # change of ``first`` per unit brightness
    ref: float = 0.0
    white: float = 65534.0      # recorded value of saturated pixels
    detail: np.ndarray | None = None       # relative fine detail, 1 = typical
    before: float = float("nan")           # median brightness step at seams, uncorrected
    after: float = float("nan")

    def correct(self, i, im, u, n, x=0.0):
        """``u`` = y / H - 1/2 and ``n`` = earlier scans, both broadcastable to ``im``."""
        n1, n2 = np.clip(n, 0, 1), np.clip(n - 1, 0, 1)
        b = self.slope * n1
        new = (im - self.offset[i] - self.ramp[i] * u - self.first * n1 - self.second * n2 + b * self.ref) / (1 + b)
        # Clipped pixels carry no brightness to correct: every tile records them as the same
        # value, so shifting them would create a step. Fade the correction out towards the top.
        # The fade must be wider than anything the correction adds, or brightness order would flip.
        fade = max(FADE, 1.5 * float(np.max(-self.offset + np.abs(self.ramp) / 2)))
        keep = np.clip((self.white - im) / fade, 0, 1)
        return im + (new - im) * keep

    def to_dict(self):
        return dict(first_exposure=self.first, second_exposure=self.second, exposure_slope=self.slope,
                    reference=self.ref, offset=self.offset.tolist(), ramp=self.ramp.tolist(),
                    detail=None if self.detail is None else self.detail.tolist(),
                    seam_step_before=self.before, seam_step_after=self.after)


def neutral(mosaic) -> Intensity:
    z = np.zeros(len(mosaic.tiles))
    return Intensity(z, z.copy())


def coverage(cache, sol, j, w):
    """1 inside the imaged area of tile j at mosaic points w, 0 outside."""
    t = cache.mosaic.tiles[j]
    p = sol.to_tile(j, w)
    d = cache.dist(j)
    x, y = np.floor(p[..., 0] / 4).astype(int), np.floor(p[..., 1] / 4).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < d.shape[1]) & (y < d.shape[0])
    out = np.zeros(p.shape[:-1])
    out[ok] = np.asarray(d[y[ok], x[ok]]) > 0
    return out


def near_tiles(mosaic, sol):
    """For each tile, the earlier-scanned tiles whose footprint may overlap it."""
    o = sol.nominal + sol.shift
    out = []
    for i, t in enumerate(mosaic.tiles):
        out.append([j for j, s in enumerate(mosaic.tiles) if s.order < t.order
                    and o[j, 0] - o[i, 0] < t.width + 50 and o[i, 0] - o[j, 0] < s.width + 50
                    and o[j, 1] - o[i, 1] < t.height + 50 and o[i, 1] - o[j, 1] < s.height + 50])
    return out


def relative_detail(seams, T, tiles=None):
    """Sharpness of each tile compared with its neighbors on the same tissue, 1 = typical.

    Pass ``tiles`` for camera images. One side of the frame is often softer than the other, in every tile;
    without a term for that, the small difference at each join would add up from row to row."""
    det = []
    for s in seams:
        g = np.isfinite(s.stats[:, 0]) if s.ok and len(s.stats) else np.zeros(0, bool)
        if g.sum() >= 3:
            side = np.zeros(2) if tiles is None else np.median(
                s.pb[g] / [tiles[s.b].width, tiles[s.b].height] - s.pa[g] / [tiles[s.a].width, tiles[s.a].height], axis=0)
            det.append((s.a, s.b, np.log(np.median(s.stats[g, 5] / s.stats[g, 4])), min(g.sum(), 20), side))
    D = np.zeros((len(det), T + 2)); z = np.zeros(len(det))
    for k, (a, b, v, n, side) in enumerate(det):
        D[k, b], D[k, a], z[k] = np.sqrt(n), -np.sqrt(n), v * np.sqrt(n)
        D[k, T:] = side * np.sqrt(n)
    if tiles is None:
        D = D[:, :T]
    sh = np.linalg.lstsq(np.r_[D, np.eye(T, D.shape[1])], np.r_[z, np.zeros(T)], rcond=None)[0][:T]
    return np.exp(sh - np.median(sh))


def fit(cache, seams, sol, tile_sd=1000.0, ramp_sd=1000.0, patch_sd=500.0):
    mos = cache.mosaic
    if not mos.scanned:
        return camera.fit_intensity(cache, seams, relative_detail(seams, len(mos.tiles), mos.tiles))
    T = len(mos.tiles)
    earlier = near_tiles(mos, sol)
    H = np.array([t.height for t in mos.tiles], float)
    rows, rhs, wt, ia, ib = [], [], [], [], []
    for s in seams:
        if not s.ok or not len(s.stats):
            continue
        g = np.isfinite(s.stats[:, 0])
        if g.sum() < 3:
            continue
        w = sol.to_mosaic(s.a, s.pa[g])
        na, nb = (sum((coverage(cache, sol, j, w) for j in earlier[k]), np.zeros(g.sum())) for k in (s.a, s.b))
        st = s.stats[g]
        rows.append(np.c_[s.pa[g, 1] / H[s.a] - 0.5, s.pb[g, 1] / H[s.b] - 0.5, na, nb, st[:, 0]])
        rhs.append(st[:, 1] - st[:, 0])
        # neighbouring patches repeat each other: let no seam count as more than 20 measurements
        wt.append(np.full(g.sum(), min(1.0, 20 / g.sum())))
        ia.append(np.full(g.sum(), s.a)); ib.append(np.full(g.sum(), s.b))
    if not rows:
        return neutral(mos)
    R, y, wt, ia, ib = (np.concatenate(v) for v in (rows, rhs, wt, ia, ib))
    ua, ub, na, nb, level = R.T
    ref = float(np.median(level))
    m, r = len(y), np.arange(len(y))
    A = np.zeros((m, 2 * T + 3))
    np.add.at(A, (r, ib), 1); np.add.at(A, (r, ia), -1)
    np.add.at(A, (r, T + ib), ub); np.add.at(A, (r, T + ia), -ua)
    d1 = np.clip(nb, 0, 1) - np.clip(na, 0, 1)
    A[:, 2 * T] = d1
    A[:, 2 * T + 1] = np.clip(nb - 1, 0, 1) - np.clip(na - 1, 0, 1)
    A[:, 2 * T + 2] = d1 * (level - ref)
    prior = np.diag(np.r_[np.full(T, tile_sd ** -2), np.full(T, ramp_sd ** -2), 1e-10, 1e-10, 1e-2])
    w = wt.copy()
    for _ in range(15):
        x = np.linalg.solve((A * (w / patch_sd ** 2)[:, None]).T @ A + prior, A.T @ (w * y / patch_sd ** 2))
        w = wt / np.maximum(1, np.abs(A @ x - y) / (1.5 * patch_sd))
    return Intensity(x[:T], x[T:2 * T], *map(float, x[2 * T:]), ref=ref, detail=relative_detail(seams, T),
                     before=float(np.median(np.abs(y))), after=float(np.median(np.abs(y - A @ x))))
