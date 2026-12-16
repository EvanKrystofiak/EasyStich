"""Montages of camera images (TEM): the whole tile is exposed at once, so there is no drift curve.

    mosaic(p) = p + nominal + shift_i + lens(q) + warp_i(q),    q = (p - centre) / (W / 2)

``lens`` is the distortion of the imaging lenses, a polynomial of degree 2 to 3 shared by all tiles.
``warp_i`` is a gentle polynomial of degree 1 to 3 for each tile. It is needed because thin sections
stretch under the beam and because refocusing changes rotation and magnification a little; tiles that
overlap may have been recorded many minutes apart. The warps average to zero over all tiles, so the
mosaic keeps the scale and rotation of the typical tile.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import scipy.sparse as sp
from scipy import fft
from scipy.sparse.linalg import spsolve


def _terms(lo, hi):
    return [(i, d - i) for d in range(lo, hi + 1) for i in range(d, -1, -1)]


def _poly(q, terms):
    x, y = q[..., 0], q[..., 1]
    return np.stack([x ** i * y ** j for i, j in terms], -1) if terms else np.zeros(x.shape + (0,))


LENS = _terms(2, 3)
WARP = _terms(1, 3)


def norm(t, p):
    """Tile pixels to coordinates that run from -1 to 1 across the tile's width."""
    return (np.asarray(p, float) - [(t.width - 1) / 2, (t.height - 1) / 2]) / (t.width / 2)


class CameraSolution:
    """Maps between tile and mosaic pixels."""

    def __init__(self, mosaic, shift, lens, warp, landing=None):
        self.mosaic, self.shift, self.lens, self.warp, self.landing = mosaic, shift, lens, warp, landing
        self.nominal = np.array([t.nominal for t in mosaic.tiles])

    def _local(self, i, p):
        q = norm(self.mosaic.tiles[i], p)
        return _poly(q, LENS) @ self.lens + _poly(q, WARP) @ self.warp[i]

    def to_mosaic(self, i, p):
        p = np.asarray(p, float)
        return p + self.nominal[i] + self.shift[i] + self._local(i, p)

    def to_tile(self, i, w):
        t = self.mosaic.tiles[i]
        base = np.asarray(w, float) - self.nominal[i] - self.shift[i]
        # A polynomial runs away far outside the tile; points there only need to stay outside.
        lim = 0.1 * t.width
        box = lambda p: np.clip(p, -lim, [t.width + lim, t.height + lim])
        p = base
        for _ in range(8):
            p = base - self._local(i, box(p))
        return p

    def residuals(self, seam):
        return self.to_mosaic(seam.a, seam.pa) - self.to_mosaic(seam.b, seam.pb)

    def warp_rms(self, i):
        """Typical size of tile i's own warp, px."""
        t = self.mosaic.tiles[i]
        g = np.stack(np.meshgrid(np.linspace(0, t.width, 9), np.linspace(0, t.height, 9)), -1)
        d = _poly(norm(t, g), WARP) @ self.warp[i]
        return float(np.sqrt((d ** 2).sum(-1).mean()))

    def lens_grid(self, n=9):
        """Rows of x, y, dx, dy in px on a grid over the tile. Shift, rotation and scale are taken out, since
        they say nothing about the lens."""
        t = self.mosaic.tiles[0]
        g = np.stack(np.meshgrid(np.linspace(0, t.width - 1, n), np.linspace(0, t.height - 1, n)), -1).reshape(-1, 2)
        d = _poly(norm(t, g), LENS) @ self.lens
        x, y = norm(t, g).T
        o, z = np.ones(len(x)), np.zeros(len(x))
        A = np.r_[np.c_[o, z, x, -y], np.c_[z, o, y, x]]
        e = d.T.ravel()
        d = (e - A @ np.linalg.lstsq(A, e, rcond=None)[0]).reshape(2, -1).T
        return np.c_[g, d]

    def to_dict(self):
        return dict(lens_terms=LENS, lens=self.lens.tolist(), warp_terms=WARP, tiles=[
            dict(name=t.name, row=t.row, col=t.col, nominal=list(map(float, t.nominal)),
                 shift=self.shift[i].tolist(), warp=self.warp[i].tolist())
            for i, t in enumerate(self.mosaic.tiles)])


def _system(mosaic, seams, cfg):
    """Sparse data matrix, right-hand side, prior matrix and what is needed to read the solution."""
    tiles, T, q, K = mosaic.tiles, len(mosaic.tiles), 1 + len(WARP), len(LENS)
    nom = np.array([t.nominal for t in tiles])
    o_lens, o_land = T * q, T * q + K
    n = o_land + 3                        # expected landing: constant and two linear terms
    idx = [np.concatenate([np.full(len(s.pa), getattr(s, k)) for s in seams]) if seams else np.zeros(0, int) for k in "ab"]
    pts = [np.concatenate([getattr(s, k) for s in seams]) if seams else np.zeros((0, 2)) for k in ("pa", "pb")]
    m = len(idx[0])
    size = np.array([[t.width, t.height] for t in tiles], float)
    M = sp.csr_matrix((m, n))
    for i, p, sign in zip(idx, pts, (1.0, -1.0)):
        u = (p - (size[i] - 1) / 2) / (size[i, :1] / 2)
        B = np.c_[np.ones(m), _poly(u, WARP), _poly(u, LENS)] * sign
        c = np.c_[i[:, None] * q + np.arange(q), np.tile(o_lens + np.arange(K), (m, 1))]
        M = M + sp.csr_matrix((B.ravel(), (np.repeat(np.arange(m), q + K), c.ravel())), (m, n))
    rhs = nom[idx[1]] + pts[1] - nom[idx[0]] - pts[0]
    # priors
    cen = (nom - nom.mean(0)) / max(np.ptp(nom, axis=0).max(), 1.0)
    r = np.arange(T)
    land = sp.csr_matrix((np.r_[np.ones(T), -np.ones(T), -cen[:, 0], -cen[:, 1]] / cfg.anchor_px,
                          (np.r_[r, r, r, r], np.r_[r * q, np.full(T, o_land), np.full(T, o_land + 1), np.full(T, o_land + 2)])), (T, n))
    sd = np.full(n, np.inf)
    for j, (a, b) in enumerate(WARP):
        sd[1 + j:o_lens:q] = cfg.warp[a + b - 1] * size[0, 0] / 2
    sd[o_lens:o_land], sd[o_land:] = cfg.lens * size[0, 0] / 2, 1e5
    tie = sp.csr_matrix((n, n))
    if mosaic.bends:
        # Narrow joins show the terms xy, x2y and xy2. x2, y2, x3 and y3 only look like a different stage calibration, and
        # left free they run away. So x2 and y2 stay near zero, and for the others: a lens makes radial (r2 x, r2 y) and spiral (-r2 y, r2 x) distortion: x3 goes with xy2 and y3 with x2y.
        at = {t: o_lens + i for i, t in enumerate(LENS)}
        for t, i in at.items():
            sd[i] = (cfg.lens_tie if t in ((2, 0), (0, 2)) else cfg.strong_lens) * size[0, 0] / 2
        a, b = [at[3, 0], at[0, 3]], [at[1, 2], at[2, 1]]
        D = sp.csr_matrix(([1.0, 1.0, -1.0, -1.0], ([0, 1, 0, 1], a + b)), (2, n))
        tie = D.T @ D / (cfg.lens_tie * size[0, 0] / 2) ** 2
    mean = sp.csr_matrix((np.full(T * q, 10.0), (np.tile(np.arange(q), T), np.arange(T * q))), (q, n))
    mean = sp.diags(np.r_[1.0 / T, np.ones(q - 1)]) @ mean             # overall position is arbitrary
    P = land.T @ land + sp.diags(1 / sd ** 2) + mean.T @ mean + tie

    def solution(x):
        c = x[:o_lens].reshape(T, q, 2)
        return CameraSolution(mosaic, c[:, 0], x[o_lens:o_land], c[:, 1:], landing=x[o_land] + cen @ x[o_land + 1:])

    return M, rhs, P, solution


def solve(mosaic, seams, cfg) -> CameraSolution:
    M, rhs, P, solution = _system(mosaic, [s for s in seams if s.ok], cfg)
    m, n = M.shape
    w = np.ones(m)
    for k in range(16):
        loss = (30, 10, 5)[k] if k < 3 else cfg.loss_px
        Mw = sp.diags(w / cfg.match_px ** 2) @ M
        x = spsolve((M.T @ Mw + P).tocsc(), Mw.T @ rhs).reshape(n, 2)
        new = 1 / (1 + ((M @ x - rhs) ** 2).sum(1) / loss ** 2)
        done = k > 3 and (m == 0 or np.abs(new - w).max() < 1e-3)
        w = new
        if done:
            break
    return solution(x)


def reject_gross(mosaic, seams, cfg) -> CameraSolution:
    """Reject joins that contradict the others, then return the solution without them.

    Tiles may rotate and stretch a little here: judged with rigid tiles, long correct joins between wide
    tiles look wrong by tens of px. Each join counts once and by its absolute error, so a false one
    cannot drag its good neighbors along as long as the overlaps form loops."""
    while True:
        ok = [s for s in seams if s.ok]
        if not ok:
            break
        M, rhs, P, _ = _system(mosaic, ok, cfg)
        n = M.shape[1]
        size = np.array([len(s.pa) for s in ok])
        at = np.r_[0, np.cumsum(size)]
        e = np.ones(len(ok))
        for _ in range(25):
            w = np.repeat(1 / np.maximum(e, 1.0) / size, size) * 20
            x = spsolve((M.T @ sp.diags(w) @ M + P).tocsc(), M.T @ (rhs * w[:, None])).reshape(n, 2)
            r = np.hypot(*(M @ x - rhs).T)
            new = np.array([np.median(r[i:j]) for i, j in zip(at, at[1:])])
            done = np.abs(new - e).max() < 0.2
            e = new
            if done:
                break
        if e.max() <= cfg.gross_camera_px:
            break
        ok[int(np.argmax(e))].status = "rejected"
    return solve(mosaic, seams, cfg)


# -------------------------------------------------------------------------------- matching
def masked_ncc(A, ma, B, mb, least):
    """Correlation for every whole-pixel shift s, where pixel q of B lies on pixel q + s of A. Only pixels
    valid in both count, so the images may overlap partly. Shifts with fewer than ``least`` common pixels give -1."""
    sh = [fft.next_fast_len(a + b - 1, real=True) for a, b in zip(A.shape, B.shape)]
    f = lambda v: fft.rfft2(v, sh)
    back = lambda v: fft.irfft2(v, sh)
    A, B = A * ma, B * mb
    fa, fma, fa2 = f(A), f(ma), f(A * A)
    gb, gmb, gb2 = (np.conj(f(v)) for v in (B, mb, B * B))
    cnt = np.maximum(np.rint(back(fma * gmb)), 0)
    n = np.maximum(cnt, 1)
    sa, sb = back(fa * gmb), back(fma * gb)
    va, vb = back(fa2 * gmb) - sa ** 2 / n, back(fma * gb2) - sb ** 2 / n
    den = np.sqrt(np.maximum(va, 0) * np.maximum(vb, 0))
    ok = (cnt >= least) & (den > 1e-3 * max(den.max(), 1e-9))
    return np.where(ok, (back(fa * gb) - sa * sb / n) / np.maximum(den, 1e-9), -1)


def coarse(A, B, d0, reach, length, narrow=60):
    """Offset between two bands near ``d0``: (offset, score, gap to the runner-up) or None.
    ``length`` is the expected long side of the overlap, ``narrow`` the least acceptable short side, px."""
    f = A.f
    if min(*A.im.shape, *B.im.shape) < narrow / f:
        return None
    C = masked_ncc(A.im, A.m, B.im, B.m, 0.6 * length / f * narrow / f)
    H, W = C.shape
    off = np.array([A.x0 - B.x0, A.y0 - B.y0])
    sy, sx = np.arange(H) - H // 2, np.arange(W) - W // 2
    C = np.roll(C, (H // 2, W // 2), (0, 1))
    C = np.where((np.abs(sy * f + off[1] - d0[1]) <= reach)[:, None] & (np.abs(sx * f + off[0] - d0[0]) <= reach)[None], C, -1)
    y, x = np.unravel_index(C.argmax(), C.shape)
    v = float(C[y, x])
    if v <= 0:
        return None
    rest = C.copy()
    rest[max(0, y - 6):y + 7, max(0, x - 6):x + 7] = -1

    def sub(l, r):
        k = l - 2 * v + r
        return float(np.clip(0.5 * (l - r) / k, -0.5, 0.5)) if min(l, r) > -1 and k < -1e-12 else 0.0

    dx = sub(C[y, x - 1], C[y, x + 1]) if 0 < x < W - 1 else 0.0
    dy = sub(C[y - 1, x], C[y + 1, x]) if 0 < y < H - 1 else 0.0
    return np.array([(sx[x] + dx) * f + off[0], (sy[y] + dy) * f + off[1]]), v, v - float(rest.max())


# -------------------------------------------------------------------------------- brightness
@dataclass
class CameraIntensity:
    """recorded = true * gain_i * shading(q), with the shading shared by all tiles."""
    gain: np.ndarray
    shading: np.ndarray                     # coefficients of log shading, SHADE terms
    aspect: float                           # height / width of a tile
    detail: np.ndarray | None = None
    before: float = float("nan")
    after: float = float("nan")

    def correct(self, i, im, v, n, u=0.0):
        """``u`` and ``v`` = x / W - 1/2 and y / H - 1/2."""
        u, v = np.broadcast_arrays(np.clip(u, -0.55, 0.55) * 2, np.clip(v, -0.55, 0.55) * 2 * self.aspect)
        s = sum((c * u ** a * v ** b for c, (a, b) in zip(self.shading, SHADE)), np.zeros(u.shape, np.float32))
        return im / (self.gain[i] * np.exp(s)).astype(np.float32)

    def to_dict(self):
        return dict(gain=self.gain.tolist(), shading_terms=SHADE, log_shading=self.shading.tolist(),
                    detail=None if self.detail is None else self.detail.tolist(),
                    seam_step_before=self.before, seam_step_after=self.after)


SHADE = _terms(1, 4)


def shading(cache, least=12):
    """Uneven illumination, from the average of many tiles: tissue averages out, the beam does not.
    Joins cannot show it, because opposite edges of a frame are equally dim. Returns log coefficients."""
    tiles = cache.mosaic.tiles
    small = []
    for i in range(len(tiles)):
        b = np.asarray(cache.binned(i))
        small.append(cv2.resize(b[:b.shape[0] // 16 * 16, :b.shape[1] // 16 * 16].astype(np.float32), None, fx=1 / 16, fy=1 / 16,
                                interpolation=cv2.INTER_AREA))
    a = np.stack(small)
    med = np.median(a, axis=(1, 2))
    good = (a > 0.6 * np.median(med[med > 0.5 * med.max()])).mean((1, 2)) > 0.98         # fully on the specimen
    if good.sum() < least:
        return np.zeros(len(SHADE))
    s = np.log(np.median(a[good] / med[good, None, None], axis=0))
    t = tiles[0]
    h, w = s.shape
    g = np.stack(np.meshgrid((np.arange(w) + 0.5) * 32, (np.arange(h) + 0.5) * 32), -1)
    B = np.c_[np.ones(h * w), _poly(norm(t, g).reshape(-1, 2), SHADE)]
    c = np.linalg.lstsq(B, s.ravel(), rcond=None)[0][1:]
    return c                                        # relative to the middle of the frame


def fit_intensity(cache, seams, detail) -> CameraIntensity:
    """``detail``: relative sharpness of each tile. Gains come from tissue seen by two tiles."""
    tiles = cache.mosaic.tiles
    T = len(tiles)
    out = CameraIntensity(np.ones(T), shading(cache), tiles[0].height / tiles[0].width, detail)
    ia, ib, la, lb, wt = [], [], [], [], []
    for s in seams:
        g = np.isfinite(s.stats[:, 0]) if s.ok and len(s.stats) else np.zeros(0, bool)
        if not g.any():
            continue
        v = []
        for i, p, m in ((s.a, s.pa[g], s.stats[g, 0]), (s.b, s.pb[g], s.stats[g, 1])):
            v.append(out.correct(i, m, p[:, 1] / tiles[i].height - 0.5, 0, p[:, 0] / tiles[i].width - 0.5))
        ia.append(np.full(g.sum(), s.a)); ib.append(np.full(g.sum(), s.b)); la.append(np.c_[s.stats[g, 0], v[0]]); lb.append(np.c_[s.stats[g, 1], v[1]])
        wt.append(np.full(g.sum(), min(1.0, 20 / g.sum())))
    if not ia:
        return out
    ia, ib, la, lb, wt = (np.concatenate(v) for v in (ia, ib, la, lb, wt))
    level = np.minimum(la[:, 0], lb[:, 0])
    g = level > 0.3 * np.median(level[level > 0.3 * level.max()])          # grid bars have no brightness to compare
    ia, ib, la, lb, wt = (v[g] for v in (ia, ib, la, lb, wt))
    y, r = np.log(lb[:, 1] / la[:, 1]), np.arange(len(ia))
    D = sp.csr_matrix((np.r_[np.ones(len(r)), -np.ones(len(r))], (np.r_[r, r], np.r_[ib, ia])), (len(r), T))
    w = wt.copy()
    for _ in range(12):
        x = spsolve((D.T @ sp.diags(w) @ D + sp.eye(T) * 0.01).tocsc(), D.T @ (w * y))       # 1 % noise, 10 % spread
        w = wt / np.maximum(1, np.abs(D @ x - y) / 0.01)
    out.gain = np.exp(x - x.mean())
    out.before = float(np.median(np.abs(lb[:, 0] - la[:, 0])))
    out.after = float(np.median(np.abs(lb[:, 1] / out.gain[ib] - la[:, 1] / out.gain[ia])))
    return out
