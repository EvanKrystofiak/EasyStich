"""Global alignment: one shift per tile plus a smooth drift curve against scan line.

    mosaic(p) = p + nominal + shift + stretch * (x - cx) / W + drift(y)

Seams constrain only differences between tiles, so scale and shear shared by all tiles are
undetermined (an unconstrained fit can shrink the mosaic to a point). They are fixed by
requiring the per-tile linear terms to average to zero: the mosaic keeps the pixel size and
axes of the individual tiles.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.sparse.linalg import spsolve

from . import camera

@dataclass
class SolveConfig:
    knots: tuple = (0.03, 0.07, 0.13, 0.22, 0.35, 0.5, 0.67, 0.84)   # denser early: drift is fastest after a stage move
    smooth: float = 0.02          # weight of the drift curvature penalty
    ridge: float = 0.1            # weight pulling stretch and drift to zero where seams say nothing
    anchor_px: float = 150.0      # expected scatter of stage landing about its prediction
    match_px: float = 0.5         # expected matching noise
    loss_px: float = 1.5          # residual where a match starts losing weight
    gross_px: float = 40.0        # a seam this far off a rigid layout is a false match
    # Camera images: expected size of each tile's own linear, quadratic and cubic warp at the tile edge,
    # as a fraction of half the tile width.
    warp: tuple = (0.01, 0.003, 0.0015)
    lens: float = 0.003           # the same for each term of the lens distortion shared by all tiles
    strong_lens: float = 0.015    # instead of ``lens`` for the terms that joins can show, at low magnification
    lens_tie: float = 0.0005      # there: size of terms that joins cannot show, and how far cubic ones may be from radial plus spiral
    gross_camera_px: float = 15.0 # limit for camera images, where tiles may rotate and stretch in the check


class Basis:
    def __init__(self, interior):
        self.t = np.r_[[0.0] * 4, interior, [1.0] * 4]
        self.n = len(self.t) - 4

    def __call__(self, u, nu=0):
        u = np.clip(np.asarray(u, float), 0, 1 - 1e-12)
        if nu == 0:
            return BSpline.design_matrix(u, self.t, 3).toarray()
        return np.stack([BSpline(self.t, np.eye(self.n)[k], 3).derivative(nu)(u) for k in range(self.n)], 1)


class Solution:
    """Maps between tile and mosaic pixels."""

    def __init__(self, mosaic, shift, stretch, coef, knots, landing=None):
        self.mosaic, self.shift, self.stretch, self.coef = mosaic, shift, stretch, coef
        self.knots, self.landing = tuple(knots), landing
        self.basis = Basis(self.knots)
        self.nominal = np.array([t.nominal for t in mosaic.tiles])
        self._u = np.linspace(0, 1, 2501)
        self._lut = np.einsum("uk,ikc->iuc", self.basis(self._u), coef)

    def drift(self, i, y):
        u = np.asarray(y, float) / self.mosaic.tiles[i].height
        return np.stack([np.interp(u, self._u, self._lut[i, :, c]) for c in (0, 1)], -1)

    def _local(self, i, p):
        t = self.mosaic.tiles[i]
        return (p[..., :1] - t.width / 2) / t.width * self.stretch[i] + self.drift(i, p[..., 1])

    def to_mosaic(self, i, p):
        p = np.asarray(p, float)
        return p + self.nominal[i] + self.shift[i] + self._local(i, p)

    def to_tile(self, i, w):
        base = np.asarray(w, float) - self.nominal[i] - self.shift[i]
        p = base
        for _ in range(6):      # displacement changes by <1 % per pixel, so this converges fast
            p = base - self._local(i, p)
        return p

    def residuals(self, seam):
        return self.to_mosaic(seam.a, seam.pa) - self.to_mosaic(seam.b, seam.pb)

    def to_dict(self):
        return dict(knots=list(self.knots), tiles=[
            dict(name=t.name, row=t.row, col=t.col, nominal=list(map(float, t.nominal)),
                 shift=self.shift[i].tolist(), stretch=self.stretch[i].tolist(), drift=self.coef[i].tolist())
            for i, t in enumerate(self.mosaic.tiles)])


def _system(mosaic, seams, cfg, drift):
    """Sparse data matrix, right-hand side, prior matrix and unknown count."""
    T = len(mosaic.tiles)
    W, H = np.array([[t.width, t.height] for t in mosaic.tiles], float).T
    nom = np.array([t.nominal for t in mosaic.tiles])
    basis = Basis(cfg.knots)
    K = basis.n if drift else 0
    groups = sorted({t.group for t in mosaic.tiles})
    G = len(groups)
    o_str, o_dr, o_land = T, 2 * T if drift else T, (2 + K) * T if drift else T
    n = o_land + 3 + G                                   # landing model: constant, 2 linear, one per group
    ia = np.concatenate([np.full(len(s.pa), s.a) for s in seams]) if seams else np.zeros(0, int)
    ib = np.concatenate([np.full(len(s.pb), s.b) for s in seams]) if seams else np.zeros(0, int)
    pa = np.concatenate([s.pa for s in seams]) if seams else np.zeros((0, 2))
    pb = np.concatenate([s.pb for s in seams]) if seams else np.zeros((0, 2))
    m = len(ia)
    r, c, v = [], [], []
    for idx, p, sg in ((ia, pa, 1.0), (ib, pb, -1.0)):
        rows = np.arange(m)
        r.append(rows); c.append(idx); v.append(np.full(m, sg))
        if drift:
            r.append(rows); c.append(o_str + idx); v.append(sg * (p[:, 0] / W[idx] - 0.5))
            bv = basis(p[:, 1] / H[idx]) if m else np.zeros((0, K))
            r.append(np.repeat(rows, K)); c.append((o_dr + idx[:, None] * K + np.arange(K)).ravel())
            v.append(sg * bv.ravel())
    M = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (m, n))
    rhs = nom[ib] + pb - nom[ia] - pa
    # priors, one row per statement
    R = []

    def row(cols, vals, w):
        R.append(sp.csr_matrix((np.asarray(vals, float) * w, (np.zeros(len(cols), int), cols)), (1, n)))

    span = max(np.ptp(nom, axis=0).max(), 1.0)
    cen = (nom - nom.mean(0)) / span
    for i, t in enumerate(mosaic.tiles):
        row([i, o_land, o_land + 1, o_land + 2, o_land + 3 + groups.index(t.group)],
            [1, -1, -cen[i, 0], -cen[i, 1], -1], 1 / cfg.anchor_px)
    for j in range(3 + G):
        row([o_land + j], [1], 1e-5 if j < 3 else 1e-3)
    row([o_land + 3 + g for g in range(G)], np.ones(G), 1.0)
    row(list(range(T)), np.ones(T) / T, 1.0)             # overall position is arbitrary
    if drift:
        q = (np.arange(60) + 0.5) / 60
        d2 = basis(q, 2) / np.sqrt(60) * cfg.smooth
        b0 = basis(q) / np.sqrt(60) * cfg.ridge
        eye = sp.eye(T)
        R.append(sp.hstack([sp.csr_matrix((60 * T, o_dr)), sp.kron(eye, d2), sp.csr_matrix((60 * T, n - o_land))]))
        R.append(sp.hstack([sp.csr_matrix((60 * T, o_dr)), sp.kron(eye, b0), sp.csr_matrix((60 * T, n - o_land))]))
        R.append(sp.hstack([sp.csr_matrix((T, o_str)), sp.eye(T) * cfg.ridge, sp.csr_matrix((T, n - o_dr))]))
        mean = basis(q).mean(0)
        slope = ((q - 0.5)[:, None] * basis(q)).mean(0) * 12
        for i in range(T):                               # the shift, not the curve, carries the mean
            row(range(o_dr + i * K, o_dr + (i + 1) * K), mean, 1e3)
        row(range(o_dr, o_land), np.tile(slope, T) / T, 1e3)
        row(range(o_str, o_dr), np.ones(T) / T, 1e3)
    return M, rhs, sp.vstack(R).tocsr(), (n, K, o_str, o_dr, o_land, groups, cen)


def solve(mosaic, seams, cfg=SolveConfig(), drift=None):
    """``drift=False`` gives one rigid shift per tile; otherwise the full model for this kind of image."""
    if not mosaic.scanned and drift is not False:
        return camera.solve(mosaic, seams, cfg)
    drift = mosaic.scanned if drift is None else drift
    seams = [s for s in seams if s.ok]
    M, rhs, R, (n, K, o_str, o_dr, o_land, groups, cen) = _system(mosaic, seams, cfg, drift)
    P = (R.T @ R).tocsc()
    loss = cfg.loss_px if drift else 10.0
    w = np.ones(len(rhs))
    for _ in range(12):
        Mw = sp.diags(w / cfg.match_px ** 2) @ M
        x = spsolve((M.T @ Mw + P).tocsc(), Mw.T @ rhs).reshape(n, 2)
        new = 1 / (1 + ((M @ x - rhs) ** 2).sum(1) / loss ** 2)
        done = len(w) == 0 or np.abs(new - w).max() < 1e-3
        w = new
        if done:
            break
    T = len(mosaic.tiles)
    basis = Basis(cfg.knots)
    coef = x[o_dr:o_land].reshape(T, K, 2) if drift else np.zeros((T, basis.n, 2))
    stretch = x[o_str:o_dr] if drift else np.zeros((T, 2))
    land = x[o_land:]
    pred = land[0] + cen @ land[1:3] + np.array([land[3 + groups.index(t.group)] for t in mosaic.tiles])
    return Solution(mosaic, x[:T], stretch, coef, cfg.knots, landing=pred)


def _seam_l1(mosaic, seams, cfg):
    """Rigid layout minimising the sum of absolute seam errors, each seam counting once.

    Unlike least squares, one false seam cannot drag its good neighbours along, provided the
    overlaps form loops. Returns the remaining error of each seam in px.
    """
    T = len(mosaic.tiles)
    nom = np.array([t.nominal for t in mosaic.tiles])
    s = np.array([np.median(q.pa - q.pb, axis=0) for q in seams]) - np.array([nom[q.b] - nom[q.a] for q in seams])
    r = np.arange(len(seams))
    M = sp.csr_matrix((np.r_[np.ones(len(r)), -np.ones(len(r))], (np.r_[r, r], [q.b for q in seams] + [q.a for q in seams])), (len(r), T))
    w = np.ones(len(r))
    for _ in range(100):
        x = spsolve((M.T @ sp.diags(w) @ M + sp.eye(T) * 1e-7).tocsc(), M.T @ sp.diags(w) @ s).reshape(T, 2)
        e = np.hypot(*(M @ x - s).T)
        w = 1 / np.maximum(e, 0.1)
    return e


def reject_gross(mosaic, seams, cfg=SolveConfig()):
    """Reject whole seams that contradict the others, then return the layout they give."""
    if not mosaic.scanned:
        return camera.reject_gross(mosaic, seams, cfg)
    while True:
        ok = [s for s in seams if s.ok]
        if not ok:
            break
        e = _seam_l1(mosaic, ok, cfg)
        if e.max() <= cfg.gross_px:
            break
        ok[int(np.argmax(e))].status = "rejected"
    return solve(mosaic, seams, cfg, drift=False)


def components(mosaic, seams):
    """Groups of tiles connected by accepted seams, largest first."""
    par = list(range(len(mosaic.tiles)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for s in seams:
        if s.ok:
            par[find(s.a)] = find(s.b)
    g = {}
    for i in range(len(par)):
        g.setdefault(find(i), []).append(i)
    return sorted(g.values(), key=len, reverse=True)


def cross_validate(mosaic, seams, cfg=SolveConfig(), folds=5, block=None, guard=None, seed=0, drift=None):
    """Error at blocks of each seam left out of the fit.

    Patches overlap, so training patches within ``guard`` px of a held-out block are dropped too.
    Returns (seam index, error in px) for every match.
    """
    block = block or (1250 if mosaic.scanned else 400)
    guard = guard or (200 if mosaic.scanned else 150)
    rng = np.random.default_rng(seed)
    err = [np.full(len(s.pa), np.nan) for s in seams]
    lab = []
    for s in seams:
        if not s.ok:
            lab.append(None)
            continue
        ax = int(np.ptp(s.pb[:, 1]) >= np.ptp(s.pb[:, 0]))
        u = s.pb[:, ax]
        b = (u // block).astype(int)
        lab.append((u, b, rng.integers(0, folds, b.max() + 1)))
    for f in range(folds):
        tr = []
        for s, l in zip(seams, lab):
            if l is None:
                continue
            u, b, fo = l
            out = np.zeros(len(u), bool)
            for k in np.flatnonzero(fo == f):
                out |= (u > k * block - guard) & (u < (k + 1) * block + guard)
            q = type(s)(s.a, s.b, s.pa[~out], s.pb[~out], s.score[~out], s.stats[:0], s.status)
            tr.append(q)
        sol = solve(mosaic, tr, cfg, drift)
        for i, (s, l) in enumerate(zip(seams, lab)):
            if l is not None:
                h = l[2][l[1]] == f
                err[i][h] = np.hypot(*(sol.residuals(s)[h]).T)
    return err
