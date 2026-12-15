"""Z stacks to single images.

``max`` takes the brightest value along Z. It suits confocal stacks, where each slice holds little light from
other depths.

``focus`` takes every area from the slices in which it is sharp. It suits widefield stacks: there each slice also
holds the blur of everything above and below, and a maximum would collect it as haze and halos. Gray values stay
weighted means of recorded ones. Areas without detail take their depth from their surroundings, or in the last
resort from a tilted plane fitted through the sharp areas of the tile.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CELL = 8                                            # px per cell of the focus map
REACH = ((1.5, 1.0), (5, 0.08), (16, 0.01), (50, 0.001))       # (cells, weight): nearby detail counts most
METHODS = {"focus": "best focus", "max": "maximum"}


@dataclass
class Stack:
    """Where the slices of one tile are in a file."""
    path: str
    offsets: list                                   # byte offset of each slice, in Z order
    shape: tuple                                    # rows, columns
    strides: tuple                                  # bytes from row to row and from pixel to pixel
    dtype: str
    planned: int                                    # slices the description promises

    def read(self, k):
        h, w = self.shape
        n = self.strides[0] * (h - 1) + self.strides[1] * (w - 1) + np.dtype(self.dtype).itemsize
        with open(self.path, "rb") as fh:
            fh.seek(self.offsets[k])
            raw = fh.read(n)
        if len(raw) < n:
            raise ValueError(f"slice {k + 1} is cut off")
        return np.ndarray(self.shape, self.dtype, raw, strides=self.strides)


def _detail(a):
    a = a.astype(np.float32)
    h = cv2.GaussianBlur(a, (0, 0), 1.0) - cv2.GaussianBlur(a, (0, 0), 3.0)
    size = (-(-a.shape[1] // CELL), -(-a.shape[0] // CELL))
    return (cv2.resize(v, size, interpolation=cv2.INTER_AREA) for v in (h * h, a))


def _plane(z, conf, n):
    """Tilted plane through the depths of cells with clear detail, or None. Cells that are sharpest in the first
    or last slice may really be in focus beyond it, so they are left out."""
    g = (conf > 5) & (z > 0.5) & (z < n - 1.5)
    if g.sum() < 50:
        return None
    y, x = np.mgrid[-1:1:z.shape[0] * 1j, -1:1:z.shape[1] * 1j]
    B = np.stack([np.ones_like(x), x, y], -1)
    w = np.ones(g.sum())
    for _ in range(15):
        c = np.linalg.lstsq(B[g] * w[:, None], z[g] * w, rcond=None)[0]
        w = 1 / np.sqrt(1 + ((B[g] @ c - z[g]) / 3) ** 2)
    return B @ c


def focus_weights(E, A):
    """Weight of every slice in every cell, from detail energy E and mean brightness A, both (z, rows, columns).
    Returns (weights, depth in slices, what lies outside the stack: see ``project``)."""
    n = len(E)
    # Photon noise has detail too, in proportion to brightness. Most cells of most slices show nothing else.
    edges = np.unique(np.percentile(A, np.linspace(0, 100, 13)))
    which = np.clip(np.searchsorted(edges, A) - 1, 0, max(len(edges) - 2, 0))
    at, level = [], []
    for k in range(max(len(edges) - 1, 1)):
        g = which == k
        if g.sum() > 200:
            at.append(A[g].mean()); level.append(np.percentile(E[g], 30))
    noise = np.interp(A, at, np.maximum.accumulate(level)) if at else np.full(A.shape, np.percentile(E, 30))
    noise = np.maximum(noise, 1e-6 + 1e-3 * E.mean())
    X = np.maximum(E / noise - 1.5, 0)
    X = np.stack([sum(q * cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT) for s, q in REACH) for x in X.astype(np.float32)])
    best = X.argmax(0)
    surf = _plane(best.astype(float), X.max(0), n)
    z = np.arange(n)[:, None, None]
    outside = {}
    if surf is not None:
        outside = dict(share=float(((surf < -1) | (surf > n)).mean()), before=float(max(0, -surf.min())), after=float(max(0, surf.max() - n + 1)))
        X = X + 0.05 * np.exp(-((z - np.clip(surf, 0, n - 1)) / 3) ** 2 / 2)
    w = (X + 1e-6) ** 3
    w /= w.sum(0)
    return w.astype(np.float32), (w * z).sum(0), outside


def project(stack, method):
    """(image, outside). ``outside`` tells how much of the sample the stack misses, judged by a plane through the
    sharp areas: ``share`` of the tile, and slices lacking ``before`` the first and ``after`` the last one. It is
    empty if that is not known."""
    n, (h, w) = len(stack.offsets), stack.shape
    top = 255 if np.dtype(stack.dtype).itemsize == 1 else 65535
    if method == "max" or n == 1:
        out = stack.read(0).copy()
        for k in range(1, n):
            np.maximum(out, stack.read(k), out=out)
        return np.maximum(out, 1), {}                              # 0 is reserved for "not imaged"
    E, A = zip(*(_detail(stack.read(k)) for k in range(n)))
    W, _, outside = focus_weights(np.array(E), np.array(A))
    if outside:                                     # slices that were taken but lost are not lacking from the scan
        outside["after"] = max(0.0, outside["after"] - (stack.planned - n))
    acc, tot = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    ch, cw = W.shape[1] * CELL, W.shape[2] * CELL
    for k in range(n):
        if W[k].max() < 1e-4:
            continue
        v = cv2.resize(W[k], (cw, ch), interpolation=cv2.INTER_LINEAR)[:h, :w]
        acc += v * stack.read(k)
        tot += v
    return np.clip(np.rint(acc / np.maximum(tot, 1e-6)), 1, top).astype(stack.dtype), outside


def sharpness(a, cell):
    """Local contrast of fine detail relative to brightness, one value per ``cell`` px. Used to choose between
    tiles where they overlap."""
    a = a.astype(np.float32)
    h = cv2.GaussianBlur(a, (0, 0), 2.0) - cv2.GaussianBlur(a, (0, 0), 6.0)      # coarse enough to ignore noise
    size = (-(-a.shape[1] // cell), -(-a.shape[0] // cell))
    e, m = (cv2.GaussianBlur(cv2.resize(v, size, interpolation=cv2.INTER_AREA), (0, 0), 2.0) for v in (h * h, a))
    return np.sqrt(e) + 0.01 * m
