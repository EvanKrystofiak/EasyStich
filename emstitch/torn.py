"""Scan lines torn because the image jumped while a tile was recorded.

All pixels of one line are recorded within milliseconds, so a jump moves whole lines. Each torn line is looked for in a
neighboring tile that shows the same tissue, and the full line is then moved to where it belongs, also where no other tile
covers it. Tissue that was skipped by the jump stays blank. Nothing is changed unless the lines match the neighbor clearly.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter

REACH = 140             # px, how far a line can have jumped
WIDTH = 1000            # px of a line compared with the neighbor
SCORE, GAP = 0.75, 0.08
SETTLED = 0.06          # px per line: drift slower than this is left to the drift curve
REST = 100              # lines that count as an undisturbed part of the tile
AGREE = 4.0             # px by which two neighbors may differ about a jump
LATEST = 700            # lines after a jump within which the drift has to settle


def torn_lines(a, jump=3.0, margin=8):
    """Ranges of lines [first, end) spoiled because the image jumped while it was scanned, as an (n, 2) array.

    At a jump, neighboring lines differ several times more than lines nearby do: 5 to 6 times in a real case, never more
    than 2.2 times in 83 tiles. No smooth drift curve can follow that. Short pieces between jumps count as spoiled too."""
    none = np.zeros((0, 2), int)
    s = cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=0.01)       # less noise, lines stay separate
    ok = (a[1:] > 0) & (a[:-1] > 0)
    n = ok.sum(1)
    use = n >= 500
    if use.sum() < 200:
        return none
    d = (s[1:] - s[:-1]) * ok
    n = np.maximum(n, 1)
    rms = np.sqrt(np.maximum((d * d).sum(1) / n - (d.sum(1) / n) ** 2, 0))
    usual = median_filter(np.where(use, rms, np.median(rms[use])), 101, mode="nearest")
    at = np.flatnonzero(use & (rms > jump * np.maximum(usual, 1e-6))) + 1
    if not len(at):
        return none
    lines = np.flatnonzero((a > 0).any(1))
    cuts, short, bad = np.r_[lines[0], at, lines[-1] + 1], len(a) // 20, np.zeros(len(a), bool)
    for p, q in zip(cuts, cuts[1:]):
        if q - p < short:
            bad[p:q] = True
    for k in at:
        bad[max(0, k - margin):k + margin] = True
    edge = np.flatnonzero(np.diff(np.r_[0, bad, 0]))
    return edge.reshape(-1, 2)


def _peak(r):
    """Best place in a correlation map (sub-pixel), its score, lead over the runner-up, and whether it is at the border."""
    _, s, _, (x, y) = cv2.minMaxLoc(r)
    rest = r.copy()
    rest[max(0, y - 8):y + 9, max(0, x - 12):x + 13] = -1
    edge = not (0 < x < r.shape[1] - 1 and 0 < y < r.shape[0] - 1)

    def sub(l, h):
        q = l - 2 * s + h
        return float(np.clip(0.5 * (l - h) / q, -0.5, 0.5)) if q < -1e-9 else 0.0

    if edge:
        return x, y, s, 0.0, True
    return x + sub(r[y, x - 1], r[y, x + 1]), y + sub(r[y - 1, x], r[y + 1, x]), s, s - float(rest.max()), False


class _Neighbor:
    """One overlapping tile: its image, where it lies (its pixel = tile pixel - base) and the columns to compare."""

    def __init__(self, image, base, width):
        self.im, self.base = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.0), np.round(base).astype(int)
        x0, x1 = max(0, self.base[0]) + 60, min(width, self.base[0] + image.shape[1]) - 60
        mid = (x0 + x1) // 2
        self.cols = max(x0, mid - WIDTH // 2), min(x1, mid + WIDTH // 2)

    def place(self, line):
        """How far the tissue in a line (its number, its pixels) is displaced: dx, dy, score, lead; NaN if not found."""
        y, row = line
        x0, x1 = self.cols
        t = row[x0:x1].astype(np.float32)[None]
        if x1 - x0 < 250 or (t == 0).mean() > 0.02:
            return (np.nan,) * 4
        u, v, (h, w) = x0 - self.base[0], y - self.base[1], self.im.shape
        u0, u1, v0, v1 = max(0, u - REACH), min(w, u + x1 - x0 + REACH), max(0, v - REACH), min(h, v + REACH + 1)
        if u1 - u0 < x1 - x0 + 3 or v1 - v0 < 3:
            return (np.nan,) * 4
        x, y, s, lead, edge = _peak(cv2.matchTemplate(self.im[v0:v1, u0:u1], cv2.GaussianBlur(t, (0, 0), 1.0), cv2.TM_CCOEFF_NORMED))
        return (np.nan,) * 4 if edge else (u0 + x - u, v0 + y - v, s, lead)


def _measure(a, neighbor, lines):
    """Displacement of each line, whether it can be trusted (a clear match, and neighboring lines agree), and its score."""
    p = np.array([neighbor.place((y, a[y])) for y in lines])
    ok = (np.nan_to_num(p[:, 2], nan=-1) > SCORE) & (np.nan_to_num(p[:, 3], nan=-1) > GAP)
    for _ in range(2):
        new = np.zeros_like(ok)
        for k in np.flatnonzero(ok):
            near = np.array([j for j in range(max(0, k - 3), min(len(lines), k + 4)) if j != k and ok[j]], int)
            new[k] = (np.hypot(*(p[near, :2] - p[k, :2]).T) < 1.2 + 0.9 * np.abs(near - k)).sum() >= 3
        ok = new
    return p[:, :2], ok, p[:, 2]


def _line_fit(y, d, at):
    """Displacement at line ``at`` and its slope, from a straight line that ignores outliers."""
    X, w = np.c_[np.ones(len(y)), y - at], np.ones(len(y))
    for _ in range(5):
        c = np.linalg.lstsq(X * w[:, None], d * w[:, None], rcond=None)[0]
        w = 1 / np.maximum(1, np.hypot(*(d - X @ c).T) / 0.5)
    return c


def _plan(a, neighbor, torn):
    """Where each line of ``a`` belongs according to one neighboring tile, or a text saying why that cannot be told.

    Neighbors are not mixed: each has its own small distortions and its own zero."""
    H = len(a)
    t0, t1 = int(torn[0][0]), int(torn[-1][1])
    above, below = t0 >= REST, H - t1 >= REST
    if not (above or below):
        return "too little of the tile is undisturbed"
    start = settled = None
    y0 = max(0, t0 - REST)
    for far in (REST + 60, 300, LATEST) if below else (0,):
        lines = np.arange(y0, min(H, t1 + far))
        d, ok, score = _measure(a, neighbor, lines) if start is None else (d, ok, score)
        if len(d) < len(lines):                     # look further only if needed
            more = _measure(a, neighbor, lines[len(d):])
            d, ok, score = (np.concatenate(v) for v in zip((d, ok, score), more))
        if above and start is None:
            g = ok & (lines < t0)
            if g.sum() < 0.4 * REST:
                return "no clear match with a neighboring tile"
            start = _line_fit(lines[g], d[g], t0)[0]
        elif start is None:
            start = np.zeros(2)                     # not used; marks the first round as done
        for ys in range(t1, lines[-1] - 60, 10) if below else ():
            g = ok & (lines >= ys) & (lines < ys + 80)
            if g.sum() >= 40:
                c = _line_fit(lines[g], d[g], ys)
                if np.hypot(*c[1]) < SETTLED:
                    settled = ys, c[0]
                    break
        if settled:
            break
    if below and not settled:
        return "no clear match with a neighboring tile, or the drift did not settle after the jump"

    # What each line is displaced by beyond ordinary drift. A lasting jump moves everything on one side of it.
    step = np.zeros(2)
    if above and below:
        ys, end = settled
        if np.hypot(*(end - start)) > 5:
            step = np.round(end - start)
        usual = start + np.clip((lines - t0) / max(1, ys - t0), 0, 1)[:, None] * (end - step - start)
    else:
        ys, usual = (settled[0], settled[1]) if below else (H, start)
        usual = np.tile(usual, (len(lines), 1))
    shift, good = np.zeros((H, 2)), np.ones(H, bool)
    shift[ys:], good[t0:ys] = step, False
    pieces = []
    for k in np.flatnonzero(ok & (lines >= t0) & (lines < ys)):
        j = pieces[-1][-1] if pieces else None
        if pieces and k - j <= 3 and np.hypot(*(d[k] - d[j])) < 1.2 + 1.2 * (k - j):
            pieces[-1].append(k)
        else:
            pieces.append([k])
    moved = np.zeros(H, bool)
    for p in pieces:
        fit = np.flatnonzero(score[p] > np.median(score[p]) - 0.03)
        p = p[fit[0]:fit[-1] + 1]                   # its first and last lines may have been recorded partly during the jump
        if len(p) < 6:
            continue
        k = np.arange(p[0], p[-1] + 1)
        v = np.stack([np.interp(k, p, d[p, c]) for c in (0, 1)], -1).astype(np.float32)
        shift[lines[k]] = cv2.GaussianBlur(v, (1, 5), 0, borderType=cv2.BORDER_REPLICATE).reshape(-1, 2) - usual[k]
        good[lines[k]] = moved[lines[k]] = True
    if step.any() and t0 < H - t1:
        shift -= step                               # the smaller side moves
    return dict(shift=shift, good=good, moved=moved, step=step, settled=ys, above=above, below=below,
                found={int(y): v for y, v in zip(lines[ok], d[ok])})


def _disagreement(p, q, torn):
    """By how many px two neighbors differ about the jumps. Each has its own zero, so only changes along the tile count."""
    both = np.array(sorted(p["found"].keys() & q["found"].keys()), int)
    if not len(both):
        return 0.0
    apart = np.array([p["found"][y] - q["found"][y] for y in both])
    t0, t1 = torn[0][0], torn[-1][1]
    parts = [both < t0, (both >= t1) & (both < t1 + REST)] + [(both >= y) & (both < y + 20) for y in range(t0, t1, 20)]
    level = np.array([np.median(apart[m], axis=0) for m in parts if m.sum() >= 5])
    return float(np.hypot(*np.ptp(level, axis=0))) if len(level) else 0.0


def repair(a, neighbors, torn):
    """Tile ``a`` with its torn lines moved into place, and what was done; or None and the reason why not.

    Rows that were never recorded hold a copy of the nearest recorded row, to keep interpolation clean next to them, and
    are listed under ``blank``. ``used`` is the number of the neighbor followed."""
    plans = [_plan(a, n, torn) for n in neighbors]
    able = [k for k, p in enumerate(plans) if isinstance(p, dict)]
    if not able:
        return None, plans[0]
    used = max(able, key=lambda k: plans[k]["moved"].sum())
    best = plans[used]
    for k in able:
        apart = _disagreement(plans[k], best, torn)
        if apart > AGREE:
            return None, f"neighboring tiles disagree by {apart:.0f} px on where the lines belong"
    H = len(a)
    shift, good, moved, step, ys, above, below = (best[k] for k in ("shift", "good", "moved", "step", "settled", "above", "below"))
    t0 = int(torn[0][0])
    out, seen = _rebuild(a, shift, good, moved)

    # A strip at the end of the tile that a gap separates from the rest is of no use
    gaps = _ranges(~seen)
    if not above:
        cut = max((q for p, q in gaps if q - p > 3 and p < ys), default=0)
        seen[:cut] = False
    if not below:
        cut = min((p for p, q in gaps if q - p > 3 and q > t0), default=H)
        seen[cut:] = False
    to = np.clip(np.rint(np.arange(H) + shift[:, 1]), 0, H - 1).astype(int)
    moved &= seen[to]                               # count only lines that are still there
    rows = np.flatnonzero(seen)
    near = rows[np.abs(rows[:, None] - np.flatnonzero(~seen)[None]).argmin(0)] if (~seen).any() else []
    out[~seen] = out[near]
    return out, dict(torn=[[int(p), int(q)] for p, q in torn], blank=_ranges(~seen), used=used, step=[float(v) for v in step],
                     largest=float(max(np.hypot(*step), np.hypot(*shift[moved].T).max(initial=0))))


def _ranges(m):
    return np.flatnonzero(np.diff(np.r_[0, m, 0])).reshape(-1, 2).tolist()


def _rebuild(a, shift, good, moved):
    """Put every good line at its place. Returns the image and which rows it fills."""
    H, W = a.shape
    top = np.iinfo(a.dtype).max
    out, seen = np.zeros_like(a), np.zeros(H, bool)
    for y in np.flatnonzero(good & ~moved):         # undisturbed lines move by whole pixels or not at all
        r, x = int(y + shift[y, 1]), int(shift[y, 0])
        if 0 <= r < H:
            out[r, max(0, x):W + min(0, x)] = a[y, max(0, -x):W - max(0, x)]
            seen[r] = True
    xs = np.arange(W, dtype=np.float32)[None]

    def line(y):
        mx = xs - np.float32(shift[y, 0])
        v = cv2.remap(a[y:y + 1].astype(np.float32), mx, np.zeros_like(mx), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[0]
        m = cv2.remap((a[y:y + 1] > 0).astype(np.float32), mx, np.zeros_like(mx), cv2.INTER_LINEAR, borderValue=0)[0]
        return v, m > 0.99

    near = np.convolve(moved, [1, 1, 1], "same") > 0
    use = np.flatnonzero(good & near)
    for p, q in zip(use, use[1:]):
        u, v = p + shift[p, 1], q + shift[q, 1]
        if not (moved[p] or moved[q]) or q - p > 3 or np.hypot(*(shift[q] - shift[p])) > 1.2 + 1.2 * (q - p) or not 0 < v - u <= 3.5:
            continue
        for r in range(max(0, int(np.ceil(u))), min(H - 1, int(np.floor(v))) + 1):
            if not seen[r]:
                (va, ma), (vb, mb), w = line(p), line(q), (r - u) / (v - u)
                out[r] = np.where(ma & mb, np.clip(np.rint((1 - w) * va + w * vb), 1, top), 0)
                seen[r] = True
    return out, seen


def repair_tile(cache, i, seams):
    """Repair tile i with the help of the tiles it has been matched to. Returns True if its lines were put back."""
    t = cache.mosaic.tiles[i]
    torn, around, helpers = t.meta["torn"], [], []
    mid = (torn[0][0] + torn[-1][1]) / 2
    for s in seams:
        if not s.ok or i not in (s.a, s.b):
            continue
        j, mine, other = (s.b, s.pa, s.pb) if s.a == i else (s.a, s.pb, s.pa)
        near = np.argsort(np.abs(mine[:, 1] - mid))[:10]
        base, n = np.median((mine - other)[near], axis=0), cache.mosaic.tiles[j]
        if base[1] > torn[0][0] + REACH or base[1] + n.height < torn[-1][1] - REACH:
            continue                                # does not reach the torn lines
        im = cache.raw(j)
        for p, q in n.meta.get("torn", ()):
            im = im.copy()
            im[p:q] = 0
        around.append(_Neighbor(im, base, t.width))
        helpers.append(n.label)
    out, info = repair(cache.raw(i), around, torn) if around else (None, "no neighboring tile shows the same lines")
    if out is None:
        t.meta["unrepaired"] = info
        return False
    cache.replace(i, out, dict(info, helpers=[helpers[info.pop("used")]]))
    return True
