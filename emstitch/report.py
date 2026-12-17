"""Quality checks and a self-contained HTML report."""
from __future__ import annotations

import base64
import csv
import html
import json
import os

import cv2
import numpy as np

from .align import offset, summarize
from .cache import DBIN
from .match import _ncc
from .render import invert

CSS = """
.viz{color-scheme:light;--bg:#fff;--ink:#191919;--mut:#666;--grid:#e3e3e3;--cell:#f5f5f5;--s1:#257de0;--s2:#f47230}
@media(prefers-color-scheme:dark){.viz{color-scheme:dark;--bg:#191919;--ink:#efefef;--mut:#9c9c9c;--grid:#383838;--cell:#242424;--s1:#338ced;--s2:#e76624}}
body.viz{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1060px;margin:0 auto;padding:28px 20px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 6px}
p{margin:6px 0;max-width:75ch}.mut,figcaption{color:var(--mut)}.tiles{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}
.tile{background:var(--cell);border-radius:8px;padding:12px 16px;min-width:165px;flex:1}.tile b{display:block;font-size:24px;font-weight:600}
svg{max-width:100%;height:auto;display:block}svg text{fill:var(--ink);font:12px system-ui,sans-serif}svg .m{fill:var(--mut)}
table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}td,th{padding:4px 12px 4px 0;text-align:left;border-bottom:1px solid var(--grid)}
.scroll{overflow-x:auto}.crops{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}figure{margin:0}figure img{width:100%;border-radius:4px}
figcaption{font-size:13px}li{margin:4px 0}.key{display:inline-block;width:18px;height:3px;vertical-align:middle;margin:0 6px 0 14px}
"""
RAMP = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
EDGES = [0.25, 0.5, 1.0, 1.5, 3.0]


MAKER = {"atlas5": "Atlas", "serialem": "SerialEM", "tomo5": "Tomo5", "pyfib": "pyFIB", "leica": "LAS X"}


def vendor_error(mosaic, seams):
    """Error of the vendor solution at the same matches, or None."""
    ref = mosaic.reference
    if not ref or any(t.name not in ref for t in mosaic.tiles):
        return None
    out = []
    for s in seams:
        if s.ok:
            (ma, ta), (mb, tb) = (ref[mosaic.tiles[i].name] for i in (s.a, s.b))
            out.append(np.hypot(*(s.pa @ ma.T + ta - s.pb @ mb.T - tb).T))
    return summarize(out)


def stage_scale(mosaic, seams, sol):
    """Distance between tiles as measured in the images, relative to stage positions and recorded pixel size."""
    if mosaic.scanned:
        return None
    good = [s for s in seams if s.ok and (mosaic.tiles[s.a].row == mosaic.tiles[s.b].row or mosaic.tiles[s.a].col == mosaic.tiles[s.b].col)]
    if len(good) < 3:
        return None
    nom = np.array([np.subtract(mosaic.tiles[s.b].nominal, mosaic.tiles[s.a].nominal) for s in good])
    if np.linalg.svd(nom, compute_uv=False)[-1] < mosaic.tiles[0].width / 4:
        return None                                         # tiles in one line do not show both directions
    X = np.linalg.lstsq(nom, np.array([offset(sol, s.a, s.b) for s in good]), rcond=None)[0]
    return float(np.sqrt(abs(np.linalg.det(X))))


def _beyond_focus(mosaic):
    """Warning about Z stacks that end before all of the tile was in focus."""
    out = [(t.meta.get("outside") or {}, t.label) for t in mosaic.tiles if t.stack is not None]
    far = sorted(((o["share"], n) for o, n in out if o.get("share", 0) > 0.05), reverse=True)
    if not far:
        return []
    step = mosaic.info.get("z_step_um", 0)
    need = [f"about {v * step:.0f} µm {w}" for k, w in (("before", "before the first slice"), ("after", "past the last slice"))
            if (v := max(o.get(k, 0) for o, _ in out)) * step >= 1]
    return ["The Z stacks end before all of the sample comes into focus, so parts of these tiles stay blurred (estimated share): "
            + ", ".join(f"{n} ({100 * s:.0f} %)" for s, n in far) + "."
            + (f" Covering everything at this tilt would take {' and '.join(need)}." if need else "")]


def rendered_check(rend, seams, per_seam=4, seed=1, progress=lambda *a: None):
    """Resample both tiles as the renderer does and measure what misalignment is left, at full
    resolution. Uses random positions in each overlap plus its first shared scan lines, where
    drift is fastest. Returns {seam index: errors in px}."""
    rng, small = np.random.default_rng(seed), np.random.default_rng(seed)
    todo, out = sorted((k for k, s in enumerate(seams) if s.ok), key=lambda k: seams[k].a), {}
    for done, k in enumerate(todo, 1):
        progress("check", done, len(todo))
        if rend.mosaic.scanned:
            e = _check_join(rend, seams[k], per_seam, (500, 100), 20, 40, rng)
        elif rend.mosaic.smooth:                # few electrons: small patches would compare noise with noise
            e = _check_join(rend, seams[k], per_seam, (140, 140), 16, 10, rng)
        else:                                   # overlaps of camera images are narrow, some of them very
            e = (_check_join(rend, seams[k], per_seam, (100, 100), 12, 10, rng)
                 or _check_join(rend, seams[k], per_seam, (56, 56), 8, 4, small))
        if e:
            out[k] = e
    return out


def _torn_share(rend, i, layer):
    """Share of a resampled block that shows torn lines of tile i."""
    t = rend.mosaic.tiles[i]
    y = (layer[2] + 0.5) * t.height
    return sum(float(((y >= p) & (y < q)).mean()) for p, q in t.meta.get("torn", ()))


def _check_join(rend, s, per_seam, size, search, jitter, rng):
    sol, scanned = rend.sol, rend.mosaic.scanned
    w, h = size[0] + 2 * search, size[1] + 2 * search
    c = sol.to_mosaic(s.a, s.pa) - rend.origin
    at = [c[i] + rng.uniform(-jitter, jitter, 2) for i in rng.choice(len(c), min(per_seam, len(c)), replace=False)]
    m = np.median(c, axis=0)
    # first line of each tile that is not torn
    top = {i: next((q for p, q in [*t.meta.get("torn", ()), *t.meta.get("repair", {}).get("blank", ())] if p == 0), 0)
           for i, t in ((i, rend.mosaic.tiles[i]) for i in (s.a, s.b))}
    first = 0 if not scanned else max(sol.to_mosaic(i, sol.to_tile(i, m + rend.origin) * [1, 0] + [0, top[i]])[1] for i in (s.a, s.b)) - rend.origin[1]
    if scanned:
        at.append(np.array([m[0], first + h / 2 + 8]))
    e = []
    for p in at:
        x, y = (p - [w / 2, h / 2]).astype(int)
        la, lb = (rend.layer(i, x, y, w, h) for i in (s.a, s.b))
        if la is None or lb is None or min(la[1].min(), lb[1].min()) < 3 or _torn_share(rend, s.a, la) + _torn_share(rend, s.b, lb) > 0.05:
            continue
        A, B = (cv2.GaussianBlur(l[0], (0, 0), max(1.5, rend.mosaic.smooth)) - cv2.GaussianBlur(l[0], (0, 0), 30) for l in (la, lb))
        r = _ncc(A, B[search:-search, search:-search])
        if r is None or r[2] < 0.3 or r[3] < 0.05:
            continue
        e.append(search * 1.5 if r[4] else float(np.hypot(r[0] - search, r[1] - search)))
    return e


def _worst(items, n=8):
    """The worst joins by name, from (px, name) pairs."""
    items = sorted(items, reverse=True)
    more = f" and {len(items) - n} more" if len(items) > n else ""
    return ", ".join(f"{name} ({px:.1f} px)" for px, name in items[:n]) + more


def flags(mosaic, seams, comps, cv, rend, checked, scale=None):
    """Plain-language list of everything a person should look at."""
    lab = [t.label for t in mosaic.tiles]
    f = list(mosaic.info.get("notes", [])) + _beyond_focus(mosaic)
    if scale and abs(scale - 1) > 0.03:
        nm = mosaic.pixel_size_nm
        f.append(f"Stage and pixel size disagree: the tiles lie {100 * abs(1 - scale):.1f} % {'closer together' if scale < 1 else 'farther apart'} in the "
                 f"images than their stage positions say. If the stage is right, one pixel is {nm / scale:.4g} nm and not {nm:.4g} nm. "
                 "The joins are not affected, but the scale in the saved files may be off by this much.")
    for t in mosaic.tiles:
        r, span = t.meta.get("repair"), lambda v: ", ".join(f"{p + 1} to {q}" if q - p > 1 else str(q) for p, q in v)
        if r:
            lost = [v for v in r["blank"] if v[0] > 0 and v[1] < t.height]
            ends = [v for v in r["blank"] if v not in lost]
            f.append(f"The image jumped during the scan of {t.label}, at lines {span(r['torn'])} of {t.height}. This was repaired."
                     + (f" Lines were moved by up to {r['largest']:.0f} px to where {' and '.join(r['helpers'])} {'shows' if len(r['helpers']) == 1 else 'show'} the same tissue."
                        if r["largest"] >= 2 else "")
                     + (f" Lines {span(lost)} of the repaired tile were never recorded and stay blank unless another tile covers them." if lost else "")
                     + (f" Lines {span(ends)}, a loose strip at the tile's edge, were left out." if ends else ""))
        elif t.meta.get("torn"):
            f.append(f"The image jumped during the scan of {t.label}, which tore lines {span(t.meta['torn'])} of {t.height}. They could not be repaired: "
                     f"{t.meta.get('unrepaired', 'not tried')}. They are shown only where no other tile covers them; there the mosaic is torn as well.")
    for c in comps[1:]:
        if len(c) > 1:
            f.append(f"A group of {len(c)} tiles is not tied to the rest, so its distance from the rest is only as good as the stage: "
                     f"{', '.join(lab[i] for i in c)}.")
    lone = [lab[c[0]] for c in comps[1:] if len(c) == 1]
    if lone:
        f.append(f"Not tied by any overlap, placed from the stage position (normal for tiles that show only grid bar or empty resin): {', '.join(lone)}.")
    n = np.zeros(len(lab), int)
    for s in seams:
        if s.ok:
            n[[s.a, s.b]] += len(s.pa)
    weak = [f"{lab[i]} ({n[i]})" for i in range(len(lab)) if 0 < n[i] < (30 if mosaic.scanned else 10)]
    if weak:
        f.append(f"Tied by few matches (count in brackets), check by eye: {', '.join(weak)}.")
    bad = [f"{lab[s.a]} / {lab[s.b]}" for s in seams if s.status == "rejected"]
    if bad:
        f.append(f"Matches rejected because they contradict the rest of the mosaic: {', '.join(bad)}.")
    poor = [(np.nanpercentile(c, 95), f"{lab[s.a]} / {lab[s.b]}") for s, c in zip(seams, cv)
            if s.ok and np.isfinite(c).any() and np.nanpercentile(c, 95) > 3]
    if poor:
        f.append(f"Some left-out test patches are off by more than 3 px at {_worst(poor)}. Often harmless: it happens when the "
                 "end of an overlap is left out. If the final-image error of the join is small, the join is fine.")
    off = [(max(e), f"{lab[seams[k].a]} / {lab[seams[k].b]}") for k, e in checked.items() if max(e) > 2]
    if off:
        f.append(f"As-rendered check above 2 px somewhere in: {_worst(off)}.")
    if rend.soft:
        f.append(f"Out of focus compared with neighbors, shown underneath them: {', '.join(lab[i] for i in rend.soft)}.")
    return f


def _colour(v):
    return RAMP[int(np.searchsorted(EDGES, v))]


def _layout_svg(mosaic, seams, cv):
    nom = np.array([t.nominal for t in mosaic.tiles])
    k = 720 / (np.ptp(nom[:, 0]) + mosaic.tiles[0].width)
    W, H = 720, (np.ptp(nom[:, 1]) + mosaic.tiles[0].height) * k
    cen = [((t.nominal[0] + t.width / 2) * k, (t.nominal[1] + t.height / 2) * k) for t in mosaic.tiles]
    o = [f'<svg viewBox="0 0 {W:.0f} {H + 46:.0f}" role="img" aria-label="Held-out error of each overlap">']
    for t in mosaic.tiles:
        o.append(f'<rect x="{t.nominal[0] * k + 2:.1f}" y="{t.nominal[1] * k + 2:.1f}" width="{t.width * k - 4:.1f}" '
                 f'height="{t.height * k - 4:.1f}" rx="4" fill="var(--cell)" stroke="var(--grid)"/>')
    for s, c in zip(seams, cv):
        (xa, ya), (xb, yb) = cen[s.a], cen[s.b]
        name = f"{mosaic.tiles[s.a].label} to {mosaic.tiles[s.b].label}"
        u = np.array([xb - xa, yb - ya]); u = u / np.hypot(*u) * 20
        pos = f'x1="{xa + u[0]:.1f}" y1="{ya + u[1]:.1f}" x2="{xb - u[0]:.1f}" y2="{yb - u[1]:.1f}"'
        if s.ok and np.isfinite(c).any():
            v = np.nanpercentile(c, 95)
            o.append(f'<line {pos} stroke="{_colour(v)}" stroke-width="6" stroke-linecap="round"/>'
                     f'<line {pos} stroke="transparent" stroke-width="18"><title>{name}: 95th percentile {v:.2f} px, {len(s.pa)} matches</title></line>')
        else:
            o.append(f'<line {pos} stroke="var(--mut)" stroke-width="1.5" stroke-dasharray="3 4"><title>{name}: {s.status}</title></line>')
    for t, (x, y) in zip(mosaic.tiles, cen):
        o.append(f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle">{t.label}</text>')
    names = ["< 0.25"] + [f"{a:g} to {b:g}" for a, b in zip(EDGES, EDGES[1:])] + ["> 3 px"]
    for i, (c, n) in enumerate(zip(RAMP, names)):
        o.append(f'<rect x="{i * 100 + 2}" y="{H + 18:.0f}" width="16" height="8" rx="3" fill="{c}"/>'
                 f'<text class="m" x="{i * 100 + 23}" y="{H + 27:.0f}">{n}</text>')
    o.append(f'<text class="m" x="{600}" y="{H + 27:.0f}">dashed: no match</text></svg>')
    return "".join(o)


def drift_curves(mosaic, sol, cache, n=60):
    """Drift of every tile at n scan positions, NaN where nothing was scanned: (positions, curves)."""
    u = np.linspace(0, 1, n)
    cur = np.stack([sol.drift(i, u * t.height) for i, t in enumerate(mosaic.tiles)])
    for i in range(len(mosaic.tiles)):
        d = np.asarray(cache.dist(i))
        seen = np.flatnonzero((d > 0).any(1)) / d.shape[0]
        cur[i, (u < seen.min() - 0.01) | (u > seen.max() + 0.01)] = np.nan
        cur[i] -= np.nanmean(cur[i], axis=0)
    return u, cur


def _outline(rend, i):
    """Corners of the imaged part of a tile, in mosaic pixels."""
    d = np.asarray(rend.cache.dist(i))[::4, ::4]
    c, _ = cv2.findContours((d > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not c:
        return []
    c = cv2.approxPolyDP(max(c, key=cv2.contourArea), 3, True)[:, 0].astype(float) * 4 * DBIN
    return np.round(rend.sol.to_mosaic(i, c) - rend.origin).astype(int).tolist()


def write_qc(path, mosaic, seams, sol, inten, rend, cv, rigid, vendor, checked, flagged, files):
    """Everything the user interface draws."""
    rnd = lambda v, k=3: None if v is None or not np.isfinite(v) else round(float(v), k)
    rows = []
    for k, (s, c) in enumerate(zip(seams, cv)):
        a, b = mosaic.tiles[s.a], mosaic.tiles[s.b]
        r = dict(a=s.a, b=s.b, status=s.status, n=len(s.pa), corner=bool(a.row != b.row and a.col != b.col))
        if s.ok:
            c = c[np.isfinite(c)]
            p, m, q, ax = join_line(rend, s)
            r.update(median=rnd(np.median(c)) if len(c) else None, p95=rnd(np.percentile(c, 95)) if len(c) else None,
                     rendered=rnd(max(checked[k])) if k in checked else None, axis=ax,
                     line=np.round([*p, *q]).astype(int).tolist(), at=np.round(m).astype(int).tolist())
        rows.append(r)
    u, cur = (drift_curves(mosaic, sol, rend.cache) if mosaic.scanned else (None, None))
    tiles = [dict(label=t.label, row=t.row, col=t.col, order=t.order, nominal=[rnd(v, 1) for v in t.nominal], size=[t.width, t.height],
                  outline=_outline(rend, i), soft=i in rend.soft,
                  drift=None if cur is None else [[rnd(v, 2) for v in cur[i, :, ax]] for ax in (0, 1)])
             for i, t in enumerate(mosaic.tiles)]
    out = dict(name=mosaic.name, pixel_size_nm=mosaic.pixel_size_nm, shape=list(rend.shape), inverted=rend.inverted, tiles=tiles, seams=rows,
               heldout=summarize(cv), rigid=rigid, vendor=vendor, rendered=summarize([np.array(v) for v in checked.values()]),
               step=[rnd(v / mosaic.tiles[0].scale, 0) for v in (inten.before, inten.after)], flags=flagged, files=files)
    if not mosaic.scanned:
        out["camera"] = dict(lens=[[rnd(v, 2) for v in r] for r in sol.lens_grid()], size=[mosaic.tiles[0].width, mosaic.tiles[0].height],
                             warp=[rnd(sol.warp_rms(i), 2) for i in range(len(mosaic.tiles))])
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh)


def _drift_svg(mosaic, sol, cache):
    rows, cols = [sorted({getattr(t, a) for t in mosaic.tiles}) for a in ("row", "col")]
    cw, ch = 136, 96
    u, cur = drift_curves(mosaic, sol, cache)
    lim = max(2.0, float(np.ceil(np.nanmax(np.abs(cur)) / 5) * 5))
    o = [f'<svg viewBox="0 0 {len(cols) * cw + 40} {len(rows) * ch + 6}" role="img" aria-label="Drift curve of each tile">']
    for i, t in enumerate(mosaic.tiles):
        x0, y0 = cols.index(t.col) * cw + 40, rows.index(t.row) * ch
        ends = cur[i][np.isfinite(cur[i, :, 0])][[0, -1]]
        w, h = cw - 10, ch - 12
        Y = lambda v: y0 + h / 2 - v / lim * (h / 2 - 4)
        o.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="4" fill="var(--cell)"/>'
                 f'<line x1="{x0}" x2="{x0 + w}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="var(--grid)"/>')
        for c, col in ((0, "--s1"), (1, "--s2")):
            pts = " ".join(f"{x0 + a * w:.1f},{Y(v):.1f}" for a, v in zip(u, cur[i, :, c]) if np.isfinite(v))
            o.append(f'<polyline points="{pts}" fill="none" stroke="var({col})" stroke-width="2"/>')
        o.append(f'<text class="m" x="{x0 + w - 5}" y="{y0 + 14}" text-anchor="end">{t.label}</text>'
                 f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="transparent"><title>{t.label}, first to last line: '
                 f'x {ends[0, 0]:+.1f} to {ends[1, 0]:+.1f} px, y {ends[0, 1]:+.1f} to {ends[1, 1]:+.1f} px</title></rect>')
    for r in range(len(rows)):
        for v in (lim, 0, -lim):
            o.append(f'<text class="m" x="34" y="{r * ch + (ch - 12) / 2 - v / lim * ((ch - 12) / 2 - 8) + 4:.1f}" text-anchor="end">{v:+.0f}</text>'
                     .replace("+0<", "0<"))
    return "".join(o) + "</svg>"


def join_line(rend, s):
    """Where the visible join between two tiles runs in the mosaic: (start, middle, end, axis).
    Axis 0 means the tiles sit side by side."""
    top, low = sorted((s.a, s.b), key=rend.order.index)
    t, n = rend.mosaic.tiles[top], rend.mosaic.tiles
    d = np.array(n[low].nominal) - np.array(t.nominal)
    ax = int(abs(d[1]) > abs(d[0]))
    p = s.pa if top == s.a else s.pb
    p = p[np.argsort(p[:, 1 - ax])][[0, len(p) // 2, -1]].copy()
    if rend.mosaic.scanned:
        p[:, ax] = ((t.width, t.height)[ax] - 22) if d[ax] > 0 else 22
    else:                                        # joins run along the middle of the overlap
        q = s.pa if top == s.a else s.pb
        p[:, ax] = (q[:, ax].min() + q[:, ax].max()) / 2
    return (*(rend.sol.to_mosaic(top, p) - rend.origin), ax)


def _crop(rend, s, size=480):
    """Final mosaic around the visible join between two tiles, at full resolution."""
    _, c, _, ax = join_line(rend, s)
    x, y = np.clip((c - size / 2).astype(int), 0, np.array(rend.shape[::-1]) - size)
    b = rend.block(int(x), int(y), size, size)
    if b is None or (b > 0).mean() < 0.5:
        return None
    if rend.inverted:
        b = invert(b, rend.inverted)
    lo, hi = np.percentile(b[b > 0], (0.5, 99.5))
    im = np.where(b > 0, np.clip((b - lo) / max(hi - lo, 1) * 255, 0, 255), 0).astype(np.uint8)
    for a, z in ((0, 16), (size - 16, size)):      # ticks at the border show where the join runs
        if ax == 0:
            im[a:z, size // 2 - 1:size // 2 + 1] = 255
        else:
            im[size // 2 - 1:size // 2 + 1, a:z] = 255
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf).decode()


LIMIT = {True: """A smooth distortion shared by neighboring tiles, such as drift that repeats
in every tile of a row, leaves all seams closed and cannot be detected. In synthetic tests with 15 px of drift it reached a few px over the mosaic.""",
         False: """Slow bending of the whole mosaic leaves all seams closed and cannot be detected, so treat
distances across many tiles with care. Thin sections also stretch under the beam; the mosaic shows an average of their states."""}


def _lens_html(sol):
    """Lens distortion as arrows on one tile."""
    g = sol.lens_grid()
    t = sol.mosaic.tiles[0]
    k, zoom = 560 / t.width, 25
    big = float(np.hypot(g[:, 2], g[:, 3]).max())
    o = [f'<svg viewBox="-20 -20 600 {t.height * k + 40:.0f}" style="max-width:600px" role="img" aria-label="Lens distortion over one tile">'
         f'<rect width="560" height="{t.height * k:.0f}" rx="4" fill="var(--cell)"/>']
    for x, y, dx, dy in g:
        o.append(f'<line x1="{x * k:.1f}" y1="{y * k:.1f}" x2="{x * k + dx * k * zoom:.1f}" y2="{y * k + dy * k * zoom:.1f}" stroke="var(--s1)" stroke-width="2"/>'
                 f'<circle cx="{x * k:.1f}" cy="{y * k:.1f}" r="2.5" fill="var(--s1)"/>')
    return (f'<h2>Lens distortion</h2><p class="mut">Shared by all tiles and corrected. Lines are drawn {zoom} times too long; '
            f'the largest is {big:.1f} px.</p>{"".join(o)}</svg>')


def write_csv(path, mosaic, seams, sol, cv, checked):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tile_a", "tile_b", "status", "matches", "median_score", "fit_median_px", "heldout_median_px",
                    "heldout_p95_px", "rendered_max_px"])
        for k, (s, c) in enumerate(zip(seams, cv)):
            row = [mosaic.tiles[s.a].label, mosaic.tiles[s.b].label, s.status, len(s.pa)]
            if s.ok:
                c = c[np.isfinite(c)]
                row += [f"{np.median(s.score):.3f}", f"{np.median(np.hypot(*sol.residuals(s).T)):.3f}",
                        *(f"{np.percentile(c, q):.3f}" if len(c) else "" for q in (50, 95)),
                        f"{max(checked[k]):.3f}" if k in checked else ""]
            w.writerow(row)


def write_html(path, mosaic, seams, sol, inten, rend, cv, rigid, vendor, checked, flagged, outputs):
    esc = html.escape
    c, ck = summarize(cv), summarize([np.array(v) for v in checked.values()])
    nm = mosaic.pixel_size_nm
    f = lambda d, k: f"{d[k]:.2f} px" if d and d.get("n") else "n/a"
    rows = [("This solution, held-out patches", c), ("One rigid shift per tile, held-out patches", rigid)]
    if vendor:
        rows.append((f"{MAKER.get(mosaic.source, 'Microscope')}'s saved solution, same patches", vendor))
    rows.append(("This solution, as rendered, random positions", ck))
    order = sorted((k for k, s in enumerate(seams) if s.ok and len(s.pa) >= 8 and np.isfinite(cv[k]).any()),
                   key=lambda k: -np.nanpercentile(cv[k], 95))
    pick = order[:6] + order[len(order) // 2:len(order) // 2 + 3]
    figs = []
    for k in pick:
        im = _crop(rend, seams[k])
        if im:
            s = seams[k]
            figs.append(f'<figure><img alt="" src="data:image/jpeg;base64,{im}"><figcaption>{mosaic.tiles[s.a].label} / {mosaic.tiles[s.b].label}, '
                        f"held-out 95th percentile {np.nanpercentile(cv[k], 95):.2f} px</figcaption></figure>")
    tied = sum(1 for i in range(len(mosaic.tiles)) if any(s.ok and i in (s.a, s.b) for s in seams))
    h, w = rend.shape
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{esc(mosaic.name)} stitching report</title><style>{CSS}</style><body class="viz"><main>
<h1>{esc(mosaic.name)}</h1><p class="mut">{len(mosaic.tiles)} tiles, {w:,} x {h:,} px at {nm:g} nm. {esc('; '.join(outputs))}{f'. Gray values are inverted: {rend.inverted} - original value.' if rend.inverted else ''}</p>
<div class="tiles"><div class="tile">Typical seam error<b>{f(c, 'median')}</b><span class="mut">{c.get('median', 0) * nm:.1f} nm, held-out median</span></div>
<div class="tile">95% of patches within<b>{f(c, 'p95')}</b><span class="mut">{c.get('p95', 0) * nm:.1f} nm, held-out</span></div>
<div class="tile">Tiles tied<b>{tied} of {len(mosaic.tiles)}</b><span class="mut">{sum(s.ok for s in seams)} of {len(seams)} overlaps matched</span></div>
<div class="tile">Brightness step at seams<b>{inten.after / mosaic.tiles[0].scale:.0f}</b><span class="mut">counts, was {inten.before / mosaic.tiles[0].scale:.0f}</span></div></div>
<h2>Needs a look</h2>{'<ul>' + ''.join(f'<li>{esc(x)}</li>' for x in flagged) + '</ul>' if flagged else '<p>Nothing flagged.</p>'}
<h2>Accuracy</h2><p>Held-out: parts of each seam were left out of the fit and then used to measure it.</p>
<div class="scroll"><table><tr><th></th><th>Median</th><th>RMS</th><th>95th percentile</th><th>Max</th></tr>
{''.join(f"<tr><td>{n}</td><td>{f(d, 'median')}</td><td>{f(d, 'rms')}</td><td>{f(d, 'p95')}</td><td>{f(d, 'max')}</td></tr>" for n, d in rows)}</table></div>
<h2>Error of each overlap</h2><p class="mut">Held-out 95th percentile, px. Hover over a line for details; every value is in seams.csv.</p>{_layout_svg(mosaic, seams, cv)}
{_lens_html(sol) if not mosaic.scanned else ''}{'<h2>Drift during each tile</h2><p class="mut">Correction in px from first scan line (left) to last (right); gaps were not scanned.<span style="white-space:nowrap"><span class="key" style="background:var(--s1)"></span>x<span class="key" style="background:var(--s2)"></span>y</span></p>' + _drift_svg(mosaic, sol, rend.cache) if mosaic.scanned else ''}
<h2>Joins at full resolution</h2><p class="mut">The six highest-error joins, then three typical ones. White ticks at the border mark where the join runs.</p><div class="crops">{''.join(figs)}</div>
<h2>What these numbers cannot show</h2><p>Seams reveal only differences between tiles. {LIMIT[bool(mosaic.scanned)]}
The scale is that of the individual tiles; the stage is not used to calibrate it.</p></main></body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
