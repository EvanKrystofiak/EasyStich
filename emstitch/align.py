"""Matching and solving, end to end."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .match import MatchConfig, match_pair, refine_pair, rescue_pair
from .solve import SolveConfig, components, reject_gross, solve
from .torn import repair_tile


def tracked(results, total, stage, progress):
    """Collect an iterator of results while reporting how far along it is."""
    out = []
    progress(stage, 0, total)
    for k, r in enumerate(results, 1):
        out.append(r)
        progress(stage, k, total)
    return out


def no_progress(stage, done, total):
    pass


def offset(sol, a, b):
    """Where tile b's origin lies in tile a, as seen from the middle of their overlap."""
    o = sol.nominal + sol.shift
    d = o[b] - o[a]
    if sol.mosaic.scanned:
        return d
    s = np.array([[t.width, t.height] for t in (sol.mosaic.tiles[a], sol.mosaic.tiles[b])], float)
    mid = (np.maximum(0, d) + np.minimum(s[0], d + s[1])) / 2 - d
    return sol.to_tile(a, sol.to_mosaic(b, mid)) - mid


def align(cache, mcfg=MatchConfig(), scfg=SolveConfig(), workers=4, log=print, progress=no_progress):
    mos = cache.mosaic
    with ThreadPoolExecutor(workers) as ex:
        n = len(mos.tiles)
        tracked(ex.map(cache.prepare, range(n)), n, "read", progress)
        log("tiles cached")
        pairs = mos.pairs()
        seams = tracked(ex.map(lambda p: match_pair(cache, *p, mcfg), pairs), len(pairs), "match", progress)
        log(f"first pass: {sum(s.ok for s in seams)} of {len(seams)} overlaps matched")
        for i in [i for i, t in enumerate(mos.tiles) if t.meta.get("torn")]:
            t = mos.tiles[i]
            if repair_tile(cache, i, seams):
                log(f"{t.label}: torn lines put back in place")
                again = [k for k, s in enumerate(seams) if i in (s.a, s.b)]
                for k, s in zip(again, ex.map(lambda k: match_pair(cache, *pairs[k], mcfg), again)):
                    seams[k] = s
            else:
                log(f"{t.label}: torn lines left as they are ({t.meta['unrepaired']})")
        for _ in range(2):            # a rescued seam can improve the prediction for the next one
            rough = reject_gross(mos, seams, scfg)
            retry = [i for i, s in enumerate(seams) if not s.ok]
            def again(i):
                s = seams[i]
                return rescue_pair(cache, s.a, s.b, offset(rough, s.a, s.b), mcfg)

            fresh = list(ex.map(again, retry))
            for i, s in zip(retry, fresh):
                if s.ok:
                    seams[i] = s
            log(f"rescue pass: {sum(s.ok for s in fresh)} of {len(retry)} more")
            if not any(s.ok for s in fresh):
                break
        if mos.bends:
            side = [i for i, s in enumerate(seams) if (mos.tiles[s.a].row == mos.tiles[s.b].row) != (mos.tiles[s.a].col == mos.tiles[s.b].col)]
            for _ in range(2):
                sol, before = reject_gross(mos, seams, scfg), sum(len(s.pa) for s in seams if s.ok)

                def refined(i):
                    a, b = seams[i].a, seams[i].b
                    return refine_pair(cache, a, b, lambda p: sol.to_tile(a, sol.to_mosaic(b, p)) - p, mcfg)

                for i, s in zip(side, list(ex.map(refined, side))):
                    if s.ok:
                        seams[i] = s
                log(f"matched again with the lens distortion known: {before} to {sum(len(s.pa) for s in seams if s.ok)} patches")
    reject_gross(mos, seams, scfg)
    sol = solve(mos, seams, scfg)
    comps = components(mos, seams)
    for c in comps[1:]:
        log("WARNING: not tied to the main mosaic, placed from the stage position: "
            + ", ".join(mos.tiles[i].label for i in c))
    return seams, sol, comps


def summarize(err):
    e = np.concatenate([x[np.isfinite(x)] for x in err]) if err else np.zeros(0)
    if not len(e):
        return dict(n=0)
    return dict(n=len(e), rms=float(np.sqrt((e ** 2).mean())), median=float(np.median(e)),
                p95=float(np.percentile(e, 95)), max=float(e.max()))
