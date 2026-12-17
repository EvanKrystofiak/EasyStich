"""Command line: python -m emstitch <region folder> -o <output folder>"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"        # never touch the GPU
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import shutil
import sys
import time

import cv2
import numpy as np

from . import __version__, intensity, report
from .align import align, summarize
from .cache import TileCache
from .readers import read
from .render import Renderer, write_tiff, write_zarr
from .solve import cross_validate


STAGING = "_in_progress"


def publish(new, out, name, replace_mosaic):
    """Swap finished files in for those of an earlier run."""
    mine = ["solution.json", "seams.csv", "report.html"]
    if replace_mosaic:
        mine += ["qc.json", "preview.png", name + ".ome.zarr", name + ".ome.tif"]
    try:
        for f in mine:
            src, dst = os.path.join(new, f), os.path.join(out, f)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            elif os.path.exists(dst):
                os.remove(dst)
            if os.path.exists(src):
                os.replace(src, dst)
    except OSError as e:
        sys.exit(f"Finished, but an earlier result could not be replaced; it may be open in another program ({e}). "
                 f"The remaining new files are in {new}. Move them before stitching this mosaic again.")
    shutil.rmtree(new, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="emstitch", description="Drift-aware stitching of tiled microscopy data (CPU only).")
    ap.add_argument("input", help="Atlas 5 region folder or .ve-mif file, SerialEM .mdoc file, Tomo5 search map folder, or Leica .lif file ('file.lif::2' is its second tile scan)")
    ap.add_argument("-o", "--output", required=True, help="folder for results; a subfolder per mosaic is made")
    ap.add_argument("--workers", type=int, default=4, help="parallel threads (default 4)")
    ap.add_argument("--format", choices=("zarr", "tiff", "both"), default="both")
    ap.add_argument("--no-intensity", action="store_true", help="leave pixel brightness as recorded")
    ap.add_argument("--invert", action="store_true", help="swap dark and bright in the mosaic; areas without image stay 0")
    ap.add_argument("--feather", type=float, default=32, help="blend width at joins, px (default 32)")
    ap.add_argument("--projection", choices=("auto", "focus", "max"), default="auto",
                    help="Z stacks: best focus or maximum (auto: best focus for widefield, maximum for confocal)")
    ap.add_argument("--channel", type=int, default=1, help="which channel to stitch, from 1 (Leica files)")
    ap.add_argument("--pixel-size", type=float, metavar="NM", help="true pixel size in nm, if the recorded one is wrong")
    ap.add_argument("--align-only", action="store_true", help="solve and report, but do not write the mosaic")
    ap.add_argument("--keep-cache", action="store_true", help="keep the working copies, so a rerun starts faster")
    ap.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)     # machine-readable, for the UI
    a = ap.parse_args(argv)
    if a.workers < 1 or a.feather <= 0 or (a.pixel_size is not None and a.pixel_size <= 0):
        ap.error("--workers, --feather and --pixel-size must be positive")
    cv2.setNumThreads(1)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    last = {}

    def progress(stage, done, total):
        pct = 100 * done // max(total, 1)
        if a.progress and last.get(stage) != pct:
            last[stage] = pct
            print("@" + json.dumps(dict(stage=stage, percent=pct)), flush=True)

    mos = read(a.input, projection=None if a.projection == "auto" else a.projection, channel=a.channel)
    if a.pixel_size:
        for t in mos.tiles:                     # tile positions were worked out with the recorded size
            t.nominal = tuple(v * mos.pixel_size_nm / a.pixel_size for v in t.nominal)
        mos.pixel_size_nm = a.pixel_size
    out = os.path.join(a.output, mos.name)
    final, out = out, os.path.join(out, STAGING)      # an earlier result stays intact until this one is complete
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    log(f"{mos.name}: {len(mos.tiles)} tiles, {mos.pixel_size_nm:g} nm/px, {mos.source}")
    cache = TileCache(mos, os.path.join(final if a.keep_cache else out, "cache"), max_raw=min(len(mos.tiles), 16))
    seams, sol, comps = align(cache, workers=a.workers, log=log, progress=progress)
    if not any(s.ok for s in seams):
        sys.exit("No overlap could be matched, so there is nothing to solve. Check the overlap and image quality.")
    progress("solve", 0, 1)
    inten = intensity.fit(cache, seams, sol)
    if a.no_intensity:
        fitted, inten = inten, intensity.neutral(mos)
        inten.detail, inten.before, inten.after = fitted.detail, fitted.before, fitted.before
    cv = cross_validate(mos, seams)
    rigid = summarize(cross_validate(mos, seams, drift=False))
    c = summarize(cv)
    progress("solve", 1, 1)
    log(f"held-out seam error: median {c['median']:.2f} px, 95 % within {c['p95']:.2f} px (rigid: {rigid['median']:.2f}, {rigid['p95']:.2f})")
    rend = Renderer(cache, sol, inten, a.feather)
    files = []
    if not a.align_only:
        log(f"rendering {rend.shape[1]:,} x {rend.shape[0]:,} px")
        zp, tp = os.path.join(out, mos.name + ".ome.zarr"), os.path.join(out, mos.name + ".ome.tif")
        levels = write_zarr(rend, zp, a.workers, log, progress, a.invert)
        small = next((z for z in levels if max(z.shape) <= 4096), levels[-1])[:]
        if (small > 0).any():
            lo, hi = np.percentile(small[small > 0], (0.2, 99.8))
            cv2.imwrite(os.path.join(out, "preview.png"),
                        np.where(small > 0, np.clip((small - lo) / max(hi - lo, 1) * 255, 0, 255), 0).astype(np.uint8))
        if a.format != "zarr":
            log("writing TIFF")
            write_tiff(levels, tp, mos.pixel_size_nm, a.workers, progress)
            files.append(os.path.basename(tp))
        if a.format == "tiff":
            shutil.rmtree(zp)
        else:
            files.insert(0, os.path.basename(zp))
    log("checking rendered seams")
    checked = report.rendered_check(rend, seams, progress=progress)
    scale = report.stage_scale(mos, seams, sol)
    flagged = report.flags(mos, seams, comps, cv, rend, checked, scale)
    vendor = report.vendor_error(mos, seams)
    with open(os.path.join(out, "solution.json"), "w") as fh:
        json.dump(dict(emstitch=__version__, mosaic=mos.name, pixel_size_nm=mos.pixel_size_nm,
                       origin=rend.origin.tolist(), shape=rend.shape, inverted=rend.inverted,
                       repairs={t.name: t.meta["repair"] for t in mos.tiles if "repair" in t.meta}, alignment=sol.to_dict(), intensity=inten.to_dict(),
                       heldout=c, rigid_heldout=rigid, vendor=vendor, stage_scale=scale,
                       rendered=summarize([np.array(v) for v in checked.values()]), flags=flagged), fh, indent=1)
    report.write_csv(os.path.join(out, "seams.csv"), mos, seams, sol, cv, checked)
    report.write_html(os.path.join(out, "report.html"), mos, seams, sol, inten, rend, cv, rigid, vendor, checked, flagged, files)
    if not a.align_only:
        report.write_qc(os.path.join(out, "qc.json"), mos, seams, sol, inten, rend, cv, rigid, vendor, checked, flagged, files)
    if not a.keep_cache:
        shutil.rmtree(cache.folder, ignore_errors=True)
    publish(out, final, mos.name, not a.align_only)
    for f in flagged:
        log("CHECK: " + f)
    log("done: " + final)


if __name__ == "__main__":
    main()
