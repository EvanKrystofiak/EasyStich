# EasyStitch

Stitches tiled electron and light microscopy data and corrects drift and distortion within each tile. CPU only.
EasyStitch is the window; `emstitch` is the engine and command line behind it.

Supported now: Atlas 5 region folders (SEM), pyFIB tile sets (SEM, a folder with `tileset.json` and one `.bmp` per tile), SerialEM montages (TEM, an `.mrc` stack with its `.mrc.mdoc`),
Tomo5 search maps from a Krios or Glacios (folders with `SearchMap.dm` and one `.mrc` per tile)
and Leica LAS X tile scans (`.lif`, widefield or confocal, with or without Z stacks).

## Install (Windows)

1. Download or clone this repository.
2. With Python 3.11 or newer, from this folder: `pip install -r requirements.txt`. Use a separate environment, since
   zarr has to be version 2.
3. Make a folder `config` here with a text file `python.txt` in it, holding one line: the full path of that environment's
   `pythonw.exe`.

`python -m emstitch.ui` opens the window without step 3. The window uses Edge or Chrome. Tested on Windows 11 with Python 3.11.

## EasyStitch, the window

Double-click `EasyStitch.exe`. To start it from the desktop, make a shortcut to it; the exe itself has to stay
in this folder.

1. **Open folder…** Choose a region folder or the whole session folder; every mosaic inside is listed.
2. **Stitch…** Tick the mosaics, check the results folder, press Stitch. They run one after another. You may close
   the window; the work goes on, and starting EasyStitch again shows the progress.
3. **Overview, Mosaic, Joins** and **Drift** (SEM) or **Distortion** (TEM, Leica) show the result. Click a join to see it at full resolution.

An earlier result is replaced only when the new one is complete. Cancelling keeps it.

| File | Purpose |
|---|---|
| `config/python.txt` | Path of the `pythonw.exe` to use. Change this if the environment moves |
| `config/settings.json` | Last folder, results folder and options |
| `config/easystitch.log` | Messages, if EasyStitch does not start |
| `emstitch/ui/` | The window: a small web server (Python) and plain HTML and JavaScript |
| `launcher/` | Source of `EasyStitch.exe` and the script that builds it |

The server answers only to this computer and quits about 5 minutes after the window is closed, unless it is stitching.

## Command line

From this folder:

```powershell
python -m emstitch "D:\Data\Session\User\Region1" -o "D:\Results"
python -m emstitch "D:\Data\tiles\26560" -o "D:\Results"
python -m emstitch "D:\Data\montage.mrc.mdoc" -o "D:\Results"
python -m emstitch "D:\Data\Session\SearchMaps\SearchMap_1_20261013_113752" -o "D:\Results"
python -m emstitch "D:\Data\scan.lif" -o "D:\Results"
```

| Option | Effect |
|---|---|
| `--align-only` | Solve and report without writing the mosaic |
| `--format zarr\|tiff\|both` | Output type (default both) |
| `--no-intensity` | Leave pixel brightness as recorded |
| `--invert` | Swap dark and bright in all output files. Values are mirrored within the range the mosaic uses |
| `--feather N` | Blend width at joins in px (default 32) |
| `--projection auto\|focus\|max` | How a Z stack becomes one image (default auto: best focus for widefield, maximum for confocal) |
| `--channel N` | Channel to stitch, from 1 (Leica) |
| `--pixel-size NM` | True pixel size, if the recorded one is wrong |
| `--workers N` | Parallel threads (default 4) |
| `--keep-cache` | Keep working copies so a rerun starts faster |

## Output, in `<output>/<mosaic name>/`

| File | Contents |
|---|---|
| `report.html` | Accuracy, flagged problems, drift curves or lens distortion, full-resolution joins. Read this first |
| `<name>.ome.tif` | Pyramidal BigTIFF for Fiji, QuPath |
| `<name>.ome.zarr` | Same image for napari and Python |
| `preview.png` | Overview, at most 4096 px |
| `seams.csv` | Error of every overlap |
| `solution.json` | Every fitted parameter |
| `qc.json` | What EasyStitch draws: tile outlines, joins, drift curves |

Pixel value 0 means not imaged, also in an inverted mosaic. There each written value is `inverted` (in `solution.json`) minus
the original one, so inverting can be undone exactly. Source files are never changed.

## How it works

1. `readers/` turns the vendor metadata into a common tile list.
2. `match.py` measures displacement at many patches in every overlap, diagonal corners included.
   Overlaps that fail are retried around the position predicted by the rest of the mosaic.
3. `solve.py` fits all tiles together: one shift plus a smooth drift curve against scan line.
   Overlaps that contradict the others are rejected and reported.
4. `intensity.py` separates tile brightness from the brightening caused by earlier scans.
5. `render.py` resamples the raw tiles once. The first scan of a spot is shown, unless that tile
   is clearly out of focus.
6. `report.py` measures what is left, including on the resampled pixels.

pyFIB tiles use the same model as Atlas 5. Their 8 bit values are written as 16 bit, times 257, so that averages keep their
fractions. Tile places come from the stage readings and pyFIB's stage calibration; its own stitch, if present in `mosaic/`,
is only compared with. Tiles keep pyFIB's numbering, from r0-c0.

If the image jumps while a tile is scanned, no smooth drift curve fits. Such torn lines are found by comparing each line with
the next and repaired (`torn.py`): a jump moves whole lines, so each one is looked for in a neighboring tile and moved back
over its full width. Tissue that the jump skipped stays blank unless another tile covers it, and a loose strip at the edge of a
tile is left out. If the match is not clear, or two neighbors disagree, nothing is moved; the torn lines are then shown only
where no other tile covers them. The report lists every case, `solution.json` the details under `repairs`. Source files are not changed.

Camera images (TEM) differ in four ways, all in `camera.py`. There is no drift curve: a lens distortion shared by all tiles
and a gentle warp of each tile take its place. Overlaps are matched at their true width, down to about 60 px. Brightness is
one factor per tile plus the uneven illumination shared by all. Joins run along the middle of the overlaps.

Tomo5 search maps use the same camera model. Tile places come from `SearchMap.dm`; `SearchMap.mrc`, Tomo5's own map, has the
tiles pasted at those places without alignment and is not used. Pixel values are written as counts x 10 (less if that would not
fit; the Overview page says which), because dark areas hold only a few counts and averages need finer steps. With few
electrons per pixel (`DoseOnCamera`, typically on the Glacios) the images are blurred for matching, never in the result, and
longer patches are compared. Tiles that show only grid bar stay at their stage position. Maps of a single tile are not listed.

Z stacks (`project.py`) become one image per tile before anything else. *Best focus* takes each area from the slices in which
it is sharp, which keeps the haze of widefield images out. *Maximum* takes the brightest value along Z. Where projected tiles
overlap, the clearly sharper one is shown. The report says where a stack ended before the sample came into focus, and when
stage positions and recorded pixel size disagree. A `.lif` with several tile scans gives one mosaic each; on the command line
`scan.lif::2` is the second. Images lost to an interrupted copy are reported, and the rest is stitched. Confocal files have
only been tested with made-up data so far.

Limit: a smooth distortion shared by neighboring tiles leaves every seam closed, so it cannot be seen.

## Adding a source

Write `readers/<name>.py` with `NAME`, `find(folder, files)`, `can_read(path)` and `read(path) -> Mosaic`, then add it to
`READERS`. Set `scanned=False` for camera and light microscopy images, which selects the camera model.

## Tests

```powershell
python -m unittest discover -s tests -v
```
