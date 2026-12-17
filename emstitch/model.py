"""Source-independent description of a tiled acquisition.

Coordinates everywhere: pixels, x right, y down, pixel (0, 0) is the centre of the
top-left pixel. ``Tile.nominal`` is where the tile's pixel (0, 0) should sit in the
mosaic according to the microscope.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Tile:
    name: str
    path: str
    width: int
    height: int
    nominal: tuple[float, float]
    order: int                      # acquisition order, 0 = first
    group: str = "all"              # tiles expected to share a stage landing offset
    row: int = 0
    col: int = 0
    meta: dict = field(default_factory=dict)
    section: int | None = None      # number of the image inside ``path`` when that is a stack
    stack: object | None = None     # project.Stack when the tile is a Z stack
    projection: str | None = None   # how to turn that stack into one image
    lift: float = 0.0               # added to stored values, so that none is 0 or negative
    scale: float = 1.0              # stored values are multiplied by this before ``lift`` is added
    rows_used: int | None = None    # lines recorded before a scan was stopped; the rest of the image is blank
    bottom_up: bool = True          # an MRC section starts with its lowest row, as SerialEM writes it

    @property
    def label(self) -> str:
        return f"r{self.row}-c{self.col}"


@dataclass
class Mosaic:
    name: str
    source: str
    pixel_size_nm: float
    tiles: list[Tile]
    scanned: bool = True            # lines recorded one after another (SEM) -> fit a drift curve
    fill_value: int | None = 0      # pixel value meaning "not imaged"
    info: dict = field(default_factory=dict)        # acquisition facts worth showing a person
    preview: str | None = None                      # small overview image made by the microscope
    bends: bool = False             # strong lens distortion (low magnification): the shift changes by tens of px along a join
    smooth: float = 0.0             # for matching images with few electrons per pixel: blur them this much, px. 0 = not noisy
    # Optional vendor solution, per tile: (2x2 matrix M, offset t), world = M @ p + t in pixels.
    reference: dict[str, tuple[np.ndarray, np.ndarray]] | None = None

    def pairs(self, min_overlap: int | None = None) -> list[tuple[int, int]]:
        """Index pairs whose nominal footprints overlap, earlier index first."""
        if min_overlap is None:
            min_overlap = 200 if self.scanned else 60
        out = []
        for i, a in enumerate(self.tiles):
            for j in range(i + 1, len(self.tiles)):
                b = self.tiles[j]
                x0, x1, y0, y1 = overlap_in_b(a, b)
                if x1 - x0 >= min_overlap and y1 - y0 >= min_overlap:
                    out.append((i, j))
        return out


def overlap_in_b(a: Tile, b: Tile) -> tuple[float, float, float, float]:
    """Nominal overlap rectangle (x0, x1, y0, y1) in tile b's pixel coordinates."""
    dx, dy = b.nominal[0] - a.nominal[0], b.nominal[1] - a.nominal[1]
    return max(0.0, -dx), min(b.width, a.width - dx), max(0.0, -dy), min(b.height, a.height - dy)
