"""Reads single sections of an MRC stack (the format SerialEM and IMOD write)."""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import numpy as np

TYPES = {0: "i1", 1: "i2", 2: "f4", 6: "u2"}


@dataclass(frozen=True)
class Header:
    nx: int
    ny: int
    nz: int
    dtype: np.dtype
    start: int                  # byte position of the first section
    minimum: float
    angstrom: float             # pixel size, 0 if the file does not say
    labels: tuple


def header(path) -> Header:
    with open(path, "rb") as fh:
        h = fh.read(1024)
    if len(h) < 1024:
        raise ValueError(f"Not an MRC file: {path}")
    order = next((o for o in "<>" if 0 < struct.unpack(o + "i", h[:4])[0] < 1 << 20
                  and struct.unpack(o + "i", h[12:16])[0] in (0, 1, 2, 4, 6, 12, 101)), None)
    if order is None:
        raise ValueError(f"Not an MRC file: {path}")
    nx, ny, nz, mode = struct.unpack(order + "4i", h[:16])
    if mode not in TYPES:
        raise ValueError(f"MRC pixel type {mode} is not supported: {path}")
    kind = TYPES[mode]
    if mode == 0:
        # IMOD files say in a flag whether bytes are signed; without its stamp, SerialEM-era bytes are unsigned
        stamp, flags = h[152:156] == b"IMOD", struct.unpack(order + "i", h[156:160])[0]
        kind = "i1" if stamp and flags & 1 else "u1"
    mx, cell = struct.unpack(order + "i", h[28:32])[0], struct.unpack(order + "f", h[40:44])[0]
    n = struct.unpack(order + "i", h[220:224])[0]
    labels = tuple(h[224 + 80 * i:304 + 80 * i].decode("latin-1").strip(" \0") for i in range(min(max(n, 0), 10)))
    out = Header(nx, ny, nz, np.dtype(order + kind), 1024 + struct.unpack(order + "i", h[92:96])[0],
                 struct.unpack(order + "f", h[76:80])[0], cell / mx if mx > 0 else 0.0, labels)
    if os.path.getsize(path) < out.start + nx * ny * nz * out.dtype.itemsize:
        raise ValueError(f"The MRC file is incomplete, it is shorter than its header says: {path}")
    return out


def section(path, z, h: Header | None = None) -> np.ndarray:
    """One section with the first row at the top, as IMOD shows it (the file starts at the bottom)."""
    h = h or header(path)
    if not 0 <= z < h.nz:
        raise ValueError(f"Section {z} is not in {path}, which has {h.nz}")
    with open(path, "rb") as fh:
        fh.seek(h.start + z * h.nx * h.ny * h.dtype.itemsize)
        a = np.fromfile(fh, h.dtype, h.nx * h.ny)
    return a.reshape(h.ny, h.nx)[::-1]
