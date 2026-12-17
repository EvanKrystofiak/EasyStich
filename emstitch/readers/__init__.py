"""Readers turn one acquisition format into a Mosaic. To add one, write ``find(folder, files)``,
``can_read(path)`` and ``read(path)`` in a new module and list it here."""
import os

from . import atlas, leica, pyfib, serialem, tomo5

READERS = [atlas, pyfib, serialem, tomo5, leica]
SKIP = {"chips", "system volume information", "windows", "program files", "program files (x86)"}


def discover(root: str, depth: int = 5, limit: int = 4000):
    """Find mosaics under a folder. Returns (paths, True if the search was cut short)."""
    found, seen = [], 0
    root = os.path.abspath(root)
    for d, subs, files in os.walk(root):
        seen += 1
        if seen > limit:
            return found, True
        hit = [p for r in READERS for p in r.find(d, files)]
        found += hit
        level = d[len(root):].count(os.sep)
        # an Atlas region folder holds only its own tiles; SerialEM data may have more folders below it
        stop = level >= depth or any(h.lower().endswith(".ve-mif") for h in hit)
        subs[:] = [] if stop else sorted(s for s in subs if not s.startswith((".", "$")) and not s.endswith(".zarr") and s.lower() not in SKIP)
    return found, False


def read(path: str, **options):
    """``options`` go to the reader: ``projection`` and ``channel`` for Z stacks and channels, which only Leica files have."""
    for r in READERS:
        if r.can_read(path):
            return r.read(path, **options) if r is leica else r.read(path)
    raise ValueError(f"No reader recognizes {path!r}. Supported: " + ", ".join(r.NAME for r in READERS))
