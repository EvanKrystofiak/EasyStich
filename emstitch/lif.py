"""Leica .lif files: the XML description and where each image's bytes are."""
from __future__ import annotations

import os
import struct
import xml.etree.ElementTree as ET


class Lif:
    """``root``: the XML. ``blocks``: {memory block id: (offset, size)}. ``end``: data after this byte was never
    written, which happens when a copy is interrupted; equal to the file size for an intact file."""

    def __init__(self, path):
        self.path, self.size, self.blocks = path, os.path.getsize(path), {}
        with open(path, "rb") as fh:
            head = fh.read(13)
            if len(head) < 13 or head[:4] != b"\x70\0\0\0" or head[8] != 0x2A:
                raise ValueError(f"{path!r} is not a Leica LIF file")
            n = struct.unpack("<I", head[9:13])[0]
            try:
                self.root = ET.fromstring(fh.read(2 * n).decode("utf-16-le"))
            except (ET.ParseError, UnicodeDecodeError) as e:
                raise ValueError(f"The description inside {path!r} is damaged ({e})") from e
            self._walk(fh)
            self.end = self._written(fh)

    def _walk(self, fh):
        wide = int(self.root.get("Version", "1")) >= 2
        while fh.tell() + 8 <= self.size:
            mark, _ = struct.unpack("<II", fh.read(8))
            if mark != 0x70 or fh.read(1) != b"\x2a":
                return
            n = struct.unpack("<Q", fh.read(8))[0] if wide else struct.unpack("<I", fh.read(4))[0]
            if fh.read(1) != b"\x2a":
                return
            name = fh.read(2 * struct.unpack("<I", fh.read(4))[0]).decode("utf-16-le", "replace")
            self.blocks[name] = (fh.tell(), n)
            fh.seek(n, 1)

    def _written(self, fh, step=1 << 22):
        """End of the data. An interrupted copy often has its full size with only zeros at the end."""
        pos = self.size
        while pos > 0:
            a = max(0, pos - step)
            fh.seek(a)
            part = fh.read(pos - a).rstrip(b"\0")
            if part:
                last = a + len(part)
                return self.size if self.size - last < 1 << 16 else last
            pos = a
        return 0
