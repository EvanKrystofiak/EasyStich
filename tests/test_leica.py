"""Leica tile scans with Z stacks end to end, against a known truth."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from emstitch.__main__ import main
from emstitch.align import align, offset
from emstitch.cache import TileCache, read_raw
from emstitch.model import Tile
from emstitch.project import sharpness
from emstitch.readers import discover, read
from synth_lif import SLICES, TILE, make_lif


class TestLeica(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.path = os.path.join(tmp.name, "scan.lif")

    def joins(self, mos, origin):
        """Error of every solved neighbor offset, px."""
        seams, sol, _ = align(TileCache(mos, os.path.join(self.dir, "cache")), log=lambda s: None)
        self.assertGreaterEqual(sum(s.ok for s in seams), 7)
        return [np.hypot(*(offset(sol, s.a, s.b) - (origin[s.b] - origin[s.a]))) for s in seams if s.ok]

    def test_widefield(self):
        truth, origin = make_lif(self.path)
        self.assertEqual(discover(self.dir)[0], [self.path])
        m = read(self.path)
        self.assertEqual((m.name, len(m.tiles), m.info["projection"], m.info["missing"]), ("scan", 6, "best focus", []))
        self.assertAlmostEqual(m.pixel_size_nm, 200)
        self.assertEqual([(t.row, t.col) for t in m.tiles], [(1, 1), (2, 1), (1, 2), (2, 2), (1, 3), (2, 3)])
        t = m.tiles[2]
        x, y = origin[2]
        want = truth[y:y + TILE, x:x + TILE]
        err = lambda a: np.abs(a.astype(float) - want).mean()
        middle = err(t.stack.read(SLICES // 2))
        highest = err(read_raw(read(self.path, projection="max").tiles[2]))
        focus = err(read_raw(t))
        print(f"\nprojection error, counts: best focus {focus:.1f}, maximum {highest:.1f}, middle slice {middle:.1f}")
        self.assertLess(focus, 0.5 * min(middle, highest))
        self.assertLess(max(self.joins(m, origin)), 0.5)

    def test_confocal(self):
        truth, origin = make_lif(self.path, confocal=True, tilt=False)
        m = read(self.path, channel=2)
        self.assertEqual((len(m.tiles), m.info["projection"], m.info["channels"], m.info["mode"]), (6, "maximum", 2, "Confocal"))
        self.assertIn("channel 2", m.info["notes"][0])
        s = m.tiles[3].stack
        np.testing.assert_array_equal(read_raw(m.tiles[3]), np.maximum(np.max([s.read(k) for k in range(SLICES)], 0), 1))
        x, y = origin[3]
        self.assertGreater(np.corrcoef(read_raw(m.tiles[3]).ravel(), truth[y:y + TILE, x:x + TILE].ravel())[0, 1], 0.9)
        first = read(self.path, channel=1).tiles[3].stack
        np.testing.assert_array_equal(first.read(4), 255 - s.read(4))
        self.assertLess(max(self.joins(m, origin)), 0.5)
        with self.assertRaisesRegex(ValueError, "no channel 3"):
            read(self.path, channel=3)

    def test_interrupted_copy(self):
        one = 2 * TILE * TILE
        make_lif(self.path, lose=one * SLICES + 3 * one + 1000)
        m = read(self.path)
        self.assertEqual(m.info["missing"], ["r2-c3"])
        self.assertEqual([len(t.stack.offsets) for t in m.tiles], [SLICES] * 4 + [SLICES - 4])
        self.assertIn("r1-c3 has only 5 of its 9 slices", m.info["notes"][0])

    def test_end_to_end(self):
        make_lif(self.path)
        out = os.path.join(self.dir, "out")
        for extra, nm in (([], 200), (["--pixel-size", "210"], 210)):
            with contextlib.redirect_stdout(io.StringIO()):
                main([self.path, "-o", out, "--format", "tiff", *extra])
            with open(os.path.join(out, "scan", "qc.json")) as fh:
                q = json.load(fh)
            self.assertLess(q["rendered"]["median"], 0.5)
            self.assertAlmostEqual(q["pixel_size_nm"], nm)
            self.assertEqual(any("disagree" in f for f in q["flags"]), nm == 210)
            with tifffile.TiffFile(os.path.join(out, "scan", "scan.ome.tif")) as f:
                self.assertIn(f'PhysicalSizeX="{nm / 1000:g}"', f.ome_metadata)

    def test_sharper_tile_is_shown(self):
        """Columns go from sharp (left) to blurred (right), so in an overlap the right tile is the sharp one."""
        from emstitch import intensity
        from emstitch.render import Renderer
        make_lif(self.path, nx=2, ny=2)
        m = read(self.path)
        for t in m.tiles:                           # keep only slices that are in focus at the left
            t.stack.offsets = t.stack.offsets[:4]
        c = TileCache(m, os.path.join(self.dir, "cache"))
        _, sol, _ = align(c, log=lambda s: None)
        r = Renderer(c, sol, intensity.neutral(m), feather=8)
        shown = r.block(0, 0, r.shape[1], r.shape[0])
        r.sharp = None
        middle = r.block(0, 0, r.shape[1], r.shape[0])
        x = int(sol.to_mosaic(2, np.array([[20.0, 250.0]]))[0, 0] - r.origin[0])
        strip = np.s_[40:400, x:x + 20]             # left half of the overlap, where the middle rule shows the blurred tile
        self.assertGreater(sharpness(shown[strip], 8).mean(), 1.5 * sharpness(middle[strip], 8).mean())


if __name__ == "__main__":
    unittest.main()
