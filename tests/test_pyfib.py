import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from emstitch.__main__ import main
from emstitch.cache import read_raw, torn_lines
from emstitch.readers import discover, read
from synth_pyfib import PX, TEAR, make_tileset


class TestPyFIB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.folder = os.path.join(cls.tmp.name, "data", "26000")
        cls.truth = make_tileset(cls.folder, seed=5, exposure=0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def copy(self, change):
        """The tile set with a changed tileset.json, its images included."""
        d = os.path.join(self.tmp.name, "copy")
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(self.folder, d)
        p = os.path.join(d, "tileset.json")
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        change(doc, d)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
        return d

    def test_reader(self):
        doc = os.path.join(self.folder, "tileset.json")
        self.assertEqual(discover(os.path.dirname(self.folder))[0], [doc])             # not the copy in pyFIB's mosaic folder
        for p in (doc, self.folder):
            m = read(p)
            self.assertEqual((m.name, m.source, m.scanned, len(m.tiles)), ("26000", "pyfib", True, 6))
            self.assertAlmostEqual(m.pixel_size_nm, PX)
            self.assertEqual([t.label for t in m.tiles], ["r0-c0", "r0-c1", "r0-c2", "r1-c2", "r1-c1", "r1-c0"])
            self.assertEqual([t.group for t in m.tiles], ["+x"] * 4 + ["-x"] * 2)
            for t in m.tiles:
                np.testing.assert_allclose(t.nominal, (t.col * 2400, t.row * 2400), atol=0.01)
        self.assertEqual((m.info["kv"], m.info["dwell_us"], m.info["missing"]), (5, 1, []))
        self.assertIn("5.222 nm", m.info["notes"][0])                   # the calibration disagrees with the pixel size
        a = cv2.imread(m.tiles[1].path, 0)
        np.testing.assert_array_equal(read_raw(m.tiles[1]), np.maximum(a.astype(int) * 257, 1))

    def test_incomplete_and_foreign(self):
        def drop(doc, d):
            os.remove(os.path.join(d, "26000_r01_c00.bmp"))             # listed, but not copied
            doc["tiles"] = [t for t in doc["tiles"] if not t["name"].endswith("r01_c01")]       # never recorded
            doc["tiles"][0]["valid_rows"] = 1000

        m = read(self.copy(drop))
        self.assertEqual(sorted(m.info["missing"]), ["26000_r01_c00", "26000_r01_c01"])
        a = read_raw(m.tiles[0])
        self.assertTrue((a[:1000] > 0).all() and not a[1000:].any())
        self.assertIn("26000_r00_c00", m.info["notes"][-1])

        d = self.copy(lambda doc, d: doc.update(schema="something else"))       # 3D Tiles uses this file name too
        self.assertEqual(discover(d)[0], [])
        with open(os.path.join(d, "tileset.json"), "w") as fh:
            fh.write('{"schema": "pytile.tileset.v1", "tiles": [')
        self.assertEqual(len(discover(d)[0]), 1)
        with self.assertRaisesRegex(ValueError, "damaged or incomplete"):
            read(d)

    def test_torn_lines(self):
        tiles = {t.label: t for t in read(self.folder).tiles}
        (p, q), = torn_lines(read_raw(tiles["r0-c0"]))
        self.assertEqual(p, 0)
        self.assertTrue(TEAR[-1][1] < q <= TEAR[-1][1] + 10, q)
        a = read_raw(tiles["r0-c1"])
        self.assertEqual(len(torn_lines(a)), 0)
        a = a.copy()
        a[1500:] = np.roll(a[1500:], 25, 1)                             # one jump halfway: both parts are long enough to keep
        (p, q), = torn_lines(a)
        self.assertTrue(1480 < p < 1500 < q < 1520)

    def test_end_to_end(self):
        out = os.path.join(self.tmp.name, "out")
        with contextlib.redirect_stdout(io.StringIO()):
            main([self.folder, "-o", out, "--format", "tiff"])
        with open(os.path.join(out, "26000", "solution.json"), encoding="utf-8") as fh:
            s = json.load(fh)
        print("\npyFIB as rendered", s["rendered"], "its own stitch", s["vendor"]["median"])
        self.assertGreater(s["rendered"]["n"], 10)
        self.assertLess(s["rendered"]["max"], 1.0)                      # two tiles drift apart by 40 px near their first lines
        self.assertLess(s["rendered"]["median"], 0.2 * s["vendor"]["median"])
        # torn lines are back in place, also left of where the neighbor begins
        self.assertEqual(list(s["repairs"]), ["26000_r00_c00"])
        self.assertEqual(sum("jumped during the scan of r0-c0" in f and "repaired" in f for f in s["flags"]), 1)
        im = tifffile.imread(os.path.join(out, "26000", "26000.ome.tif"))
        self.assertEqual(len(torn_lines(im[:600, 2450:3000])), 0)
        self.assertEqual(len(torn_lines(im[:600, 200:2000])), 0)


if __name__ == "__main__":
    unittest.main()
