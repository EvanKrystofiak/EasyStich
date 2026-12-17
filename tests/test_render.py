import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import tifffile
import zarr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from emstitch.__main__ import main
from synth import make_region


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        make_region(os.path.join(cls.tmp.name, "RegionE"), rows=2, cols=3, seed=3, exposure=2500)
        with contextlib.redirect_stdout(io.StringIO()):
            main([os.path.join(cls.tmp.name, "RegionE"), "-o", os.path.join(cls.tmp.name, "out")])
        cls.out = os.path.join(cls.tmp.name, "out", "RegionE")
        with open(os.path.join(cls.out, "solution.json")) as fh:
            cls.sol = json.load(fh)
        cls.im = zarr.open(zarr.DirectoryStore(os.path.join(cls.out, "RegionE.ome.zarr"), dimension_separator="/"), mode="r")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rendered_pixels_line_up(self):
        print("\nas rendered:", self.sol["rendered"])
        self.assertGreater(self.sol["rendered"]["n"], 10)
        self.assertLess(self.sol["rendered"]["p95"], 1.0)

    def test_exposure_step_found(self):
        self.assertAlmostEqual(self.sol["intensity"]["first_exposure"], 2500, delta=500)
        self.assertLess(self.sol["intensity"]["seam_step_after"], 0.2 * self.sol["intensity"]["seam_step_before"])

    def test_tiff_equals_zarr(self):
        a = self.im["0"][:]
        with tifffile.TiffFile(os.path.join(self.out, "RegionE.ome.tif")) as t:
            self.assertEqual(len(t.series[0].levels), len(self.im.attrs["multiscales"][0]["datasets"]))
            np.testing.assert_array_equal(t.asarray(), a)
            np.testing.assert_array_equal(t.series[0].levels[1].asarray(), self.im["1"][:])

    def test_inverted(self):
        out = os.path.join(self.tmp.name, "inverted")
        with contextlib.redirect_stdout(io.StringIO()):
            main([os.path.join(self.tmp.name, "RegionE"), "-o", out, "--format", "tiff", "--invert"])
        a = self.im["0"][:].astype(int)
        b = tifffile.imread(os.path.join(out, "RegionE", "RegionE.ome.tif")).astype(int)
        with open(os.path.join(out, "RegionE", "solution.json")) as fh:
            s = json.load(fh)
        self.assertEqual(s["inverted"], a[a > 0].min() + a.max())
        self.assertIsNone(self.sol["inverted"])
        np.testing.assert_array_equal(b, np.where(a > 0, s["inverted"] - a, 0))
        self.assertEqual((b[a > 0].min(), b.max()), (a[a > 0].min(), a.max()))
        self.assertEqual(s["rendered"], self.sol["rendered"])           # measured on the same pixels

    def test_no_holes_and_no_dark_edges(self):
        import cv2
        a = self.im["0"][:]
        m = (a > 0).astype(np.uint8)
        holes = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8)) - m
        self.assertLess(holes[40:-40, 40:-40].mean(), 2e-4)
        rim = (m - cv2.erode(m, np.ones((5, 5), np.uint8))) > 0
        self.assertAlmostEqual(np.median(a[rim]) / np.median(a[m > 0]), 1, delta=0.1)

    def test_cache_removed_outputs_present(self):
        self.assertEqual({"RegionE.ome.zarr", "RegionE.ome.tif", "report.html", "seams.csv", "solution.json", "qc.json", "preview.png"},
                         set(os.listdir(self.out)))


if __name__ == "__main__":
    unittest.main()
