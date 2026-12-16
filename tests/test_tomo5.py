"""Tomo5 search maps end to end, against a known truth, with plenty of electrons (Krios) and with few (Glacios)."""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from emstitch.__main__ import main
from emstitch.align import align
from emstitch.cache import TileCache, read_raw
from emstitch.readers import discover, read
from synth_tomo5 import make_search_map


class TestTomo5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = os.path.join(cls.tmp.name, "SearchMaps")
        cls.truth = {n: make_search_map(os.path.join(cls.root, n), dose=d, per_electron=p, seed=s)
                     for n, d, p, s in (("SearchMap_1", 20.0, 30.0, 1), ("SearchMap_2", 0.6, 300.0, 2))}
        make_search_map(os.path.join(cls.root, "SearchMap_3"), rows=1, cols=1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def folder(self, n):
        return os.path.join(self.root, f"SearchMap_{n}")

    def test_reader(self):
        self.assertEqual(discover(self.tmp.name)[0], [os.path.join(self.folder(n), "SearchMap.dm") for n in (1, 2)],
                         "a map of one tile has nothing to stitch")
        m = read(self.folder(1))
        self.assertEqual((m.name, m.source, len(m.tiles), m.scanned, m.smooth), ("SearchMap_1", "tomo5", 6, False, 0))
        self.assertAlmostEqual(m.pixel_size_nm, 4.0)
        self.assertEqual([t.label for t in m.tiles], ["r1-c1", "r1-c2", "r2-c2", "r2-c1", "r3-c1", "r3-c2"])
        self.assertEqual(m.tiles[2].nominal, (1230.0, 1030.0), "positions are scaled up from the shrunken map")
        self.assertEqual((m.info["detector"], m.info["kv"]), ("Test Camera", 300))
        self.assertGreater(read(self.folder(2)).smooth, 2)
        for p in (os.path.join(self.folder(1), "SearchMap.dm"), m.tiles[0].path):
            self.assertEqual(read(p).name, "SearchMap_1")

    def test_pixels(self):
        t = read(self.folder(1)).tiles[3]
        raw = np.fromfile(t.path, "<u2", offset=1024 + 4096).reshape(1200, 1400)
        self.assertGreater(t.scale, 1)
        np.testing.assert_array_equal(read_raw(t), np.maximum(raw * int(t.scale), 1), "top row first, 0 kept for 'not imaged'")

    def error(self, n):
        """Distance of every tile from the truth, px, once the shift, turn and scale of the whole map are fitted."""
        m = read(self.folder(n))
        seams, sol, comps = align(TileCache(m, os.path.join(self.tmp.name, f"cache{n}")), log=lambda s: None)
        self.assertEqual(len(comps), 1, "all tiles tied")
        side = [s for s in seams if (m.tiles[s.a].row == m.tiles[s.b].row) != (m.tiles[s.a].col == m.tiles[s.b].col)]
        self.assertGreaterEqual(sum(s.ok for s in side), 6)
        g = np.stack(np.meshgrid(np.linspace(30, 1370, 9), np.linspace(30, 1170, 9)), -1).reshape(-1, 2)
        a = np.concatenate([sol.to_mosaic(i, g) for i in range(6)])
        b = np.concatenate([self.truth[m.name][t.name](g) for t in m.tiles])
        B = np.c_[np.ones(len(a)), (a - a.mean(0)) / 1000]
        e = np.hypot(*(b - B @ np.linalg.lstsq(B, b, rcond=None)[0]).T)
        gap = np.concatenate([np.hypot(*(self.truth[m.name][m.tiles[s.a].name](s.pa) - self.truth[m.name][m.tiles[s.b].name](s.pb)).T) for s in seams if s.ok])
        print(f"\nTomo5 {m.name}: positions median {np.median(e):.2f} p95 {np.percentile(e, 95):.2f} px, matches median {np.median(gap):.2f} max {gap.max():.2f} px")
        return e, gap

    def test_many_electrons(self):
        e, gap = self.error(1)
        self.assertLess(np.median(gap), 0.3)
        self.assertLess(np.median(e), 2.0)

    def test_few_electrons(self):
        e, gap = self.error(2)
        self.assertLess(np.median(gap), 1.5)
        self.assertLess(gap.max(), 8, "no false match")
        self.assertLess(np.median(e), 3.0)

    def test_end_to_end(self):
        out = os.path.join(self.tmp.name, "out")
        with contextlib.redirect_stdout(io.StringIO()):
            main([self.folder(2), "-o", out])
        with open(os.path.join(out, "SearchMap_2", "qc.json")) as fh:
            q = json.load(fh)
        print("\nTomo5 few electrons, as rendered", q["rendered"])
        self.assertGreater(q["rendered"]["n"], 5)
        self.assertLess(q["rendered"]["median"], 2)

    def test_unfinished_copy(self):
        p = os.path.join(self.tmp.name, "SearchMap_9")
        shutil.copytree(self.folder(1), p)
        names = [t.name for t in read(p).tiles]
        os.remove(os.path.join(p, names[0] + ".mrc"))
        with open(os.path.join(p, names[5] + ".mrc"), "r+b") as fh:
            fh.truncate(100000)
        m = read(p)
        self.assertEqual((len(m.tiles), m.info["missing"]), (4, [names[0], names[5]]))
        self.assertEqual([t.label for t in m.tiles], ["r1-c2", "r2-c2", "r2-c1", "r3-c1"])
        for n in names[1:5]:
            os.remove(os.path.join(p, n + ".mrc"))
        with self.assertRaisesRegex(ValueError, "Only 0 of the 6"):
            read(p)


if __name__ == "__main__":
    unittest.main()
