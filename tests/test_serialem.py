"""SerialEM montages end to end, against a known truth."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import zarr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from emstitch import intensity, mrc
from emstitch.__main__ import main
from emstitch.align import align
from emstitch.cache import TileCache, read_raw
from emstitch.readers import discover, read
from emstitch.match import Seam
from emstitch.model import Mosaic, Tile
from emstitch.solve import reject_gross, solve
from synth_tem import make_montage


class TestSerialEM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.path = os.path.join(cls.tmp.name, "mont.mrc")
        cls.truth = make_montage(cls.path)
        cls.mos = read(cls.path + ".mdoc")
        cls.cache = TileCache(cls.mos, os.path.join(cls.tmp.name, "cache"))
        cls.seams, cls.sol, cls.comps = align(cls.cache, log=lambda s: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reader(self):
        m = self.mos
        self.assertEqual(discover(self.tmp.name)[0], [self.path + ".mdoc"])
        self.assertEqual((m.name, len(m.tiles), m.pixel_size_nm, m.scanned), ("mont", 12, 2.0, False))
        self.assertEqual(m.info["microscope"], "Test Scope")
        self.assertEqual(m.tiles[-1].meta["stage"], [3.0, 2.0], "the montage summary is not a tile")
        self.assertEqual(m.tiles[0].nominal, (0.0, 1660.0), "piece 0 is at the bottom left")
        a = read_raw(m.tiles[3])
        raw = np.fromfile(self.path, "<i2", offset=1024 + 3 * 2 * 1200 * 1000, count=1200 * 1000).reshape(1000, 1200)
        self.assertGreaterEqual(a.min(), 1)
        np.testing.assert_array_equal(a[-1].astype(int) - int(m.tiles[3].lift), raw[0])

    def test_positions(self):
        on = [i for i in range(12) if i not in self.lone()]
        self.assertTrue(set(self.lone()) <= {0, 1, 2}, "only tiles on the grid bar may stay untied")
        g = np.stack(np.meshgrid(np.linspace(30, 1170, 9), np.linspace(30, 970, 9)), -1).reshape(-1, 2)
        a = np.concatenate([self.sol.to_mosaic(i, g) for i in on])
        b = np.concatenate([self.truth[self.mos.tiles[i].section](g) for i in on])
        plain = solve(self.mos, self.seams, drift=False)
        shift_only = np.concatenate([plain.to_mosaic(i, g) for i in on])

        def off(a):
            """Distance from the truth once overall scale, shear and slow bending, which no join can show, are fitted."""
            c = (a - a.mean(0)) / 1500
            B = np.c_[np.ones(len(c)), c, c[:, 0] ** 2, c[:, 0] * c[:, 1], c[:, 1] ** 2]
            return np.hypot(*(b - B @ np.linalg.lstsq(B, b, rcond=None)[0]).T)

        e, e0 = off(a), off(shift_only)
        print(f"\nTEM positions vs truth: median {np.median(e):.2f} p95 {np.percentile(e, 95):.2f} px; shifts only {np.median(e0):.2f} / {np.percentile(e0, 95):.2f}")
        # With 9 tiles the shared lens term is only roughly determined, so the interior of a tile is good to
        # 1 to 2 px while the joins themselves close to a fraction of a pixel (checked below).
        self.assertLess(np.median(e), 0.75 * np.median(e0))
        self.assertLess(np.median(e), 2.0)
        r = np.concatenate([np.hypot(*self.sol.residuals(s).T) for s in self.seams if s.ok])
        self.assertLess(np.median(r), 0.3)

    def lone(self):
        return [i for c in self.comps[1:] for i in c]

    def test_inverse(self):
        g = np.stack(np.meshgrid(np.linspace(0, 1199, 7), np.linspace(0, 999, 7)), -1)
        for i in range(12):
            self.assertLess(np.abs(self.sol.to_tile(i, self.sol.to_mosaic(i, g)) - g).max(), 0.01)

    def test_large_brightness_jumps_removed(self):
        q = intensity.fit(self.cache, self.seams, self.sol)
        print(f"\nTEM brightness step {q.before:.0f} -> {q.after:.0f} counts, gains {q.gain.min():.2f} to {q.gain.max():.2f}")
        self.assertGreater(q.before, 500)
        self.assertLess(q.after, 0.03 * 6000)

    def test_end_to_end(self):
        out = os.path.join(self.tmp.name, "out")
        with contextlib.redirect_stdout(io.StringIO()):
            main([self.path + ".mdoc", "-o", out])
        with open(os.path.join(out, "mont", "qc.json")) as fh:
            q = json.load(fh)
        print("\nTEM as rendered", q["rendered"])
        self.assertGreater(q["rendered"]["n"], 10)
        self.assertLess(q["rendered"]["median"], 0.5)
        self.assertEqual(len(q["camera"]["warp"]), 12)
        z = zarr.open(zarr.DirectoryStore(os.path.join(out, "mont", "mont.ome.zarr"), dimension_separator="/"), mode="r")["0"][:]
        h, w = z.shape
        self.assertGreater((z[150:h - 150, 150:w - 150] > 0).mean(), 0.999, "no holes between tiles")

    def test_broken_files(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            p = os.path.join(self.tmp.name, "cut", "a.mrc")
            os.makedirs(os.path.dirname(p))
            with open(self.path, "rb") as fh, open(p, "wb") as o:
                o.write(fh.read(100000))
            mrc.header(p)


def made_up_joins(nx, ny, size, overlap, seed=0, noise=0.2):
    """A grid of rotated and stretched camera tiles and the matches they would give, without images."""
    rng = np.random.default_rng(seed)
    W, H = size
    tiles, pos = [], []
    for c in range(nx):
        for r in range(ny):
            o = np.array([c * (W - overlap), r * (H - overlap)], float)
            tiles.append(Tile(name=f"t{len(tiles)}", path="", width=W, height=H, order=len(tiles), nominal=tuple(o), row=r + 1, col=c + 1))
            A, land = rng.normal(0, 0.006, (2, 2)), rng.normal(0, 60, 2)
            pos.append((o + land, np.eye(2) + A))
    mos = Mosaic(name="m", source="serialem", pixel_size_nm=1.0, tiles=tiles, scanned=False, fill_value=None, info={})
    seams = []
    for a, b in mos.pairs():
        pb = np.stack(np.meshgrid(np.arange(100, W - 50, 150.0), np.arange(100, H - 50, 150.0)), -1).reshape(-1, 2)
        world = pos[b][0] + (pb - [W / 2, H / 2]) @ pos[b][1].T
        pa = (world - pos[a][0]) @ np.linalg.inv(pos[a][1]).T + [W / 2, H / 2]
        g = ((pa > 60) & (pa < [W - 60, H - 60])).all(1)
        if g.sum() >= 4:
            n = int(g.sum())
            st = np.full((n, 6), 5000.0)
            seams.append(Seam(a, b, pa[g] + rng.normal(0, noise, (n, 2)), pb[g], np.ones(n), st, "matched"))
    return mos, seams


class TestWideTiles(unittest.TestCase):
    def test_only_the_false_join_is_rejected(self):
        mos, seams = made_up_joins(4, 8, (4800, 2900), 550)
        bad = next(s for s in seams if abs(s.a - s.b) == 1 and s.a == 9)
        bad.pa = bad.pa + [70.0, -45.0]
        reject_gross(mos, seams)
        self.assertEqual([s for s in seams if s.status == "rejected"], [bad])

    def test_softer_frame_edge_does_not_add_up(self):
        """Every tile is 8 % softer at its top: no tile is out of focus. One really is."""
        mos, seams = made_up_joins(4, 14, (4800, 2900), 550)
        real = np.ones(len(mos.tiles))
        real[20] = 0.6
        for s in seams:
            for k, i, p in ((4, s.a, s.pa), (5, s.b, s.pb)):
                s.stats[:, k] = 100 * real[i] * np.exp(0.08 * (p[:, 1] / 2900 - 0.5))
        d = intensity.relative_detail(seams, len(mos.tiles), mos.tiles)
        self.assertEqual(np.flatnonzero(d < 0.7).tolist(), [20])
        self.assertLess(np.ptp(np.delete(d, 20)), 0.1)


if __name__ == "__main__":
    unittest.main()
