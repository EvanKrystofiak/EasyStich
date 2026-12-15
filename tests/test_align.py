"""Run with: python -m unittest discover -s tests"""
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from emstitch.align import align, summarize
from emstitch.cache import TileCache
from emstitch.readers import read
from emstitch.solve import Basis, reject_gross, solve
from synth import make_region


def true_errors(mosaic, sol, truth, shared_warp):
    """Solved minus true position on a grid in every tile.

    One affine over the mosaic is always removed. With ``shared_warp`` a smooth displacement
    depending only on mosaic y is removed too: applying it to every tile leaves all seams
    closed, so no seam-based method can see it.
    """
    P, Q = [], []
    w, h = mosaic.tiles[0].width, mosaic.tiles[0].height
    g = np.stack(np.meshgrid(np.linspace(100, w - 100, 7), np.linspace(50, h - 50, 30)), -1).reshape(-1, 2)
    for i, t in enumerate(mosaic.tiles):
        P.append(sol.to_mosaic(i, g))
        Q.append(truth[t.name](g))
    P, Q = np.concatenate(P), np.concatenate(Q)
    u = (Q - Q.min(0)) / np.ptp(Q, axis=0)
    cols = [np.ones(len(u)), u[:, 0], u[:, 1]]
    if shared_warp:
        b = Basis(np.linspace(0, 1, 26)[1:-1])(u[:, 1])
        cols += list(b.T) + list((b * u[:, :1]).T)
    A = np.stack(cols, 1)
    e = (P - Q) - A @ np.linalg.lstsq(A, P - Q, rcond=None)[0]
    return np.hypot(*e.T)


class TestAlign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        folder = os.path.join(cls.tmp.name, "RegionS")
        cls.truth = make_region(folder)
        cls.mosaic = read(folder)
        cls.cache = TileCache(cls.mosaic, os.path.join(cls.tmp.name, "cache"))
        cls.seams, cls.sol, cls.comps = align(cls.cache, log=lambda s: None)

    @classmethod
    def tearDownClass(cls):
        cls.cache._raw.clear()
        try:
            cls.tmp.cleanup()
        except OSError:
            pass                          # Windows keeps memory-mapped files open until exit

    def test_matches_are_true(self):
        for s in self.seams:
            if not s.ok:
                continue
            a, b = (self.mosaic.tiles[i].name for i in (s.a, s.b))
            e = np.hypot(*(self.truth[a](s.pa) - self.truth[b](s.pb)).T)
            self.assertLess(np.median(e), 0.5, (a, b))
            self.assertLess(np.percentile(e, 95), 2.0, (a, b))

    def test_seams_close(self):
        self.assertEqual(len(self.comps), 1)
        e = summarize([np.hypot(*self.sol.residuals(s).T) for s in self.seams if s.ok])
        print("\nseam error", e)
        self.assertLess(e["p95"], 1.0)

    def test_recovers_truth(self):
        r = {}
        for nm, drift in (("drift", True), ("rigid", False)):
            sol = solve(self.mosaic, self.seams, drift=drift)
            for warp in (False, True):
                e = true_errors(self.mosaic, sol, self.truth, warp)
                r[nm, warp] = np.median(e)
                print(f"\n{nm} model vs truth, shared warp {'removed' if warp else 'kept'}: "
                      f"median {np.median(e):.2f} p95 {np.percentile(e, 95):.2f} px", end="")
        self.assertLess(r["drift", True], 0.7)
        self.assertLess(r["drift", True], 0.35 * r["rigid", True])
        self.assertLess(r["drift", False], 1.1 * r["rigid", False])

    def test_first_scan_lines(self):
        """Left/right neighbours agree from the first lines on, where drift is fastest."""
        worst = []
        for s in self.seams:
            a, b = (self.mosaic.tiles[i] for i in (s.a, s.b))
            if not s.ok or a.row != b.row:
                continue
            y = s.pb[:, 1].min() - 60 + np.arange(0, 200, 20)
            pb = np.c_[np.full(len(y), np.median(s.pb[:, 0])), y]
            w, pa = self.truth[b.name](pb), pb + np.median(s.pa - s.pb, 0)
            for _ in range(10):
                pa = pa + w - self.truth[a.name](pa)
            worst.append(np.hypot(*(self.sol.to_mosaic(s.a, pa) - self.sol.to_mosaic(s.b, pb)).T).max())
        print("\nworst error in the first 200 lines of each left/right seam:", np.round(worst, 2))
        self.assertLess(np.median(worst), 1.0)
        self.assertLess(max(worst), 3.0)

    def test_inverse(self):
        p = np.random.default_rng(0).uniform(0, 2999, (500, 2))
        for i in range(len(self.mosaic.tiles)):
            self.assertLess(np.abs(self.sol.to_tile(i, self.sol.to_mosaic(i, p)) - p).max(), 1e-3)

    def test_scale_does_not_collapse(self):
        p = np.array([[0.0, 0.0], [2999.0, 2999.0]])
        s = np.mean([np.diff(self.sol.to_mosaic(i, p), axis=0)[0] / 2999 for i in range(len(self.mosaic.tiles))], 0)
        np.testing.assert_allclose(s, 1, atol=2e-3)

    def test_false_seam_is_rejected(self):
        bad = [type(s)(s.a, s.b, s.pa.copy(), s.pb, s.score, s.stats, s.status) for s in self.seams]
        k = max((i for i, s in enumerate(bad) if s.ok), key=lambda i: len(bad[i].pa))
        bad[k].pa += [150, -90]
        reject_gross(self.mosaic, bad)
        self.assertEqual([i for i, s in enumerate(bad) if s.status == "rejected"], [k])


if __name__ == "__main__":
    unittest.main()
