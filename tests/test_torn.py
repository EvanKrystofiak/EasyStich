import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from emstitch.torn import _Neighbor, repair, torn_lines
from synth import texture

H, W, X = 1600, 1800, 1200          # tile size; the neighbor starts X px further right


def recorded(world, x0, dx, dy, rng):
    """A tile whose line y shows row y + dy[y] of the world, displaced sideways by dx[y]."""
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    im = cv2.remap(world, np.float32(xs + 100 + x0 + dx[:, None]), np.float32(ys + 100 + dy[:, None]), cv2.INTER_CUBIC)
    return np.clip(32000 + 5000 * (im + 0.3 * rng.standard_normal(im.shape)), 1, 65535).astype(np.uint16)


class TestTorn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(1)
        cls.world = texture(H + 200, W + X + 200, cls.rng)
        zero = np.zeros(H)
        cls.whole = recorded(cls.world, 0, zero, zero, cls.rng)
        cls.side = recorded(cls.world, X, zero, zero, cls.rng)
        cls.y = np.arange(H, dtype=float)

    def tear(self, dx, dy):
        a = recorded(self.world, 0, dx, dy, self.rng)
        torn = torn_lines(a)
        self.assertGreater(len(torn), 0)
        return a, torn

    def misplaced(self, out, info, lines):
        """Largest displacement against the undamaged tile, left of where the neighbor begins; blank rows are skipped."""
        blank = np.zeros(H, bool)
        for p, q in info["blank"]:
            blank[p:q] = True
        e = []
        for y in lines:
            if blank[y]:
                continue
            t = cv2.GaussianBlur(out[y:y + 1, 200:900].astype(np.float32), (0, 0), 1)
            y0 = max(0, y - 40)
            r = cv2.matchTemplate(cv2.GaussianBlur(self.whole[y0:y + 41, 140:960].astype(np.float32), (0, 0), 1), t, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, v) = cv2.minMaxLoc(r)
            self.assertGreater(score, 0.6, y)
            e.append(np.hypot(x - 60, y0 + v - y))
        self.assertGreater(len(e), 0.5 * len(lines))
        return max(e)

    def test_first_lines(self):
        """Two jumps at the start: what lies before the gap is dropped, the rest is in place."""
        y = self.y
        a, torn = self.tear(np.where(y < 14, 40, np.where(y < 45, 12 * np.exp(-(y - 14) / 7), 0)), np.where(y < 14, -40.0, np.where(y < 45, -18, 0)))
        out, info = repair(a, [_Neighbor(self.side, (X, 0), W)], torn)
        (p, q), = info["blank"]
        self.assertEqual(p, 0)
        self.assertTrue(40 <= q <= 50, q)
        self.assertLessEqual(self.misplaced(out, info, range(q, 100)), 1)
        np.testing.assert_array_equal(out[200:], a[200:])

    def test_lasting_jump(self):
        """The part after the jump stays displaced, so the smaller side is moved as a whole."""
        for at in (500, 1100):
            y = self.y
            a, torn = self.tear(np.where(y < at, 0, 22.0), np.where(y < at, 0, 9.0))
            out, info = repair(a, [_Neighbor(self.side, (X, 0), W)], torn)
            sign = 1 if at > H / 2 else -1
            self.assertEqual((info["step"][0], info["step"][1]), (22, 9))
            self.assertIn(sum(q - p for p, q in info["blank"] if p > 20 and q < H - 20), range(8, 13))
            # one side is in its place already, the other has been moved to fit it
            move = (0, 0) if sign > 0 else (22, 9)
            t = out[at + 300, 300:900].astype(np.float32)[None]
            r = cv2.matchTemplate(self.whole[at + 260:at + 341, 260:960].astype(np.float32), t, cv2.TM_CCOEFF_NORMED)
            self.assertEqual(tuple(np.subtract(cv2.minMaxLoc(r)[3], 40)), move)
            t = out[at - 300, 300:900].astype(np.float32)[None]
            r = cv2.matchTemplate(self.whole[at - 340:at - 259, 260:960].astype(np.float32), t, cv2.TM_CCOEFF_NORMED)
            self.assertEqual(tuple(np.subtract(cv2.minMaxLoc(r)[3], 40)), move)

    def test_jump_that_settles(self):
        y = self.y
        e = np.where(y < 700, 0, np.exp(-np.maximum(y - 700, 0) / 30))
        a, torn = self.tear(-30 * e, -16 * e)
        out, info = repair(a, [_Neighbor(self.side, (X, 0), W)], torn)
        self.assertEqual(sum(q - p for p, q in info["blank"] if 20 < p < H - 20), 0)       # that tissue was recorded twice
        self.assertLess(self.misplaced(out, info, range(600, 1000, 3)), 6.5)               # the rest is slow drift

    def test_refuses(self):
        y = self.y
        a, torn = self.tear(np.where(y < 500, 0, 22.0), np.where(y < 500, 0, 9.0))
        good = _Neighbor(self.side, (X, 0), W)
        flat = _Neighbor(np.clip(self.rng.normal(30000, 500, (H, W)), 1, 65535).astype(np.uint16), (X, 0), W)
        other = _Neighbor(self.whole, (X, 0), W)
        for n in (flat, other):
            out, why = repair(a, [n], torn)
            self.assertIsNone(out)
            self.assertIn("no clear match", why)
        self.assertIsNotNone(repair(a, [flat, good], torn)[0])                              # one good neighbor is enough
        # a second neighbor that was displaced itself, elsewhere in the world: both match, but they disagree
        moved = recorded(self.world, X, np.where(y < 500, 0, -15.0), np.zeros(H), self.rng)
        out, why = repair(a, [good, _Neighbor(moved, (X, 0), W)], torn)
        self.assertIsNone(out)
        self.assertIn("disagree", why)


if __name__ == "__main__":
    unittest.main()
