import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from emstitch.intensity import Intensity


class TestCorrect(unittest.TestCase):
    def test_saturated_stays_and_order_is_kept(self):
        g = np.linspace(1, 65534, 5000)
        for off in (-6000.0, -2800.0, 0.0, 2500.0):
            i = Intensity(np.array([off]), np.array([-1500.0]), first=3000, second=900, slope=0.05, ref=38000)
            for n in (0, 1, 2):
                for u in (-0.5, 0.5):
                    c = i.correct(0, g, u, np.float64(n))
                    self.assertAlmostEqual(c[-1], 65534, places=3)
                    self.assertGreater(np.diff(c).min(), 0, (off, n, u))


if __name__ == "__main__":
    unittest.main()
