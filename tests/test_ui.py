"""The EasyStitch server: opening folders, stitching, cancelling, serving images, and refusing strangers."""
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np
import zarr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import synth
from emstitch.ui.images import Pyramid
from emstitch.ui.server import App, serve


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = cls.tmp.name
        synth.make_region(os.path.join(cls.root, "data", "RegionE"), rows=2, cols=2, seed=3)
        cls.app = App(os.path.join(cls.root, "config", "settings.json"))
        cls.app.settings["output"] = os.path.join(cls.root, "out")
        cls.server = serve(cls.app, 0)
        cls.port = cls.server.server_port
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def ask(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"X-EasyStitch": "1"} if method == "POST" else {}
        h.update(headers or {})
        c.request(method, path, None if body is None else json.dumps(body), h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data) if r.getheader("Content-Type") == "application/json" else data

    def wait(self, mosaic, *states):
        for _ in range(1200):
            j = next(j for j in self.ask("GET", "/api/state")[1]["jobs"] if j["mosaic"] == mosaic)
            if j["state"] in states:
                return j
            self.assertIn(j["state"], ("waiting", "running"), j["log"])
            time.sleep(0.1)
        self.fail("timed out")

    def test_1_refuses_strangers(self):
        self.assertEqual(self.ask("GET", "/api/state", headers={"Host": "example.com"})[0], 403)
        self.assertEqual(self.ask("GET", "/api/state", headers={"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.ask("POST", "/api/cancel", {}, {"X-EasyStitch": "0"})[0], 403)
        for p in ("/../server.py", "/..%5cserver.py", "//server.py", "/C:/Windows/win.ini"):
            self.assertEqual(self.ask("GET", p)[0], 404, p)

    def test_2_open_and_mistakes(self):
        self.assertEqual(self.ask("POST", "/api/open", {"folder": os.path.join(self.root, "nowhere")})[0], 400)
        code, s = self.ask("POST", "/api/open", {"folder": os.path.join(self.root, "data")})
        self.assertEqual((code, len(s["mosaics"]), s["mosaics"][0]["done"]), (200, 1, False))
        i = s["mosaics"][0]["id"]
        self.assertEqual(self.ask("GET", "/api/image?id=" + i)[0], 400)           # nothing stitched yet
        for bad in (dict(ids=[], output=self.root), dict(ids=[i], output="relative"), dict(ids=[i], output=os.path.join(self.root, "data")),
                    dict(ids=[i], output=self.root, options=dict(feather=0)), dict(ids=[i], output=self.root, options=dict(format="exe"))):
            code, r = self.ask("POST", "/api/stitch", bad)
            self.assertEqual(code, 400, bad)
            self.assertTrue(r["error"])

    def test_3_cancel_then_stitch(self):
        _, s = self.ask("POST", "/api/open", {"folder": os.path.join(self.root, "data")})
        i, name, out = s["mosaics"][0]["id"], s["mosaics"][0]["name"], os.path.join(self.root, "out")
        go = dict(ids=[i], output=out)
        self.assertEqual(self.ask("POST", "/api/stitch", go)[0], 200)
        j = self.wait(i, "running")
        self.ask("POST", "/api/cancel", {"job": j["id"]})
        self.wait(i, "cancelled")
        for _ in range(100):
            if not os.path.exists(os.path.join(out, name)):
                break
            time.sleep(0.1)
        self.assertFalse(os.path.exists(os.path.join(out, name)), "a cancelled job leaves nothing behind")

        self.ask("POST", "/api/stitch", dict(go, options=dict(invert=True)))
        j = self.wait(i, "done")
        self.assertEqual(j["percent"], 100)
        _, d = self.ask("GET", "/api/mosaic?id=" + i)
        q = d["qc"]
        self.assertEqual(len(q["tiles"]), s["mosaics"][0]["tiles"])
        self.assertLess(q["rendered"]["median"], 0.5)
        self.assertGreater(q["inverted"], 0)
        h, w = q["shape"]
        for m in q["seams"]:
            if m.get("line"):
                self.assertTrue(0 <= m["at"][0] <= w and 0 <= m["at"][1] <= h)
        self.assertEqual(self.ask("GET", "/report?id=" + i)[0], 200)

        # the viewer shows the same pixels from either file
        _, im = self.ask("GET", "/api/image?id=" + i)
        base = os.path.join(out, name, name)
        a, b = Pyramid(base + ".ome.zarr"), Pyramid(base + ".ome.tif")
        self.assertEqual([tuple(x) for x in a.shapes], [tuple(x) for x in b.shapes])
        z = zarr.open(zarr.DirectoryStore(base + ".ome.zarr", dimension_separator="/"), mode="r")["0"]
        for x in range(-(-z.shape[1] // 1024)):
            np.testing.assert_array_equal(a.read(0, x, 0), z[:1024, x * 1024:(x + 1) * 1024])
            np.testing.assert_array_equal(a.read(0, x, 0), b.read(0, x, 0))
        tile = f"/api/tile?id={i}&k=0&x=0&y=0&lo={im['lo']}&hi={im['hi']}&v="
        code, jpg = self.ask("GET", tile + im["stamp"])
        self.assertEqual((code, cv2.imdecode(np.frombuffer(jpg, np.uint8), 0).shape), (200, a.read(0, 0, 0).shape))
        self.assertEqual(self.ask("GET", tile + "old")[0], 404)


if __name__ == "__main__":
    unittest.main()
