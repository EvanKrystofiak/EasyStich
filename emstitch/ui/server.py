"""Local web server behind the EasyStitch window. Listens on this computer only (127.0.0.1)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import string
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .. import __version__
from ..readers import READERS, discover, read
from .images import Pyramids
from .jobs import ROOT, Queue

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
CONFIG = os.path.join(ROOT, "config", "settings.json")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg"}
DEFAULTS = dict(folder=None, output=os.path.join(os.path.dirname(ROOT), "output"),
                options=dict(format="both", intensity=True, invert=False, feather=32, workers=4, projection="auto", channel=1))
IDLE_SECONDS = 300
# Bytes written per byte of raw tile data, from the first two Atlas regions.
SIZE = dict(zarr=0.65, tiff=0.65, work=0.40)


class UserError(Exception):
    """A problem to show to the person as it is."""


def clean_options(o):
    o = dict(DEFAULTS["options"], **(o or {}))
    try:
        out = dict(format=o["format"], intensity=bool(o["intensity"]), invert=bool(o["invert"]), feather=float(o["feather"]), workers=int(o["workers"]),
                   projection=o["projection"], channel=int(o["channel"]))
    except (TypeError, ValueError):
        raise UserError("Blend width, threads and channel must be numbers.")
    if out["format"] not in ("both", "zarr", "tiff"):
        raise UserError("Unknown file type.")
    if out["projection"] not in ("auto", "focus", "max") or not 1 <= out["channel"] <= 99:
        raise UserError("Unknown projection or channel.")
    if not 1 <= out["feather"] <= 400:
        raise UserError("Blend width must be between 1 and 400 px.")
    if not 1 <= out["workers"] <= (os.cpu_count() or 4):
        raise UserError(f"Threads must be between 1 and {os.cpu_count() or 4}.")
    return out


class App:
    def __init__(self, config=CONFIG):
        self.config, self.lock = config, threading.RLock()
        self.settings = json.loads(json.dumps(DEFAULTS))
        try:
            with open(config, encoding="utf-8") as fh:
                saved = json.load(fh)
            self.settings.update({k: saved[k] for k in DEFAULTS if k in saved})
            self.settings["options"] = clean_options(self.settings["options"])
        except (OSError, ValueError, UserError):
            pass
        self.queue, self.pyramids = Queue(), Pyramids()
        self.entries, self.cut, self.quiet = {}, False, 0
        if self.settings["folder"] and os.path.isdir(self.settings["folder"]):
            self.scan(self.settings["folder"])

    def save(self):
        os.makedirs(os.path.dirname(self.config), exist_ok=True)
        with open(self.config + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(self.settings, fh, indent=1)
        os.replace(self.config + ".tmp", self.config)

    # ---------------------------------------------------------------- mosaics
    def scan(self, folder):
        paths, cut = discover(folder)
        entries = {}
        for p in paths:
            e = dict(path=p, folder=os.path.dirname(p), mosaic=None, error=None, name=os.path.splitext(os.path.basename(p))[0])
            try:
                e["mosaic"] = read(p)
                e["name"] = e["mosaic"].name
            except Exception as x:
                e["error"] = str(x) or type(x).__name__
            entries[hashlib.sha1(os.path.normcase(p).encode()).hexdigest()[:12]] = e
        with self.lock:
            self.entries, self.cut = entries, cut

    def open(self, body):
        folder = str(body.get("folder") or "").strip().strip('"')
        if os.path.isfile(folder):
            folder = os.path.dirname(folder)
        if not os.path.isabs(folder) or not os.path.isdir(folder):
            raise UserError(f"This folder was not found: {folder}")
        folder = os.path.normpath(folder)
        self.scan(folder)
        with self.lock:
            self.settings["folder"] = folder
            self.save()
        return self.state({})

    def entry(self, q):
        e = self.entries.get(q.get("id"))
        if e is None:
            raise UserError("That mosaic is no longer open.")
        return e

    def out(self, e):
        return os.path.join(self.settings["output"], e["name"])

    def state(self, q):
        items = []
        for i, e in self.entries.items():
            m = e["mosaic"]
            img = self.pyramids.locate(self.out(e), e["name"])
            items.append(dict(id=i, name=e["name"], scanned=m.scanned if m else True, error=e["error"], path=e["path"], tiles=len(m.tiles) if m else 0,
                              missing=len(m.info.get("missing", [])) if m else 0, done=bool(img),
                              stamp=self.pyramids.stamp(img) if img else None,
                              raw=sum(t.width * t.height * 2 for t in m.tiles) if m else 0,
                              slices=m.info.get("slices", 1) if m else 1, channels=m.info.get("channels", 1) if m else 1))
        out = self.settings["output"]
        probe = out
        while probe and not os.path.isdir(probe) and os.path.dirname(probe) != probe:
            probe = os.path.dirname(probe)
        try:
            free = shutil.disk_usage(probe).free
        except OSError:
            free = None
        return dict(version=__version__, folder=self.settings["folder"], output=out, options=self.settings["options"], cut=self.cut,
                    mosaics=items, jobs=self.queue.to_list(), free=free, size=SIZE, cores=os.cpu_count() or 4,
                    formats=[r.NAME for r in READERS])

    def mosaic(self, q):
        e = self.entry(q)
        m, out = e["mosaic"], self.out(e)
        if m is None:
            raise UserError(e["error"])
        r = dict(id=q["id"], name=m.name, source=m.source, path=e["path"], pixel_size_nm=m.pixel_size_nm, info=m.info, scanned=m.scanned,
                 preview=bool(m.preview), output=out, qc=None, image=None,
                 tiles=[dict(label=t.label, nominal=t.nominal, size=[t.width, t.height], order=t.order) for t in m.tiles])
        img = self.pyramids.locate(out, m.name)
        if img:
            r["image"] = dict(file=os.path.basename(img), stamp=self.pyramids.stamp(img))
            try:
                with open(os.path.join(out, "qc.json"), encoding="utf-8") as fh:
                    r["qc"] = json.load(fh)
            except (OSError, ValueError):
                pass
            r["outputs"] = [dict(name=f, bytes=_size(os.path.join(out, f))) for f in
                            (m.name + ".ome.tif", m.name + ".ome.zarr", "preview.png", "report.html", "seams.csv", "solution.json")
                            if os.path.exists(os.path.join(out, f))]
        return r

    def pyramid(self, q):
        e = self.entry(q)
        p, stamp = self.pyramids.get(self.out(e), e["name"])
        if p is None:
            raise UserError("This mosaic has not been stitched yet.")
        return p, stamp

    def image(self, q):
        p, stamp = self.pyramid(q)
        return dict(p.info(), stamp=stamp)

    # ---------------------------------------------------------------- actions
    def browse(self, q):
        path = q.get("path")
        drives = [f"{c}:\\" for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")] if os.name == "nt" else ["/"]
        if not path:
            return dict(path=None, parent=None, drives=drives, folders=[], mosaics=0)
        path = os.path.normpath(path)
        if not os.path.isabs(path) or not os.path.isdir(path):
            raise UserError(f"This folder was not found: {path}")
        dirs, files = [], []
        try:
            with os.scandir(path) as it:
                for d in it:
                    try:
                        (dirs if d.is_dir() else files).append(d.name)
                    except OSError:
                        pass
        except OSError:
            raise UserError("Windows does not allow reading this folder.")
        dirs = sorted((d for d in dirs if not d.startswith(("$", ".")) and d != "System Volume Information"), key=str.lower)
        up = os.path.dirname(path)
        return dict(path=path, parent=up if up != path else None, drives=drives, folders=dirs[:2000],
                    mosaics=sum(len(r.find(path, files)) for r in READERS))

    def stitch(self, body):
        opt = clean_options(body.get("options"))
        out = str(body.get("output") or "").strip().strip('"')
        if not os.path.isabs(out):
            raise UserError("Choose a full path for the results folder, such as E:\\Results.")
        out = os.path.normpath(out)
        picked = [(i, self.entries[i]) for i in body.get("ids", []) if i in self.entries and self.entries[i]["mosaic"]]
        if not picked:
            raise UserError("Choose at least one mosaic to stitch.")
        names = [e["name"] for _, e in picked]
        if len(set(names)) < len(names):
            raise UserError("Two of these mosaics have the same name and would overwrite each other. Stitch them into different folders.")
        for _, e in picked:
            if os.path.normcase(os.path.abspath(os.path.join(out, e["name"]))) == os.path.normcase(os.path.abspath(e["folder"])):
                raise UserError("The results would land in the folder that holds the original tiles. Choose another results folder.")
        try:
            os.makedirs(out, exist_ok=True)
        except OSError:
            raise UserError(f"The results folder could not be made: {out}")
        with self.lock:
            self.settings.update(output=out, options=opt)
            self.save()
        for i, e in picked:
            self.queue.add(i, e["name"], e["path"], out, opt)
        return self.state({})

    def cancel(self, body):
        self.queue.cancel(body.get("job"))
        return self.state({})

    def set_output(self, body):
        out = str(body.get("output") or "").strip().strip('"')
        if not os.path.isabs(out):
            raise UserError("Choose a full path for the results folder, such as E:\\Results.")
        with self.lock:
            self.settings["output"] = os.path.normpath(out)
            self.save()
        return self.state({})

    def reveal(self, body):
        """Open the results folder in Explorer."""
        p = self.out(self.entry(body))
        if not os.path.isdir(p):
            raise UserError("There are no results for this mosaic yet.")
        os.startfile(p)
        return {}


def _size(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs)


def make_handler(app, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    get = {"/api/state": app.state, "/api/mosaic": app.mosaic, "/api/browse": app.browse, "/api/image": app.image}
    post = {"/api/open": app.open, "/api/stitch": app.stitch, "/api/cancel": app.cancel, "/api/reveal": app.reveal,
            "/api/output": app.set_output}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, data, kind, code=200, cache="no-store", extra=()):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def json(self, obj, code=200):
            self.send(json.dumps(obj).encode(), "application/json", code)

        def run(self, fn, arg):
            try:
                self.json(fn(arg))
            except UserError as e:
                self.json(dict(error=str(e)), 400)
            except (BrokenPipeError, ConnectionError):
                pass
            except Exception as e:
                traceback.print_exc()
                self.json(dict(error=f"Unexpected problem: {type(e).__name__}: {e}"), 500)

        def allowed(self):
            # Only this computer's own window: refuses other names that point here and other sites' pages.
            app.quiet = 0
            if self.headers.get("Host") in hosts and self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none"):
                return True
            self.close_connection = True
            self.json(dict(error="Not allowed"), 403)
            return False

        def do_POST(self):
            if not self.allowed():
                return
            u = urlsplit(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            if u.path not in post or self.headers.get("X-EasyStitch") != "1" or n > 1 << 20:
                self.close_connection = True
                return self.json(dict(error="Not allowed"), 403)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                assert isinstance(body, dict)
            except (ValueError, AssertionError):
                return self.json(dict(error="Bad request"), 400)
            self.run(post[u.path], body)

        def do_GET(self):
            if not self.allowed():
                return
            u = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in get:
                return self.run(get[u.path], q)
            try:
                if u.path == "/api/tile":
                    p, stamp = app.pyramid(q)
                    b = p.jpeg(int(q["k"]), int(q["x"]), int(q["y"]), float(q["lo"]), float(q["hi"]))
                    if b is not None and q.get("v") == stamp:
                        return self.send(b, "image/jpeg", cache="private, max-age=3600")
                elif u.path == "/api/preview":
                    m = app.entry(q)["mosaic"]
                    if m and m.preview:
                        with open(m.preview, "rb") as fh:
                            return self.send(fh.read(), "image/jpeg")
                elif u.path in ("/report", "/seams.csv"):
                    f = "report.html" if u.path == "/report" else "seams.csv"
                    e = app.entry(q)
                    with open(os.path.join(app.out(e), f), "rb") as fh:
                        data = fh.read()
                    if f == "report.html":
                        return self.send(data, TYPES[".html"])
                    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in e["name"]) if e["name"].isascii() else "seams"
                    return self.send(data, "text/csv; charset=utf-8", extra=[("Content-Disposition", f'attachment; filename="{name}_seams.csv"')])
                else:
                    f = os.path.normpath(os.path.join(STATIC, "index.html" if u.path == "/" else u.path.lstrip("/")))
                    if f.startswith(STATIC + os.sep) and os.path.isfile(f):
                        with open(f, "rb") as fh:
                            return self.send(fh.read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))
            except (BrokenPipeError, ConnectionError):
                return
            except (UserError, KeyError, ValueError, OSError):
                pass
            try:
                self.json(dict(error="Not found"), 404)
            except ConnectionError:
                pass

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False          # on Windows this would let two copies share the port


def serve(app, port):
    """A running server on ``port``, or on any free port if that one is taken."""
    for p in (port, 0):
        try:
            s = Server(("127.0.0.1", p), BaseHTTPRequestHandler)
            break
        except OSError:
            if p == 0:
                raise
    s.RequestHandlerClass = make_handler(app, s.server_port)
    return s


def stop_when_unused(app, server, step=5):
    """Quit a few minutes after the window is closed, but never during a job. Counts steps rather
    than clock time, so a sleeping computer does not end it."""
    while True:
        time.sleep(step)
        app.quiet += step
        if app.quiet > IDLE_SECONDS and not app.queue.busy:
            server.shutdown()
            return
