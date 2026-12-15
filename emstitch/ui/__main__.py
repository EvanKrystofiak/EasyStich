"""Opens EasyStitch: python -m emstitch.ui. A second start just opens another window on the running copy."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"        # never touch the GPU

import argparse
import json
import subprocess
import sys
import threading
import traceback
import urllib.request
import webbrowser

from .jobs import ROOT

CONFIG = os.path.join(ROOT, "config")
RUNNING = os.path.join(CONFIG, "running.json")
LOG = os.path.join(CONFIG, "easystitch.log")
PORT = 47823


def running_url():
    """Address of a copy that is already running, or None."""
    try:
        with open(RUNNING) as fh:
            url = f"http://127.0.0.1:{int(json.load(fh)['port'])}/"
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url + "api/state", timeout=5) as r:
            return url if "mosaics" in json.load(r) else None
    except Exception:
        return None


def open_window(url):
    pf = [os.environ.get(k, "") for k in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData")]
    for base in pf:
        for exe in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            p = os.path.join(base, exe)
            if base and os.path.isfile(p):
                subprocess.Popen([p, f"--app={url}", "--window-size=1480,940", "--no-first-run"])
                return
    webbrowser.open(url)


def main():
    ap = argparse.ArgumentParser(prog="emstitch.ui", description="EasyStitch window for emstitch")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-window", action="store_true", help="only start the server and print its address")
    a = ap.parse_args()
    os.makedirs(CONFIG, exist_ok=True)
    if sys.stdout is None:                       # started by EasyStitch.exe, without a console
        sys.stdout = sys.stderr = open(LOG, "w", encoding="utf-8", buffering=1)
    show = print if a.no_window else open_window
    url = running_url()
    if url:
        show(url)
        return
    from .server import App, serve, stop_when_unused
    app = App()
    s = serve(app, a.port)
    with open(RUNNING, "w") as fh:
        json.dump(dict(port=s.server_port), fh)
    threading.Thread(target=stop_when_unused, args=(app, s), daemon=True).start()
    show(f"http://127.0.0.1:{s.server_port}/")
    s.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
