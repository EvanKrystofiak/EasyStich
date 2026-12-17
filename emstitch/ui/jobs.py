"""Runs stitching jobs one after another, each in its own process."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from ..__main__ import STAGING

# Seconds each stage took on a 33-tile Atlas region; only their ratio matters for the progress bar.
STAGES = [("read", "Read tiles", 60), ("match", "Match overlaps", 50), ("solve", "Solve positions and distortion", 5),
          ("render", "Write the mosaic", 215), ("pyramid", "Build zoom levels", 40), ("tiff", "Write the TIFF", 50),
          ("check", "Check the joins", 80)]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def python_exe():
    """The console interpreter, also when the window itself runs under pythonw."""
    p = os.path.join(os.path.dirname(sys.executable), "python.exe")
    return p if os.name == "nt" and os.path.isfile(p) else sys.executable


class Job:
    count = 0

    def __init__(self, mosaic_id, name, source, output, options):
        Job.count += 1
        self.id, self.mosaic, self.name, self.source, self.output, self.options = Job.count, mosaic_id, name, source, output, options
        self.state, self.percent, self.log, self.error = "waiting", {}, [], None
        self.started = self.ended = None
        self.proc = None

    def command(self):
        o = self.options
        c = [python_exe(), "-m", "emstitch", self.source, "-o", self.output, "--progress", "--format", o["format"],
             "--feather", str(o["feather"]), "--workers", str(o["workers"])]
        c += ["--projection", o.get("projection", "auto"), "--channel", str(o.get("channel", 1))]
        return c + ["--no-intensity"] * (not o["intensity"]) + ["--invert"] * bool(o.get("invert"))

    def stages(self):
        return [s for s in STAGES if s[0] != "tiff" or self.options["format"] != "zarr"]

    def to_dict(self):
        st = self.stages()
        done = sum(w * self.percent.get(k, 0) / 100 for k, _, w in st)
        frac = done / sum(w for *_, w in st)
        now = (self.ended or time.time()) - self.started if self.started else 0
        left = now * (1 - frac) / frac if self.state == "running" and frac > 0.1 else None
        return dict(id=self.id, mosaic=self.mosaic, name=self.name, state=self.state, percent=round(100 * frac, 1), elapsed=now,
                    remaining=left, error=self.error, log=self.log[-200:], output=os.path.join(self.output, self.name),
                    stages=[dict(key=k, label=n, percent=self.percent.get(k)) for k, n, _ in st])


class Queue:
    def __init__(self):
        self.jobs, self._lock, self._wake = [], threading.Lock(), threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def add(self, *args):
        with self._lock:
            if any(j.mosaic == args[0] and j.state in ("waiting", "running") for j in self.jobs):
                return None
            j = Job(*args)
            self.jobs = [k for k in self.jobs if k.mosaic != j.mosaic] + [j]
        self._wake.set()
        return j

    def cancel(self, job_id):
        with self._lock:
            for j in self.jobs:
                if j.id == job_id and j.state in ("waiting", "running"):
                    j.state = "cancelled"
                    j.ended = time.time()
                    if j.proc:
                        j.proc.terminate()
                    return True
        return False

    @property
    def busy(self):
        return any(j.state in ("waiting", "running") for j in self.jobs)

    def to_list(self):
        with self._lock:
            return [j.to_dict() for j in self.jobs]

    def _loop(self):
        while True:
            self._wake.wait()
            with self._lock:
                j = next((j for j in self.jobs if j.state == "waiting"), None)
                if j is None:
                    self._wake.clear()
                    continue
                j.state, j.started = "running", time.time()
            try:
                self._run(j)
            except Exception as e:
                with self._lock:
                    if j.state == "running":
                        j.state, j.error = "failed", f"{type(e).__name__}: {e}"
            j.ended = j.ended or time.time()

    def _run(self, j):
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        with self._lock:
            if j.state != "running":
                return
            j.proc = subprocess.Popen(j.command(), cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, creationflags=flags, text=True, encoding="utf-8", errors="replace")
        with j.proc.stdout as lines:
            for line in lines:
                line = line.rstrip()
                if line.startswith("@{"):
                    p = json.loads(line[1:])
                    j.percent[p["stage"]] = p["percent"]
                elif line:
                    j.log.append(line)
        code = j.proc.wait()
        with self._lock:
            if j.state == "running":
                j.state = "done" if code == 0 else "failed"
                if code:
                    j.error = next((s for s in reversed(j.log) if not s.startswith("[")), f"The stitcher stopped with code {code}")
                    j.error = re.sub(r"^(ValueError|SystemExit): ", "", j.error)
            stopped = j.state == "cancelled"
        if stopped:
            shutil.rmtree(os.path.join(j.output, j.name, STAGING), ignore_errors=True)
            try:
                os.rmdir(os.path.join(j.output, j.name))         # only if nothing else is in it
            except OSError:
                pass
