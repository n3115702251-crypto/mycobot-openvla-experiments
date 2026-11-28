import argparse
from collections import deque
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
LOG_NAME = re.compile(r"^(?:.*training(?:-[\w-]+)?|resume-\d+-\d+)\.log$")
ACTIVE_LOG = re.compile(r"^resume-(\d+)-(\d+)\.log$")
CHECKPOINT = re.compile(r"^step-(\d+)$")
FIELDS = ("step", "loss", "lr", "samples_per_second", "peak_reserved_gib")
GPU_FIELDS = ("util", "memory", "total", "temp", "power")


def finite(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def parse_log(path):
    rows = {}
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.startswith("{") or not line.endswith("\n"):
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if not isinstance(item, dict) or type(item.get("step")) is not int or finite(item.get("loss")) is None:
                continue
            rows[item["step"]] = [finite(item.get(field)) for field in FIELDS]
    window = deque()
    total = 0.0
    for step in sorted(rows):
        row = rows[step]
        if window and step != window[-1][0] + 1:
            window.clear()
            total = 0.0
        if len(window) == 200:
            total -= window.popleft()[1]
        window.append((step, row[1]))
        total += row[1]
        row.extend((total / len(window), len(window)))
    return [rows[step] for step in sorted(rows)]


def active_logs():
    active = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if not any(arg.endswith((b"/train.py", b"/finetune.py")) for arg in args):
                continue
            log = (proc / "fd/1").readlink()
            if log.is_absolute():
                target = int(args[args.index(b"--until") + 1]) if b"--until" in args else None
                active[log] = (int(proc.name), target)
        except (OSError, ValueError, IndexError):
            continue
    return active


def query_gpu():
    keys = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + keys, "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    values = next(csv.reader(out.splitlines()), [])
    if len(values) != len(GPU_FIELDS):
        return None
    metrics = {}
    for key, value in zip(GPU_FIELDS, values):
        try:
            metrics[key] = finite(float(value))
        except ValueError:
            metrics[key] = None
    return metrics


class Monitor:
    def __init__(self, project, idle):
        self.project = project.resolve()
        self.root = self.project / "runs"
        self.idle = idle
        self.last_request = time.monotonic()
        self.cache = {}
        self.active = {}
        self.gpu = None
        self.eta = {}
        self.lock = threading.Lock()
        self.database = sqlite3.connect(HERE / "metrics.sqlite3", timeout=4, check_same_thread=False)
        self.database.execute("""
            CREATE TABLE IF NOT EXISTS samples (
                series TEXT, stamp INTEGER, step INTEGER, mean_loss REAL,
                util REAL, memory REAL, total REAL, temp REAL, power REAL,
                PRIMARY KEY (series, stamp)
            )
        """)
        self.database.commit()

    def logs(self):
        for path in self.root.glob("*/*"):
            if not path.is_symlink() and LOG_NAME.fullmatch(path.name) and path.is_file():
                rows = self.rows(path)
                if rows:
                    yield path, rows

    def rows(self, path):
        try:
            info = path.stat()
        except FileNotFoundError:
            return []
        signature = (info.st_ino, info.st_size, info.st_mtime_ns)
        old = self.cache.get(path)
        if old and old[0] == signature:
            return old[1]
        try:
            rows = parse_log(path)
        except FileNotFoundError:
            return []
        self.cache[path] = (signature, rows)
        return rows

    def series(self, path):
        return path.relative_to(self.root).as_posix()

    def latest(self):
        return sorted(self.logs(), key=lambda item: item[0].stat().st_mtime, reverse=True)

    def checkpoints(self, path, start, end):
        points = []
        for cp in (path.parent / "checkpoints").glob("step-*"):
            match = CHECKPOINT.fullmatch(cp.name)
            if not match:
                continue
            step = int(match[1])
            if start <= step <= end and (cp / "adapter_model.safetensors").is_file():
                report = cp.parent / f"validation-{step:08d}.json"
                names = ("adapter_model.safetensors", "optimizer.pt", "random-state.pt", "mycobot-policy.json")
                try:
                    verified = all((cp / file).stat().st_size > 0 for file in names)
                    verified = verified and json.loads(report.read_text())["step"] == step
                except (OSError, ValueError, KeyError, TypeError):
                    verified = False
                points.append({"step": step, "verified": verified})
        return sorted(points, key=lambda item: item["step"])

    def status(self, path, rows):
        step = rows[-1][0]
        match = ACTIVE_LOG.fullmatch(path.name)
        span = self.active.get(path)
        target = (span[1] if span else None) or (int(match[2]) if match else None)
        checkpoints = self.checkpoints(path, rows[0][0], step)
        verified = any(item["step"] == target and item["verified"] for item in checkpoints)
        if span:
            age = time.time() - path.stat().st_mtime
            phase = "saving" if target and step >= target else "stale" if age > 60 else "active"
        elif verified:
            phase = "saved"
        elif target:
            phase = "interrupted"
        else:
            phase = "history"
        eta = self.eta.get(path)
        return dict(phase=phase, target=target, checkpoints=checkpoints,
                    eta=eta if phase == "active" else None,
                    updated=path.stat().st_mtime)

    def sample(self):
        active = active_logs()
        gpu = query_gpu()
        stamp = int(time.time())
        with self.lock:
            self.active = active
            self.gpu = gpu
            pairs = []
            for path, (_, target) in active.items():
                if path.parent.parent != self.root or not LOG_NAME.fullmatch(path.name):
                    continue
                rows = self.rows(path)
                if not rows:
                    continue
                step = rows[-1][0]
                average = rows[-1][5] if rows[-1][6] == 200 else None
                pairs.append((self.series(path), stamp, step, average,
                              *((gpu or {}).get(name) for name in GPU_FIELDS)))
                throughputs = [r[3] for r in rows[-60:] if r[3] and r[3] > 0]
                if target and target > step and throughputs:
                    try:
                        pid = active[path][0]
                        args = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
                        batch = int(args[args.index(b"--micro-batch") + 1]) if b"--micro-batch" in args else 28
                        rate = sum(throughputs) / len(throughputs)
                        self.eta[path] = stamp + (target - step) * batch / rate
                    except (OSError, ValueError, IndexError):
                        self.eta.pop(path, None)
            if pairs:
                with self.database:
                    self.database.executemany("INSERT OR IGNORE INTO samples VALUES (?,?,?,?,?,?,?,?,?)", pairs)
            own_training = any(path.parent.parent == self.root for path in active)
            return own_training or time.monotonic() - self.last_request < self.idle

    def history(self, key):
        records = list(reversed(self.database.execute(
            """SELECT stamp,step,mean_loss,util,memory,total,temp,power
               FROM samples WHERE series=? ORDER BY stamp DESC LIMIT 18000""", (key,),
        ).fetchall()))
        return records

    def validation_losses(self):
        values = []
        for report in self.root.glob("*/validation-losses*.json"):
            try:
                data = json.loads(report.read_text())
                for row in data["results"]:
                    checkpoint = Path(row["path"]).resolve().relative_to(self.root)
                    match = CHECKPOINT.fullmatch(checkpoint.name)
                    loss = finite(row["loss"])
                    if len(checkpoint.parts) != 3 or not match or loss is None:
                        continue
                    retreat_loss = finite(row.get("by_phase", {}).get("retreat", {}).get("loss"))
                    values.append({"run": checkpoint.parts[0], "step": int(match[1]),
                                   "loss": loss, "retreat_loss": retreat_loss,
                                   "frames": data["action_frames"], "sample_set": data.get("sample_set", "validation")})
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        return values

    def view(self, wanted):
        with self.lock:
            self.last_request = time.monotonic()
            available = self.latest()
            if not available:
                return dict(series=[], current=None)
            selected = next((item for item in available if self.series(item[0]) == wanted), None)
            if selected is None:
                selected = next((item for item in available if item[0] in self.active), available[0])
            path, rows = selected
            key = self.series(path)
            series = [
                dict(id=self.series(p), first=r[0][0], last=r[-1][0], updated=p.stat().st_mtime)
                for p, r in available
            ]
            records = self.history(key)
            snapshot = records[-1] if records else None
            before = None
            if snapshot and rows[-1][6] == 200 and path in self.active:
                reference = snapshot[0] - 600
                before = next((r for r in reversed(records) if r[0] <= reference), None)
                if before and (reference - before[0] > 20 or not before[2]):
                    before = None
            status = self.status(path, rows)
            return dict(series=series, validation_losses=self.validation_losses(), current=dict(
                id=key, rows=rows, gpu_history=records, gpu=self.gpu if path in self.active else None,
                comparison=before, **status,
            ))


class Handler(BaseHTTPRequestHandler):
    def send_payload(self, content_type, content, code=200):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        uri = urlsplit(self.path)
        if uri.path == "/":
            self.send_payload("text/html; charset=utf-8", (HERE / "index.html").read_bytes())
        elif uri.path == "/api/status":
            key = parse_qs(uri.query).get("series", [""])[0]
            body = json.dumps(self.server.monitor.view(key), allow_nan=False).encode()
            self.send_payload("application/json; charset=utf-8", body)
        elif uri.path == "/health":
            self.send_payload("application/json", json.dumps({"app":"openvla-training-monitor","version":1,"source":self.server.source}).encode())
        else:
            self.send_payload("text/plain", b"Not found", 404)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=HERE.parents[1])
    parser.add_argument("--port", type=int, default=38765)
    parser.add_argument("--idle", type=int, default=180)
    parser.add_argument("--source", default="")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        monitor = Monitor(args.project, args.idle)
        server.monitor = monitor
        server.source = args.source
        def collect():
            while monitor.sample():
                time.sleep(5)
            server.shutdown()
        threading.Thread(target=collect, daemon=True).start()
        print(f"OpenVLA monitor ready on {args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
