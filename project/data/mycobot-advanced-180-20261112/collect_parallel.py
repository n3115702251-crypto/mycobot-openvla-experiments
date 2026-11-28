from pathlib import Path
import fcntl
import signal
import shutil
import json
import os
import subprocess
import time

out = Path(__file__).resolve().parent
root = out.parent.parent
episodes = out / "episodes"
logs = out / "logs"
lock = (out / "collector.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
quotas = json.loads((out / "quotas.json").read_text())
pending = [
    (split, shape, quota, 640000 + 1000000 * split_index + 10000 * shape_index)
    for split_index, (split, shapes) in enumerate(quotas.items())
    for shape_index, (shape, quota) in enumerate(shapes.items())
]
tasks = {task[:2]: task for task in pending}
running = {}
failures = []
retried = set()


def active(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ",1)[1][0] != "Z"
    except FileNotFoundError:
        return False

def collected(split, shape):
    return sum(
        bool(record["success"]) and not record.get("replay_of")
        for p in episodes.glob(f"{split}-{shape}-[0-9]*/episode.json")
        if not p.parent.name.endswith(".partial")
        for record in [json.loads(p.read_text())]
    )

adopted = out / "adopted-workers.json"
if adopted.exists():
    for shape, pid in json.loads(adopted.read_text()).items():
        if not active(pid):
            continue
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(bytes([0]))
        if b"--shape" not in cmd or cmd[cmd.index(b"--shape") + 1] != shape.encode():
            continue
        split = cmd[cmd.index(b"--split") + 1].decode()
        task = next(task for task in pending if task[:2] == (split, shape))
        pending.remove(task)
        split, shape, quota, seed = task
        running[split, shape] = (quota, None, pid)
        print("CONTINUE", split, shape, "PID", pid, flush=True)

next_launch = 0.0
while pending or running:
    for (split, shape), (quota, proc, pid) in list(running.items()):
        alive = active(pid) if proc is None else proc.poll() is None
        if alive:
            log = logs / f"{split}-{shape}.log"
            if proc is not None and time.time() - log.stat().st_mtime > 150:
                print("RESTART stale output", split, shape, pid, flush=True)
                os.killpg(pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(pid, signal.SIGKILL)
                    proc.wait()
            else:
                continue
        done = collected(split, shape)
        result = proc.returncode if proc is not None else None
        print("EXIT", split, shape, result, f"{done}/{quota}", flush=True)
        del running[split, shape]
        if done != quota:
            key = split, shape
            if key not in retried and shutil.disk_usage(out).free >= 7e9:
                retried.add(key)
                pending.insert(0, tasks[key])
                print("RETRY", split, shape, f"{done}/{quota}", flush=True)
            else:
                failures.append((split, shape, done, quota))
    try:
        limit = max(1, min(5, int((out / "workers").read_text())))
    except ValueError:
        limit = 2
    while pending and len(running) < limit and not failures and time.monotonic() >= next_launch:
        split, shape, quota, seed = pending.pop(0)
        remaining = quota - collected(split, shape)
        if remaining <= 0:
            continue
        cmd = [
            str(root / "tools/collect_mycobot.sh"),
            "--config", str(root / "configs/mycobot-collection-advanced-yellow.json"),
            "--shape", shape, "--split", split, "--appearance", "everyday",
            "--seed", str(seed), "--output", str(episodes),
            "--count", str(remaining), "--max-attempts", str(remaining * 4 + 20),
            "--balance-sampling", "--min-free-gb", "7",
        ]
        mode = (out / "capture-mode").read_text().strip()
        if (split, shape) in retried:
            mode = "baseline"
        if mode == "fast":
            cmd.extend(["--physics-only", "--capture-subframes", "2"])
        elif mode == "physics-only":
            cmd.append("--physics-only")
        with (logs / f"{split}-{shape}.log").open("a") as log:
            proc = subprocess.Popen(
                cmd, cwd=root, start_new_session=True, stdin=subprocess.DEVNULL,
                env=os.environ | {"MYCOBOT_KIT_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                stdout=log, stderr=subprocess.STDOUT,
            )
        running[split, shape] = (quota, proc, proc.pid)
        next_launch = time.monotonic() + 12
        print("START", split, shape, remaining, quota, "PID", proc.pid, mode, flush=True)
    if failures and not running:
        print("INCOMPLETE", failures, flush=True)
        raise SystemExit(4)
    time.sleep(2)
print("COMPLETE", flush=True)
