from pathlib import Path
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time

out = Path(__file__).resolve().parent
data = out.parent
root = data.parent.parent
results = out / "episodes"
archive = out / "original_failures"
archive.mkdir(exist_ok=True)
lock = (out / "replay.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
base = json.loads((out / "baseline.json").read_text())
manifest = {shape: json.loads((out / f"{shape}.json").read_text()) for shape in base}
status = {}

def update(shape):
    rows = {r["seed"]: r for r in manifest[shape]}
    seen = set()
    recovered = 0
    mismatched = 0
    for p in results.glob(f"train-{shape}-[0-9]*/episode.json"):
        if p.parent.name.endswith(".partial"):
            continue
        a = json.loads(p.read_text())
        seed = a["seed"]
        assert seed in rows and seed not in seen, seed
        seen.add(seed)
        old = rows[seed]
        comparable = (a["replay_of"]["episode"] == old["episode"]
                      and max(a["replay_of"]["start_difference_m"], a["replay_of"]["goal_difference_m"]) <= .0005
                      and a["camera"]["version"] == old["camera"])
        if not comparable:
            mismatched += 1
            continue
        if not a["success"]:
            continue
        recovered += 1
        dest = data / "episodes" / p.parent.name
        if dest.exists():
            continue
        original = data / "episodes" / old["episode"]
        backup = archive / original.name
        pending = dest.with_name(dest.name + ".partial")
        pending.mkdir(exist_ok=True)
        for source in p.parent.iterdir():
            target = pending / source.name
            if not target.exists():
                os.link(source, target)
        if original.exists():
            assert not backup.exists()
            original.rename(backup)
        else:
            assert backup.exists()
        pending.rename(dest)
        print("RESTORED", shape, seed, flush=True)
    status[shape] = {
        "planned": len(rows), "replayed": len(seen), "recovered": recovered, "mismatched": mismatched,
        "baseline_attempts": sum(base[shape].values()),
        "baseline_success": base[shape].get("placed_and_stable", 0),
    }
    temp = out / "status.next"
    temp.write_text(json.dumps(status,indent=2))
    temp.replace(out / "status.json")
    return len(seen)

for shape, rows in manifest.items():
    if not rows:
        continue
    if update(shape) == len(rows):
        continue
    command = [
        str(root / "tools/collect_mycobot.sh"),
        "--config", str(root / "configs/mycobot-collection-advanced-yellow.json"),
        "--shape", shape, "--split", "train", "--appearance", rows[0]["appearance"],
        "--seed", str(rows[0]["seed"]), "--output", str(results), "--min-free-gb", "7",
        "--replay-manifest", str(out / f"{shape}.json"),
    ]
    logfile = out / f"{shape}.log"
    for attempt in range(2):
        print("START", shape, len(rows), "attempt", attempt + 1, flush=True)
        with logfile.open("a") as log:
            child = subprocess.Popen(
                command, cwd=root, start_new_session=True, stdin=subprocess.DEVNULL,
                env=os.environ | {"MYCOBOT_KIT_THREADS":"4", "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"},
                stdout=log, stderr=subprocess.STDOUT,
            )
        began = time.time()
        while child.poll() is None:
            time.sleep(6)
            update(shape)
            if time.time() - max(began, logfile.stat().st_mtime) > 180:
                print("RESTART stale replay", shape, flush=True)
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=8)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        if update(shape) == len(rows):
            print("COMPLETE", shape, status[shape], flush=True)
            break
        print("INCOMPLETE", shape, child.returncode, status[shape], flush=True)
        if shutil.disk_usage(data).free < 7e9:
            break

workers = data / "workers"
next_value = data / "workers.next"
next_value.write_text("3"+chr(10))
next_value.replace(workers)
print("DONE",status,flush=True)
