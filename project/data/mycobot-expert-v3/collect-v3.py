from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import json
import os
import re
import signal
import subprocess
import threading
import time

PROJECT = Path("/root/autodl-tmp/vla-project")
ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "collection-plan.json").read_text())
EPISODES = ROOT / "episodes"
LOGS = ROOT / "logs"
KIT_ENV = os.environ | {"MYCOBOT_KIT_THREADS": "6", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
START_LOCK = threading.Lock()
STOP = threading.Event()
last_start = 0.0
CPU_ENV = os.environ | {"TF_NUM_INTRAOP_THREADS": "6", "TF_NUM_INTEROP_THREADS": "2",
                       "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "2",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def log(event, **fields):
    print(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": event, **fields}) + "\n", end="", flush=True)


def episodes():
    for f in EPISODES.glob("*/episode.json"):
        if not f.parent.name.endswith(".partial"):
            yield f, json.loads(f.read_text())


def run_process(command, stream, env, timeout, watch=None):
    global last_start
    if watch is None:
        proc = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, env=env, start_new_session=True)
    else:
        with START_LOCK:
            STOP.wait(max(0, 10 - (time.monotonic() - last_start)))
            if STOP.is_set():
                raise InterruptedError("Collection stop requested")
            proc = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, env=env, start_new_session=True)
            last_start = time.monotonic()
    begin = time.monotonic()
    try:
        while not STOP.wait(3):
            rc = proc.poll()
            if rc is not None:
                return rc
            if time.monotonic() - begin >= timeout:
                raise subprocess.TimeoutExpired(command, timeout)
            if watch is not None and time.time() - watch.stat().st_mtime >= 125:
                raise TimeoutError(f"Kit produced no progress for 125 seconds, see {watch}")
        raise InterruptedError("Collection stop requested")
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=15)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        raise


def files_for_batch(batch):
    low, high = batch["seed_start"], batch["seed_end"]
    # A batch owns a unique seed range, shared by neither other batches nor existing data.
    for folder in EPISODES.glob(f'train-{batch["shape"]}-*'):
        if folder.name.endswith(".partial"):
            continue
        seed = int(folder.name.split("-")[2])
        record = folder / "episode.json"
        if low <= seed <= high and record.is_file():
            d = json.loads(record.read_text())
            if d["shape"] != batch["shape"] or d["appearance"]["profile"] != batch["appearance"] or d["seed"] != seed:
                raise ValueError(f"Misclassified episode in {record}")
            yield d


def collect(batch):
    if STOP.is_set():
        return
    name = batch["id"]
    log_path = LOGS / f"{name}.log"
    initial = list(files_for_batch(batch))
    if sum(d["success"] for d in initial) == batch["count"]:
        log("BATCH_REUSED", batch=name, successes=batch["count"])
        return
    begin = time.monotonic()
    for retry in range(5):
        rows = list(files_for_batch(batch))
        remaining = batch["count"] - sum(d["success"] for d in rows)
        if remaining < 0:
            raise ValueError(f"{name}: more successes than planned")
        if remaining == 0:
            break
        start = 1 + max((d["seed"] for d in rows), default=batch["seed_start"]-1)
        if log_path.exists():
            preflight = re.findall(r"IK preflight failed for seed (\d+)", log_path.read_text(errors="replace"))
            if preflight:
                start = max(start, 1 + max(map(int, preflight)))
        attempts = min(remaining + 10, batch["seed_end"] - start + 1)
        if attempts < remaining:
            raise RuntimeError(f"{name}: exhausted reserved seeds")
        cmd = [str(PROJECT / "tools/collect_mycobot.sh"), "--split", "train", "--shape", batch["shape"],
               "--appearance", batch["appearance"], "--seed", str(start), "--count", str(remaining),
               "--max-attempts", str(attempts), "--output", str(EPISODES)]
        log("BATCH_START", batch=name, try_number=retry+1, missing=remaining, command=cmd)
        stalled = False
        with log_path.open("a") as stream:
            stream.write(f"\n--- attempt {retry+1}, first seed {start} ---\n")
            stream.flush()
            offset = stream.tell()
            try:
                rc = run_process(cmd, stream, KIT_ENV, 120+120*remaining, watch=log_path)
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                log("BATCH_STALL", batch=name, detail=str(exc))
                rc = "timeout"
                stalled = True
        with log_path.open(errors="replace") as stream:
            stream.seek(offset)
            body = stream.read()
        final = list(files_for_batch(batch))
        completed = sum(d["success"] for d in final)
        if completed == batch["count"]:
            log("BATCH_COMPLETE", batch=name, successes=completed,
                recorded_misses=len(final)-completed, wall_seconds=round(time.monotonic()-begin,1))
            return
        known_retry = stalled or "IK preflight failed for seed " in body or (
            "COLLECTION_SUMMARY " in body and len(final) > len(rows))
        if not known_retry:
            raise RuntimeError(f"{name}: collector returned {rc} without reaching its quota, see {log_path}")
        log("BATCH_RETRY", batch=name, successes=completed, returncode=rc, log_file=str(log_path))
    else:
        raise RuntimeError(f"{name}: retry limit reached")


def finalize():
    rows = [d for _,d in episodes()]
    ok = [d for d in rows if d["success"]]
    split = Counter(d["split"] for d in ok)
    if split != PLAN["target_splits"] or len({d["seed"] for d in rows}) != len(rows):
        raise RuntimeError(f"Wrong counts or overlapping seeds: {split}")
    counts = Counter((d["shape"],d["appearance"]["profile"]) for d in ok if d["split"] == "train")
    for shape in PLAN["shapes"]:
        for appearance, target in PLAN["target_profiles_per_shape"].items():
            if counts[shape, appearance] != target:
                raise RuntimeError(f"{shape}/{appearance} has {counts[shape,appearance]}, expected {target}")
    old = Path(PLAN["source"])
    old_manifest = json.loads((old / "rlds/dataset-manifest.json").read_text())
    if any(d["camera"] != old_manifest["camera"] or d["source"] != "expert" for d in ok):
        raise RuntimeError("Wrong camera or controller in collected episodes")
    manifest = ROOT / "rlds/dataset-manifest.json"
    build_log = LOGS / "rlds-build.log"
    with build_log.open("a") as stream:
        if not manifest.is_file():
            log("RLDS_BUILD_START", episodes=len(ok))
            if (ROOT / "rlds").exists():
                stalled = ROOT / ("rlds-incomplete-" + str(time.time_ns()))
                (ROOT / "rlds").rename(stalled)
                log("RLDS_INCOMPLETE_SAVED", path=str(stalled))
            cmd = ["/root/miniconda3/bin/python", str(PROJECT/"tools/mycobot_dataset.py"),
                   "--episodes", str(EPISODES), "--output", str(ROOT/"rlds")]
            if run_process(cmd, stream, CPU_ENV, 3600):
                raise RuntimeError(f"RLDS conversion failed, see {build_log}")
        cmd = [str(PROJECT/"envs/openvla/bin/python"), str(PROJECT/"tools/mycobot_train.py"),
               "--dataset", str(manifest), "--cpu-data-check"]
        if run_process(cmd, stream, CPU_ENV, 600):
            raise RuntimeError(f"OpenVLA input validation failed, see {build_log}")
    data = json.loads(manifest.read_text())
    actions = sum(len(d["steps"])-1 for d in ok if d["split"] == "train")
    if data["counts"] != PLAN["target_splits"] or data["action_statistics"]["training_actions"] != actions:
        raise RuntimeError("RLDS manifest disagrees with collected episodes")
    summary = {"dataset_manifest": str(manifest), "counts": dict(split),
               "train_by_shape_and_profile": {s: {a: counts[s,a] for a in PLAN["target_profiles_per_shape"]}
                                              for s in PLAN["shapes"]},
               "rgb_frames": sum(len(d["steps"]) for d in ok),
               "training_actions": actions, "reused_episodes": PLAN["reused_episodes"],
               "new_successful_episodes": len(ok)-PLAN["reused_episodes"],
               "recorded_expert_misses": len(rows)-len(ok), "openvla_cpu_input_check": "passed"}
    stage = ROOT / "collection-summary.json.partial"
    stage.write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    stage.replace(ROOT / "collection-summary.json")
    log("EXPERT_V3_READY", **summary)


def main():
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    with (ROOT / "collection.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        log("COLLECTION_START", target=PLAN["target_splits"], batches=len(PLAN["batches"]), workers=PLAN["workers"])
        errors = []
        with ThreadPoolExecutor(max_workers=PLAN["workers"]) as executor:
            jobs = {executor.submit(collect,b): b["id"] for b in PLAN["batches"]}
            for f in as_completed(jobs):
                try:
                    f.result()
                except InterruptedError:
                    if not STOP.is_set():
                        raise
                except Exception as exc:
                    errors.append(jobs[f])
                    log("BATCH_ERROR", batch=jobs[f], detail=str(exc))
        if STOP.is_set():
            log("COLLECTION_PAUSED")
            return
        if errors:
            raise RuntimeError(f"{len(errors)} unfinished batches: {', '.join(errors)}")
        finalize()


if __name__ == "__main__":
    main()
