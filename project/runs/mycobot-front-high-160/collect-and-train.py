from collections import Counter
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import statistics
import time

PROJECT = Path("/root/autodl-tmp/vla-project")
RUN = Path(__file__).resolve().parent
ARCHIVE = PROJECT / "data/mycobot-expert-v3"
BASELINE = PROJECT / "data/mycobot-expert-v2"
DATA = PROJECT / "data/mycobot-expert-160"
OUT = DATA / "episodes"
MANIFEST = DATA / "rlds/dataset-manifest.json"
PYTHON = PROJECT / "envs/openvla/bin/python"
SHAPES = ("cube", "box", "cylinder")
COUNTS = {"train": 480, "validation": 9, "test": 9}
PROFILES = {"cube": {"nominal": 80, "everyday": 80},
            "box": {"nominal": 74, "everyday": 86},
            "cylinder": {"nominal": 71, "everyday": 89}}
ENV = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "2",
                    "TF_NUM_INTRAOP_THREADS": "4", "TF_NUM_INTEROP_THREADS": "2"}
spec = importlib.util.spec_from_file_location("collector", ARCHIVE / "collect-v3.py")
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)
signal.signal(signal.SIGTERM, lambda *_: collector.STOP.set())
signal.signal(signal.SIGINT, lambda *_: collector.STOP.set())


def records(root):
    for f in root.glob("*/episode.json"):
        if not f.parent.name.endswith(".partial"):
            d = json.loads(f.read_text())
            if d["success"]:
                yield f, d


def link_episode(file):
    dst = OUT / file.parent.name
    if dst.exists():
        if not (dst / "episode.json").samefile(file):
            raise ValueError(f"Existing episode is different: {dst}")
        return
    stage = dst.with_name(dst.name + ".partial")
    stage.mkdir(exist_ok=True)
    for source in file.parent.iterdir():
        target = stage / source.name
        if not target.exists():
            os.link(source, target)
        elif not target.samefile(source):
            raise ValueError(f"Wrong partial file: {target}")
    stage.rename(dst)


def logged(command, path, timeout):
    print("COMMAND", json.dumps(command), str(path), flush=True)
    with path.open("a") as log:
        rc = collector.run_process(command, log, ENV, timeout)
    if rc:
        raise RuntimeError(f"Command failed with {rc}, see {path}")


def prepare_data():
    OUT.mkdir(exist_ok=True)
    extras = DATA / "top-up"
    extras.mkdir(exist_ok=True)
    collector.EPISODES = extras
    collector.LOGS = RUN
    collector.collect({"id": "cylinder-everyday-top-up", "shape": "cylinder", "appearance": "everyday",
                       "seed_start": 950000, "seed_end": 950999, "count": 2})
    archived = list(records(ARCHIVE / "episodes"))
    new = list(records(extras))
    old = list(records(BASELINE / "episodes"))
    keep = {d["seed"] for _,d in old if d["split"] == "train"}
    selected = [(f,d) for f,d in old if d["split"] in ("validation", "test")]
    for shape in SHAPES:
        for profile,target in PROFILES[shape].items():
            pool = [(f,d) for f,d in archived+new if d["shape"]==shape and d["split"]=="train"
                    and d["appearance"]["profile"]==profile]
            pool.sort(key=lambda x: (x[1]["seed"] not in keep,
                                    hashlib.sha256(f'mycobot-160:{x[1]["seed"]}'.encode()).digest()))
            if len(pool) < target:
                raise RuntimeError(f"Missing successful trajectories for {shape}/{profile}")
            selected.extend(pool[:target])
    counts = Counter(d["split"] for _,d in selected)
    seeds = {d["seed"] for _,d in selected}
    if counts != COUNTS or len(seeds) != len(selected) or not keep.issubset(seeds):
        raise RuntimeError("Wrong split counts, duplicate seed, or missing baseline data")
    camera = json.loads((BASELINE/"rlds/dataset-manifest.json").read_text())["camera"]
    for f,d in selected:
        if d["camera"] != camera or d["source"] != "expert":
            raise RuntimeError("Dataset includes incompatible camera or controller")
        link_episode(f)
    recipe = {"counts": dict(counts), "train_by_shape_and_profile": PROFILES, "reused_v2_train": len(keep),
              "new_top_up": [d["seed"] for _,d in new],
              "episodes": [{"shape":d["shape"],"split":d["split"],"seed":d["seed"],"source":str(f)}
                           for f,d in selected]}
    (DATA/"selection.json").write_text(json.dumps(recipe,indent=2)+"\n")
    print("BALANCED_EPISODES_READY", dict(counts), PROFILES, flush=True)

    if not MANIFEST.is_file():
        if (DATA/"rlds").exists():
            (DATA/"rlds").rename(DATA/("rlds-incomplete-"+str(time.time_ns())))
        logged([str(PYTHON), str(PROJECT/"tools/mycobot_dataset.py"),
                "--episodes",str(OUT),"--output",str(DATA/"rlds")],RUN/"rlds-build.log",3600)
    logged([str(PYTHON),str(PROJECT/"tools/mycobot_train.py"),"--dataset",str(MANIFEST),
            "--cpu-data-check"],RUN/"rlds-build.log",600)
    meta = json.loads(MANIFEST.read_text())
    actions = sum(len(d["steps"])-1 for _,d in selected if d["split"]=="train")
    if meta["counts"] != COUNTS or meta["action_statistics"]["training_actions"] != actions:
        raise RuntimeError("RLDS manifest disagrees with selected episodes")
    print("EXPERT_160_RLDS_AND_INPUT_OK",str(MANIFEST),actions,flush=True)
    return actions


def profile(batch):
    log = RUN / f"profile-b{batch}.log"
    cmd = [str(PYTHON),str(PROJECT/"tools/mycobot_train.py"),"--dataset",str(MANIFEST),
           "--steps","4","--micro-batch",str(batch),"--accumulate","1","--profile-only"]
    print("COMMAND",json.dumps(cmd),str(log),flush=True)
    with log.open("x") as stream:
        rc = collector.run_process(cmd,stream,ENV,420)
    body = log.read_text(errors="replace")
    if rc and "CUDA out of memory" in body:
        print("PROFILE_OOM",batch,flush=True)
        return None
    rows = [json.loads(s) for s in body.splitlines() if s.startswith('{"step":')]
    if rc or len(rows) != 4:
        raise RuntimeError(f"Batch {batch} profiling failed, see {log}")
    result = {"batch":batch,"peak_reserved_gib":max(x["peak_reserved_gib"] for x in rows),
              "samples_per_second":statistics.median(x["samples_per_second"] for x in rows[1:])}
    print("PROFILE_OK",json.dumps(result),flush=True)
    return result


def choose_batch():
    total_mib = int(subprocess.check_output(
        ["nvidia-smi","--query-gpu=memory.total","--format=csv,noheader,nounits"],text=True).strip())
    budget = total_mib/1024-3.5
    results = [x for batch in (30,32) if (x:=profile(batch)) is not None]
    viable = [x for x in results if x["peak_reserved_gib"] <= budget]
    if not viable:
        fallback = profile(28)
        if fallback is None or fallback["peak_reserved_gib"] > budget:
            fallback = profile(24)
        if fallback is None or fallback["peak_reserved_gib"] > budget:
            raise RuntimeError("No stable batch size with required GPU headroom")
        results.append(fallback)
        viable.append(fallback)
    selected = max(viable,key=lambda x:x["batch"])
    return selected,results,budget


def train(actions):
    selected,profiles,budget = choose_batch()
    batch = selected["batch"]
    per_pass = math.ceil(actions/batch)
    steps = per_pass*3
    plan = {"training_actions":actions,"effective_batch":batch,"optimizer_steps":steps,
            "batch_profile":selected,"profiles":profiles,"reserved_budget_gib":budget,
            "steps_per_pass_approx":per_pass,"examples_seen":steps*batch,"learning_rate":0.0005,
            "dataset":str(MANIFEST),"initial_model":str(PROJECT/"models/openvla-7b")}
    (RUN/"training-plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    print("TRAIN_SELECTED",json.dumps(plan),flush=True)
    logged([str(PYTHON),str(PROJECT/"tools/mycobot_train.py"),"--dataset",str(MANIFEST),
            "--accumulate","1","--lr","0.0005","--seed","123","--output",str(RUN/"checkpoints"),
            "--steps",str(steps),"--micro-batch",str(batch),"--save-every",str(per_pass)],
           RUN/"training.log",7200)
    checkpoint = RUN/"checkpoints"/f"step-{steps:08d}"
    for f in ("adapter_model.safetensors","optimizer.pt","mycobot-policy.json"):
        if not (checkpoint/f).is_file():
            raise RuntimeError(f"Incomplete checkpoint: {checkpoint/f}")
    print("FIRST_ROUND_COMPLETE",str(checkpoint),flush=True)


if __name__ == "__main__":
    train(prepare_data())
