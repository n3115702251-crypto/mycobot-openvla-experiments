from pathlib import Path
import json
import math
import os
import subprocess
import time

PROJECT = Path("/root/autodl-tmp/vla-project")
RUN = Path(__file__).resolve().parent
PYTHON = PROJECT / "envs/openvla/bin/python"
MANIFEST = PROJECT / "data/mycobot-expert-v2/rlds/dataset-manifest.json"
COLLECTION = PROJECT / "logs/mycobot-expert-v2.log"
COLLECTION_PID = 24785
ENV = os.environ | {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "2", "TF_NUM_INTRAOP_THREADS": "4", "TF_NUM_INTEROP_THREADS": "2",
}
BASE = [str(PYTHON), str(PROJECT / "tools/mycobot_train.py"), "--dataset", str(MANIFEST),
        "--accumulate", "1", "--lr", "0.0005", "--seed", "123"]


def run_logged(args, log, timeout):
    print("COMMAND", json.dumps(args), str(log), flush=True)
    with log.open("x") as stream:
        return subprocess.run(args, cwd=PROJECT, env=ENV, stdout=stream, stderr=subprocess.STDOUT,
                              timeout=timeout).returncode


def profile(batch):
    log = RUN / f"profile-b{batch}.log"
    rc = run_logged([*BASE, "--micro-batch", str(batch), "--steps", "2", "--profile-only"], log, 360)
    body = log.read_text(errors="replace")
    if rc and "CUDA out of memory" in body:
        print("PROFILE_OOM", batch, flush=True)
        return None
    rows = [json.loads(line) for line in body.splitlines() if line.startswith('{"step": ')]
    if rc or len(rows) != 2:
        raise RuntimeError(f"Profiling batch {batch} failed with {rc}, see {log}")
    result = {"batch": batch, **rows[-1]}
    print("PROFILE_OK", json.dumps(result), flush=True)
    return result


def main():
    print("WAIT_FOR_VERIFIED_RLDS", str(MANIFEST), flush=True)
    while "EXPERT_V2_RLDS_AND_INPUT_OK" not in COLLECTION.read_text(errors="replace"):
        status = Path(f"/proc/{COLLECTION_PID}/stat")
        if not status.exists() or status.read_text().rsplit(") ", 1)[1].startswith("Z "):
            raise RuntimeError("Collection ended without a verified RLDS dataset")
        time.sleep(5)
    metadata = json.loads(MANIFEST.read_text())
    if metadata["counts"] != {"train": 72, "validation": 9, "test": 9}:
        raise ValueError("Unexpected split sizes")
    actions = metadata["action_statistics"]["training_actions"]
    print("RLDS_READY", metadata["counts"], actions, flush=True)

    results = []
    for batch in (8, 24):
        result = profile(batch)
        if result:
            results.append(result)
    if len(results) == 2:
        small, medium = results
        slope = max(0.8, (medium["peak_reserved_gib"] - small["peak_reserved_gib"]) / 16)
        estimate = medium["batch"] + (85.0 - medium["peak_reserved_gib"]) / slope
        larger = min(48, 8 * int(estimate // 8))
        if larger > medium["batch"]:
            result = profile(larger)
            if result:
                results.append(result)
    elif len(results) == 1 and results[0]["batch"] == 8:
        result = profile(16)
        if result:
            results.append(result)
    stable = [r for r in results if r["peak_reserved_gib"] <= 88]
    if not stable:
        raise RuntimeError("No measured batch fits with GPU memory headroom")
    fastest = max(r["samples_per_second"] for r in stable)
    selected = max((r for r in stable if r["samples_per_second"] >= .92 * fastest),
                   key=lambda r: r["batch"])
    batch = selected["batch"]
    per_pass = math.ceil(actions / batch)
    steps = per_pass * 3
    plan = {"training_actions": actions, "optimizer_steps": steps, "effective_batch": batch,
            "examples_seen": steps * batch, "steps_per_pass_approx": per_pass,
            "learning_rate": 0.0005, "selection": selected, "profiles": results}
    (RUN / "training-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print("TRAIN_SELECTED", json.dumps(plan), flush=True)
    rc = run_logged([*BASE, "--output", str(RUN / "checkpoints"), "--steps", str(steps),
                     "--micro-batch", str(batch), "--save-every", str(per_pass)],
                    RUN / "training.log", 7200)
    if rc:
        raise RuntimeError(f"Training failed with {rc}, see training.log")
    checkpoint = RUN / "checkpoints" / f"step-{steps:08d}"
    for file in ("adapter_model.safetensors", "mycobot-policy.json", "optimizer.pt"):
        if not (checkpoint / file).is_file():
            raise RuntimeError(f"Incomplete checkpoint: {checkpoint / file}")
    print("FIRST_ROUND_COMPLETE", str(checkpoint), flush=True)


if __name__ == "__main__":
    main()
