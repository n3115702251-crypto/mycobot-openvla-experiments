import argparse
import fcntl
import json
from pathlib import Path
import resource
import shutil
import subprocess
import time

from evaluate import PRIORITY, SHAPES, compare, evaluate, log, successes, verify_no_leak, write_json

R = Path(__file__).resolve().parent
CHECKPOINTS = R / "checkpoints"
CONFIG = json.loads((R / "run.json").read_text())
INTERVAL = 1200
FIRST_BUDGET = 4800
MIN_FREE_GB = 23

def checkpoint(step):
    return CHECKPOINTS / f"step-{step:08d}"

def complete(step):
    directory = checkpoint(step)
    names = ("adapter_model.safetensors", "optimizer.pt", "random-state.pt", "mycobot-policy.json")
    return all((directory / name).is_file() for name in names)

def wait_for_training(pid, step):
    process = Path("/proc") / str(pid)
    log("ADOPT_TRAINING", pid, step)
    while process.exists():
        try:
            args = (process / "cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            break
        if str(R / "train.py").encode() not in args:
            break
        time.sleep(10)
    if not complete(step):
        log("ADOPTED_TRAINING_INCOMPLETE", step)
    elif not (CHECKPOINTS / f"validation-{step:08d}.json").is_file():
        log("ADOPTED_TRAINING_NO_OFFLINE_METRICS", step)

def train(previous, step):
    if complete(step):
        return
    if not complete(previous):
        raise RuntimeError(f"No complete checkpoint at step {previous}")
    cmd = CONFIG["command"].copy()
    cmd[cmd.index("--start") + 1] = str(checkpoint(previous))
    cmd += ["--resume", "--until", str(step), "--output", str(CHECKPOINTS)]
    if step > FIRST_BUDGET:
        cmd += ["--extend"]
    log("TRAIN_SEGMENT", previous + 1, step)
    with (R / f"training-{step:08d}.log").open("a") as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
    if not complete(step):
        raise RuntimeError(f"Training did not finish checkpoint {step}")

def validate(step, cases, prefix):
    tag = f"{prefix}-{step}"
    path = R / tag / "summary.json"
    if path.is_file():
        summary = json.loads(path.read_text())
        if {row["seed"] for row in summary["rows"]} != {c["seed"] for c in cases}:
            raise ValueError(f"Existing summary uses different cases: {tag}")
        return summary
    for attempts in range(2):
        try:
            return evaluate(tag, checkpoint(step), cases, workers=2)
        except RuntimeError as exc:
            if attempts or "retries exhausted" not in str(exc):
                raise
            log("RESTART_EVALUATOR", tag, repr(exc))
    raise AssertionError("Evaluator returned without a result")

def rank(step, summary):
    return (successes(summary, SHAPES), successes(summary, PRIORITY),
            sum(summary["by_shape"][s]["stages"].get("lift", 0) for s in SHAPES), -step)

def change(candidate, previous):
    compare(previous, candidate)
    return {s: candidate["by_shape"][s]["success"] - previous["by_shape"][s]["success"] for s in SHAPES}

def continue_decision(step, previews, full, validation):
    previous = max((s for s in previews if s < step), key=lambda s:rank(s, previews[s]))
    gains = change(previews[step], previews[previous])
    net = sum(gains.values())
    decision = {"step":step, "comparison_step":previous, "same_15_delta":gains}
    if net <= 0:
        decision.update(extend=False, reason="no_increase_in_complete_grasp_and_place")
    elif net >= 2 and min(gains.values()) >= -1:
        decision.update(extend=True, reason="at_least_two_more_successes_on_same_15_cases")
    else:
        for k in (previous, step):
            if k not in full:
                full[k] = validate(k, validation, "validation")
        confirmed = change(full[step], full[previous])
        review_seeds = {r["seed"] for r in previews[step]["rows"]}
        extra = sum(int(after["success"]) - int(before["success"])
                    for before, after in zip(full[previous]["rows"], full[step]["rows"], strict=True)
                    if after["seed"] not in review_seeds)
        improved = sum(confirmed.values()) >= 2 and extra >= 1 and min(confirmed.values()) >= -1
        decision.update(extend=improved, reason="check_on_30_scenes",
                        same_30_delta=confirmed, additional_15_delta=extra)
    decision["free_disk_gb"] = round(shutil.disk_usage(R).free / 1e9, 2)
    if decision["extend"] and decision["free_disk_gb"] < MIN_FREE_GB:
        decision.update(extend=False, reason="reserve_disk_for_validation_and_blind_test")
    return decision

def main():
    args = argparse.ArgumentParser()
    args.add_argument("--adopt-pid", type=int)
    opts = args.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with (R / "continuation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(opts.adopt_pid)

def run(adopt_pid):
    validation, review, test = (json.loads((R / f"{tag}-cases.json").read_text())
                                for tag in ("validation","review","test"))
    verify_no_leak(validation + test)
    assert (len(review),len(validation),len(test)) == (15,30,150)
    if adopt_pid:
        wait_for_training(adopt_pid, 3600)
    previews, full, decisions = {}, {}, []
    step = INTERVAL
    while True:
        if step > INTERVAL:
            train(step - INTERVAL, step)
        previews[step] = validate(step, review, "review")
        if step >= FIRST_BUDGET:
            decision = continue_decision(step, previews, full, validation)
            decisions.append(decision)
            write_json(R / "continuation-decisions.json", decisions)
            log("CONTINUATION_DECISION", json.dumps(decision))
            if not decision["extend"]:
                break
        step += INTERVAL
    finalists = set(sorted(previews, key=lambda s:rank(s, previews[s]), reverse=True)[:2]) | {step}
    for k in sorted(finalists):
        if k not in full:
            full[k] = validate(k, validation, "validation")
        compare(next(iter(full.values())), full[k])
    best = max(full, key=lambda s:rank(s, full[s]))
    selected = best if successes(full[best], SHAPES) else None
    write_json(R / "selection.json", {
        "selected_step":selected, "checkpoint":str(checkpoint(selected)) if selected else None,
        "review":{k:m["by_shape"] for k,m in previews.items()},
        "validation":{k:m["by_shape"] for k,m in full.items()}, "decisions":decisions,
    })
    log("SELECTION", selected)
    if selected is not None:
        validate(selected, test, "blind-test")
    log("FORMAL_TRAINING_COMPLETE", selected)

if __name__ == "__main__":
    main()
