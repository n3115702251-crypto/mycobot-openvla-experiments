import fcntl
import json
import resource
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from evaluate import SHAPES, compare, evaluate, log, verify_no_leak, write_json

R = Path(__file__).resolve().parent
CHECKPOINTS = R / "checkpoints"

def checkpoint(step):
    return CHECKPOINTS / f"step-{step:08d}"

def complete(step):
    return all((checkpoint(step) / name).is_file() for name in
               ("adapter_model.safetensors", "optimizer.pt", "random-state.pt", "mycobot-policy.json"))

def train(previous, step, command):
    if complete(step):
        return
    if not complete(previous):
        raise RuntimeError(f"Missing complete checkpoint {previous}")
    cmd = command.copy()
    cmd[cmd.index("--start") + 1] = str(checkpoint(previous))
    cmd += ["--resume", "--extend", "--until", str(step), "--output", str(CHECKPOINTS)]
    log("TRAIN_SEGMENT", previous + 1, step)
    with (R / f"training-{step:08d}.log").open("a") as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
    if not complete(step):
        raise RuntimeError(f"Training did not complete checkpoint {step}")

def run_repeat(index, cases):
    tag = f"validation-9600-repeat-{index}"
    report = R / tag / "summary.json"
    if report.is_file():
        return json.loads(report.read_text())
    for attempt in range(2):
        try:
            return evaluate(tag, checkpoint(9600), cases, workers=2)
        except RuntimeError as e:
            if attempt or "retries exhausted" not in str(e):
                raise
            log("RESTART_EVALUATOR", tag, repr(e))

def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with (R / "continuation.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = json.loads((R / "paired-9600-plan.json").read_text())
        cases = plan["cases"]
        verify_no_leak(cases)
        if Counter(c["shape"] for c in cases) != dict.fromkeys(SHAPES, 6) or any(c["split"] != "validation" for c in cases):
            raise ValueError("Expected 30 validation scenes, six of each shape")
        cmd = json.loads((R / "run.json").read_text())["command"]
        if shutil.disk_usage(R).free < 22e9:
            raise RuntimeError("Insufficient space for the two closed-loop runs")
        train(7200, 9600, cmd)
        first, second = (run_repeat(i, cases) for i in (1, 2))
        compare(first, second)
        pairs = [
            {"seed": a["seed"], "shape": a["shape"],
             "repeat_1": a["success"], "repeat_2": b["success"],
             "reason_1": a["reason"], "reason_2": b["reason"]}
            for a, b in zip(first["rows"], second["rows"], strict=True)
        ]
        per_shape = {}
        for shape in SHAPES:
            a, b = (out["by_shape"][shape] for out in (first, second))
            per_shape[shape] = {"n_per_repeat": a["n"], "success": [a["success"], b["success"]],
                                "lifts": [a["stages"].get("lift", 0), b["stages"].get("lift", 0)]}
        counts = dict(Counter(("pass" if p["repeat_1"] else "fail") + "_to_" +
                              ("pass" if p["repeat_2"] else "fail") for p in pairs))
        result = {"step": 9600, "complete_trials": len(pairs)*2, "by_shape": per_shape,
                  "paired_outcomes": counts, "cases": pairs}
        prior = json.loads((R / "validation-7200-paired-summary.json").read_text())
        reference = {x["seed"]: x for x in prior["cases"]}
        gains = Counter()
        for row in pairs:
            old = reference[row["seed"]]
            if old["shape"] != row["shape"]:
                raise ValueError("Comparison changed the evaluation scenes")
            gains[row["shape"]] += (int(row["repeat_1"]) + int(row["repeat_2"])
                                    - int(old["repeat_1"]) - int(old["repeat_2"]))
        result["change_vs_7200"] = dict(gains)
        write_json(R / "validation-9600-paired-summary.json", result)
        log("PAIRED_EVALUATION_COMPLETE", counts, per_shape)

if __name__ == "__main__":
    main()
