from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

PROJECT = Path("/root/autodl-tmp/vla-project")
RUN = Path(__file__).resolve().parent
DATA = PROJECT / "data/mycobot-expert-160/episodes"
OUT = RUN / "policy-test"
PORT = 8766
HORIZON = 16
ENV = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "MYCOBOT_KIT_THREADS": "8", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}


def await_checkpoint():
    pipeline = RUN / "pipeline.log"
    pid = int((RUN / "pipeline.pid").read_text())
    print("WAIT_FOR_FIRST_ROUND", flush=True)
    while True:
        for line in pipeline.read_text(errors="replace").splitlines():
            if line.startswith("FIRST_ROUND_COMPLETE "):
                return Path(line.split(maxsplit=1)[1])
        status = Path(f"/proc/{pid}/stat")
        if not status.exists() or status.read_text().rsplit(") ", 1)[1].startswith("Z "):
            raise RuntimeError("Training worker ended without a final checkpoint")
        time.sleep(5)


def await_policy(process, camera):
    opener = build_opener(ProxyHandler({}))
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError(f"Policy exited {process.returncode}")
        try:
            with opener.open(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                health = json.load(response)
            if not health["ready"] or health["camera"] != camera:
                raise RuntimeError("Wrong camera for evaluation")
            return
        except URLError:
            time.sleep(1)
    raise TimeoutError("Policy did not become ready")


def evaluate(meta):
    shape, seed, profile = meta["shape"], meta["seed"], meta["appearance"]["profile"]
    log = OUT / "logs" / f"{shape}-{seed}-{profile}.log"
    args = [str(PROJECT / "tools/collect_mycobot.sh"), "--shape", shape, "--split", "test",
            "--seed", str(seed), "--appearance", profile, "--output", str(OUT / "episodes"),
            "--count", "1", "--max-attempts", "1", "--policy-port", str(PORT),
            "--policy-horizon-seconds", str(HORIZON)]
    print("POLICY_TRIAL_BEGIN", json.dumps(args), flush=True)
    begin = time.monotonic()
    with log.open("x") as f:
        try:
            rc = subprocess.run(args, env=ENV, cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT,
                                timeout=300).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    reports = [f for f in (OUT / "episodes").glob(f"test-{shape}-{seed}-*/episode.json")
               if not f.parent.name.endswith(".partial")]
    result = {"shape": shape, "seed": seed, "appearance": profile, "wall_seconds": round(time.monotonic() - begin, 2),
              "log": str(log), "returncode": rc}
    if len(reports) != 1:
        result.update(status="evaluation_error", reports=len(reports))
    else:
        report = json.loads(reports[0].read_text())
        if report["source"] != "policy" or report["appearance"] != meta["appearance"] or report["camera"] != meta["camera"]:
            raise ValueError(f"Trial used a different scenario: {reports[0]}")
        result.update(status="complete", success=report["success"], reason=report["reason"],
                      policy_ik_error=report.get("policy_ik_error"),
                      start_m=report["start_m"], goal_m=report["goal_m"],
                      max_lift_m=report["validation"]["max_lift_m"],
                      final_object_m=report["validation"]["final_object_m"],
                      actions=len(report["steps"])-1, sim_seconds=report["steps"][-1]["timestamp"],
                      episode=str(reports[0]))
    print("POLICY_TRIAL_RESULT", json.dumps(result), flush=True)
    return result


def main():
    checkpoint = await_checkpoint()
    heldout = [json.loads(f.read_text()) for f in sorted(DATA.glob("test-*/episode.json"))
               if not f.parent.name.endswith(".partial")]
    heldout = sorted((d for d in heldout if d["success"]), key=lambda d: (d["shape"], d["seed"]))
    if Counter(d["shape"] for d in heldout) != {"box": 3, "cube": 3, "cylinder": 3}:
        raise ValueError("Expected nine held-out scenarios")
    (OUT / "logs").mkdir(parents=True, exist_ok=False)
    plan = {"checkpoint": str(checkpoint), "horizon_seconds": HORIZON,
            "cases": [{k: d[k] for k in ("shape", "seed", "appearance", "start_m", "goal_m")} for d in heldout]}
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    with (OUT / "policy-server.log").open("x") as log:
        process = subprocess.Popen([str(PROJECT / "envs/openvla/bin/python"), str(PROJECT / "tools/mycobot_policy.py"),
                                    "--checkpoint", str(checkpoint), "--port", str(PORT)],
                                   env=ENV, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
        try:
            await_policy(process, heldout[0]["camera"])
            by_shape = [[d for d in heldout if d["shape"] == shape] for shape in ("cube", "box", "cylinder")]
            with ThreadPoolExecutor(max_workers=len(by_shape)) as pool:
                results = [r for group in pool.map(lambda ds: [evaluate(d) for d in ds], by_shape) for r in group]
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    totals = {shape: {"success": sum(r.get("success", False) for r in results if r["shape"] == shape),
                      "completed": sum(r["status"] == "complete" for r in results if r["shape"] == shape),
                      "planned": 3} for shape in ("cube", "box", "cylinder")}
    summary = {"checkpoint": str(checkpoint), "horizon_seconds": HORIZON, "counts": totals, "results": results}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("POLICY_TEST_COMPLETE", json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()
