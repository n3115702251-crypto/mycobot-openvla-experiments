import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from math import dist
import os
import subprocess
import signal
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

PROJECT = Path("/root/autodl-tmp/vla-project")
RUN = Path(__file__).resolve().parent
DATA = PROJECT / "data/mycobot-expert-160/episodes"
cli = argparse.ArgumentParser()
cli.add_argument("--checkpoint", type=Path, required=True)
cli.add_argument("--split", choices=("validation", "test"), required=True)
cli.add_argument("--output", type=Path, required=True)
cli.add_argument("--port", type=int, default=8766)
cli.add_argument("--horizon", type=int, default=16)
cli.add_argument("--floor-margin-m", type=float, default=0.0)
choose = cli.add_mutually_exclusive_group()
choose.add_argument("--seeds", type=int, nargs="+")
choose.add_argument("--fresh-cases", type=Path)
opts = cli.parse_args()
OUT = opts.output.resolve()
SPLIT = opts.split
PORT = opts.port
HORIZON = opts.horizon
ENV = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "MYCOBOT_KIT_THREADS": "8", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}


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


def stage_times(report):
    times = {}
    first = report["start_m"]
    goal = report["goal_m"]
    for s in report["steps"]:
        if "policy" not in s:
            continue
        data = s["policy"]
        stamp = round(s["timestamp"],3)
        obj = data["object_m"]
        tcp = s["tcp"][:3]
        if dist(tcp[:2],obj[:2]) <= .010 and tcp[2] >= obj[2] + .010:
            times.setdefault("approach",stamp)
        if not s["terminal"] and s["action"][6] == 0:
            times.setdefault("close_command",stamp)
        if obj[2] >= first[2]+.025:
            times.setdefault("lift",stamp)
        if "lift" not in times:
            continue
        if dist(obj[:2],first[:2]) >= .030:
            times.setdefault("carry",stamp)
        if data["inside_goal"] and obj[2] >= goal[2]+.020:
            times.setdefault("above_goal",stamp)
        if "above_goal" in times and data["inside_goal"] and s["action"][2] < -.006:
            times.setdefault("descend_command",stamp)
        if data["inside_goal"] and data["resting"]:
            times.setdefault("resting_in_goal",stamp)
        if "close_command" in times and not s["terminal"] and s["action"][6] == 1:
            times.setdefault("open_command",stamp)
        if "open_command" in times and data["gripper_open"]:
            times.setdefault("gripper_open",stamp)
        if "gripper_open" in times and tcp[2]-obj[2] >= .025:
            times.setdefault("retreat_clearance",stamp)
    if report["success"]:
        times["success"] = round(report["steps"][-1]["timestamp"],3)
    return times


def evaluate(meta):
    shape, seed, profile = meta["shape"], meta["seed"], meta["appearance"]["profile"]
    log = OUT / "logs" / f"{shape}-{seed}-{profile}.log"
    args = [str(PROJECT / "tools/collect_mycobot.sh"), "--shape", shape, "--split", SPLIT,
            "--seed", str(seed), "--appearance", profile, "--output", str(OUT / "episodes"),
            "--count", "1", "--max-attempts", "1", "--policy-port", str(PORT),
            "--policy-horizon-seconds", str(HORIZON), "--policy-floor-margin-m", str(opts.floor_margin_m)]
    print("POLICY_TRIAL_BEGIN", json.dumps(args)+"\n",end="",flush=True)
    begin = time.monotonic()
    with log.open("x") as f:
        process = subprocess.Popen(args, env=ENV, cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            rc = process.wait(timeout=300)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=12)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            rc = "timeout"
    reports = [f for f in (OUT / "episodes").glob(f"{SPLIT}-{shape}-{seed}-*/episode.json")
               if not f.parent.name.endswith(".partial")]
    result = {"shape": shape, "seed": seed, "appearance": profile, "wall_seconds": round(time.monotonic() - begin, 2),
              "log": str(log), "returncode": rc}
    if len(reports) != 1:
        result.update(status="evaluation_error", reports=len(reports))
    else:
        report = json.loads(reports[0].read_text())
        if (report["source"] != "policy" or report["appearance"]["profile"] != profile
                or report["camera"] != meta["camera"]
                or (not opts.fresh_cases and report["appearance"] != meta["appearance"])):
            raise ValueError(f"Trial used a different scenario: {reports[0]}")
        result.update(status="complete", success=report["success"], reason=report["reason"],
                      policy_ik_error=report.get("policy_ik_error"),
                      start_m=report["start_m"], goal_m=report["goal_m"],
                      max_lift_m=report["validation"]["max_lift_m"],
                      final_object_m=report["validation"]["final_object_m"],
                      actions=len(report["steps"])-1, sim_seconds=report["steps"][-1]["timestamp"],
                      workspace_stop=report.get("workspace_stop"),
                      projected_steps=sum(s.get("policy",{}).get("floor_projected",False) for s in report["steps"]),
                      stages=stage_times(report),terminal_state=report["steps"][-1].get("policy"),
                      episode=str(reports[0]))
    print("POLICY_TRIAL_RESULT", json.dumps(result)+"\n",end="",flush=True)
    return result


def main():
    checkpoint = opts.checkpoint.resolve()
    heldout = [json.loads(f.read_text()) for f in sorted(DATA.glob(f"{SPLIT}-*/episode.json"))
               if not f.parent.name.endswith(".partial")]
    heldout = sorted((d for d in heldout if d["success"]), key=lambda d: (d["shape"], d["seed"]))
    if opts.fresh_cases:
        if SPLIT != "test":
            raise ValueError("Fresh cases require the test split")
        camera = json.loads((checkpoint/"mycobot-policy.json").read_text())["camera"]
        cfg = json.loads((PROJECT/"configs/mycobot-collection.json").read_text())
        lo,hi = cfg["seed_ranges"]["test"]
        used = {json.loads(f.read_text())["seed"] for f in DATA.glob("*/episode.json")
                if not f.parent.name.endswith(".partial")}
        cases = json.loads(opts.fresh_cases.read_text())
        if any(c["seed"] in used or not lo<=c["seed"]<=hi or c["appearance"] not in ("nominal","everyday")
               or c["shape"] not in ("cube","box","cylinder") for c in cases):
            raise ValueError("Fresh scenarios must be disjoint, in range, and use known shapes and appearances")
        heldout = [{"shape":c["shape"],"seed":c["seed"],"appearance":{"profile":c["appearance"]},"camera":camera}
                   for c in cases]
    elif opts.seeds:
        heldout = [d for d in heldout if d["seed"] in opts.seeds]
        if len(heldout) != len(set(opts.seeds)):
            raise ValueError("Unknown requested seed in this split")
    if not heldout or len({d["seed"] for d in heldout}) != len(heldout):
        raise ValueError("No evaluation cases, or duplicate seeds")
    counts = Counter(d["shape"] for d in heldout)
    if opts.fresh_cases and (set(counts) != {"box","cube","cylinder"} or len(set(counts.values())) != 1):
        raise ValueError("Expected a balanced fresh evaluation across the three shapes")
    if not opts.seeds and not opts.fresh_cases and counts != {"box":3,"cube":3,"cylinder":3}:
        raise ValueError("Expected nine balanced scenarios")
    (OUT / "logs").mkdir(parents=True, exist_ok=False)
    plan = {"checkpoint":str(checkpoint),"horizon_seconds":HORIZON,"floor_margin_m":opts.floor_margin_m,
            "cases":[{k:d[k] for k in ("shape","seed","appearance","start_m","goal_m") if k in d} for d in heldout]}
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    with (OUT / "policy-server.log").open("x") as log:
        process = subprocess.Popen([str(PROJECT / "envs/openvla/bin/python"), str(PROJECT / "tools/mycobot_policy.py"),
                                    "--checkpoint", str(checkpoint), "--port", str(PORT)],
                                   env=ENV, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
        try:
            await_policy(process, heldout[0]["camera"])
            with ThreadPoolExecutor(max_workers=min(3,len(heldout))) as pool:
                results = list(pool.map(evaluate, heldout))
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
                      "planned": sum(d["shape"]==shape for d in heldout)} for shape in dict.fromkeys(d["shape"] for d in heldout)}
    summary = {"checkpoint":str(checkpoint),"horizon_seconds":HORIZON,"floor_margin_m":opts.floor_margin_m,
               "counts":totals,"results":results}
    temp=OUT/"summary.json.partial"
    temp.write_text(json.dumps(summary,indent=2)+"\n")
    temp.replace(OUT/"summary.json")
    print("POLICY_TEST_COMPLETE", json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()
