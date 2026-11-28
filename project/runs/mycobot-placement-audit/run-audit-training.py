from pathlib import Path
import json
import os
import statistics
import subprocess
import sys
import time

PROJECT = Path("/root/autodl-tmp/vla-project")
RUN = Path(__file__).resolve().parent
MANIFEST = PROJECT/"data/mycobot-expert-160/rlds/dataset-manifest.json"
PREVIOUS = PROJECT/"runs/mycobot-transition-fix"
START = PREVIOUS/"history-checkpoints/step-00000480"
PYTHON = PROJECT/"envs/openvla/bin/python"
BASE = [str(PYTHON),str(PREVIOUS/"train-history.py"),"--dataset",str(MANIFEST),"--start",str(START),
        "--history-version","previous-grip-and-tool-travel-v2","--lr","0.00008"]
ENV = os.environ | {"OMP_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"2",
                    "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TF_CPP_MIN_LOG_LEVEL":"3"}


def run(command, log, timeout):
    print("COMMAND",json.dumps(command),str(log),flush=True)
    with log.open("x") as stream:
        return subprocess.run(command,cwd=PROJECT,env=ENV,stdout=stream,stderr=subprocess.STDOUT,
                              timeout=timeout).returncode


def profile(batch):
    log=RUN/f"profile-b{batch}.log"
    rc=run([*BASE,"--profile-only","--steps","4","--micro-batch",str(batch)],log,240)
    content=log.read_text(errors="replace")
    if rc and "CUDA out of memory" in content:
        print("PROFILE_OOM",batch,flush=True)
        return None
    rows=[json.loads(s) for s in content.splitlines() if s.startswith('{"step":')]
    if rc or len(rows)!=4:
        raise RuntimeError(f"Batch {batch} profiling failed, see {log}")
    result={"batch":batch,"peak_reserved_gib":max(x["peak_reserved_gib"] for x in rows),
            "samples_per_second":statistics.median(x["samples_per_second"] for x in rows[1:])}
    print("PROFILE_OK",json.dumps(result),flush=True)
    return result


def score_stage(h):
    core=min(h[k] for k in ("approach","grasp_descent","close","lift","transfer","mid","place","place_lower","release"))
    return (core>=6,min(h["transfer"],h["place"]),core,sum(h.values()))


def complete(path):
    data=json.loads((path/"summary.json").read_text())
    if len(data["results"])!=9 or any(r["status"]!="complete" for r in data["results"]):
        raise RuntimeError(f"Incomplete evaluation at {path}")
    return data


def main():
    audited=json.loads((RUN/"replay-summary.json").read_text())["replays"]
    if not all(r["success"] for r in audited[:3]) or not audited[-1]["success"]:
        raise RuntimeError("The action replay prerequisite failed")
    total=int(subprocess.check_output(
        ["nvidia-smi","--query-gpu=memory.total","--format=csv,noheader,nounits"],text=True).strip())/1024
    budget=total-3.5
    profiles=[x for b in (28,30) if (x:=profile(b)) is not None]
    viable=[r for r in profiles if r["peak_reserved_gib"]<=budget]
    if not viable:
        low=profile(24)
        if low is None or low["peak_reserved_gib"]>budget:
            raise RuntimeError("No stable batch fits the GPU")
        profiles.append(low)
        viable.append(low)
    chosen=max(viable,key=lambda r:r["batch"])
    out=RUN/"placement-checkpoints"
    plan={"initial_checkpoint":str(START),"dataset":str(MANIFEST),"profiles":profiles,"chosen":chosen,
          "optimizer_steps_max":480,"save_every":160,"learning_rate":0.00008,
          "scope":"all phases, descent start weighted, tool travel history and mild RGB variation"}
    (RUN/"training-plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    print("TRAIN_PLACEMENT",json.dumps(plan),flush=True)
    rc=run([*BASE,"--output",str(out),"--micro-batch",str(chosen["batch"]),"--steps","480"],
           RUN/"placement-training.log",3600)
    if rc:
        raise RuntimeError(f"Placement training failed with {rc}")
    reports=[json.loads(f.read_text()) for f in sorted(out.glob("validation-*.json"))]
    top=sorted(reports,key=lambda r:(score_stage(r["hits"]),-r["step"]),reverse=True)[:2]
    print("SHORTLIST",json.dumps(top[0]["hits"]),[r["step"] for r in top],flush=True)

    results=[]
    for rep in top:
        step=rep["step"]
        checkpoint=out/f"step-{step:08d}"
        destination=RUN/f"validation-{step}"
        rc=run([sys.executable,str(RUN/"evaluate.py"),"--checkpoint",str(checkpoint),"--split","validation",
                "--output",str(destination)],RUN/f"validation-{step}.log",1700)
        if rc:
            raise RuntimeError(f"Closed loop validation for {step} failed with {rc}")
        rows=complete(destination)["results"]
        value=(sum(r["success"] for r in rows),sum("resting_in_goal" in r["stages"] for r in rows),
               sum("descend_command" in r["stages"] for r in rows),-step)
        item={"checkpoint":str(checkpoint),"step":step,"selection_scores":value,
              "expert_frame_hits":rep["hits"],"summary":str(destination/"summary.json")}
        print("VALIDATION_CANDIDATE",json.dumps(item),flush=True)
        results.append(item)

    best=max(results,key=lambda r:r["selection_scores"])
    (RUN/"selected-checkpoint.json").write_text(json.dumps({"best":best,"candidates":results},indent=2)+"\n")
    print("PLACEMENT_SELECTED",json.dumps(best),flush=True)
    rc=run([sys.executable,str(RUN/"evaluate.py"),"--checkpoint",best["checkpoint"],"--split","test",
            "--fresh-cases",str(RUN/"fresh-test-plan.json"),"--floor-margin-m",".002",
            "--output",str(RUN/"fresh-test")],RUN/"fresh-test.log",1700)
    if rc:
        raise RuntimeError(f"Fresh evaluation failed with {rc}")
    print("PLACEMENT_AUDIT_COMPLETE",json.dumps(complete(RUN/"fresh-test")["counts"]),flush=True)


if __name__=="__main__":
    main()
