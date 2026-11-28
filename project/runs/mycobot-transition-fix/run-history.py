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
START = PROJECT/"runs/mycobot-front-high-160/checkpoints/step-00000551"
PYTHON = PROJECT/"envs/openvla/bin/python"
BASE = [str(PYTHON),str(RUN/"train-history.py"),"--dataset",str(MANIFEST),"--start",str(START)]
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


def main():
    baseline=RUN/"baseline-551-validation/summary.json"
    pid=int((RUN/"baseline-551-validation.pid").read_text())
    while not baseline.is_file():
        state=Path(f"/proc/{pid}/stat")
        if not state.is_file() or state.read_text().rsplit(") ",1)[1].startswith("Z "):
            raise RuntimeError("The baseline evaluation ended without a summary")
        time.sleep(5)
    old=json.loads(baseline.read_text())
    print("BASELINE_READY",json.dumps(old["counts"]),flush=True)
    if any(row["status"]!="complete" for row in old["results"]):
        raise RuntimeError("Baseline evaluation has incomplete trials")
    if all(row["success"] for row in old["results"]):
        print("BASELINE_ALL_SUCCESS",str(START),flush=True)
        return
    plan_path=RUN/"history-training-plan.json"
    out=RUN/"history-checkpoints"
    if plan_path.is_file():
        plan=json.loads(plan_path.read_text())
        chosen=plan["chosen"]
    else:
        total=int(subprocess.check_output(
            ["nvidia-smi","--query-gpu=memory.total","--format=csv,noheader,nounits"],text=True).strip())/1024
        budget=total-3.5
        profiles=[x for b in (28,30) if (x:=profile(b)) is not None]
        viable=[r for r in profiles if r["peak_reserved_gib"]<=budget]
        if not viable:
            low=profile(24)
            if low is None or low["peak_reserved_gib"]>budget:
                raise RuntimeError("No stable training batch fits the VRAM budget")
            profiles.append(low)
            viable.append(low)
        chosen=max(viable,key=lambda r:r["batch"])
        out=RUN/"history-checkpoints"
        plan={"initial_checkpoint":str(START),"dataset":str(MANIFEST),"profiles":profiles,"chosen":chosen,
              "optimizer_steps_max":480,"save_every":160,"learning_rate":0.0001}
        (RUN/"history-training-plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    print("TRAIN_HISTORY",json.dumps(plan),flush=True)
    rc=run([*BASE,"--output",str(out),"--micro-batch",str(chosen["batch"]),"--steps","480"],
           RUN/"history-training.log",4200)
    if rc:
        raise RuntimeError(f"History training failed with {rc}")
    reports=[json.loads(f.read_text()) for f in sorted(out.glob("validation-*.json"))]
    def rank(report):
        h=report["hits"]
        supporting=min(h[k] for k in ("preclose","close","lift","mid","release"))
        return (supporting>=7,h["transfer"],supporting,sum(h.values()),-report["step"])
    best=max(reports,key=rank)
    path=out/f'step-{best["step"]:08d}'
    assert (path/"mycobot-policy.json").is_file()
    (RUN/"selected-checkpoint.json").write_text(json.dumps({
        "checkpoint":str(path),"selected":best,"validated_checkpoints":[{"step":r["step"],"hits":r["hits"]} for r in reports]
    },indent=2)+"\n")
    print("HISTORY_SELECTED",str(path),json.dumps(best["hits"]),flush=True)
    rc=run([sys.executable,str(RUN/"evaluate.py"),"--checkpoint",str(path),"--split","validation",
            "--output",str(RUN/"history-validation")],RUN/"history-validation.log",1700)
    if rc or not (RUN/"history-validation/summary.json").is_file():
        raise RuntimeError(f"History validation failed with {rc}")
    print("HISTORY_CLOSED_LOOP_VALIDATION_COMPLETE",flush=True)


if __name__=="__main__":
    main()
