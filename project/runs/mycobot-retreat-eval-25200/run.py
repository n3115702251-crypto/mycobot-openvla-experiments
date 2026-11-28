
from collections import Counter,defaultdict
from pathlib import Path
from datetime import datetime
import json, subprocess, time
import evaluate_optix as ev

root=Path(__file__).resolve().parent
run=root.with_name("mycobot-retreat-training-25200")
original=root.with_name("mycobot-expert-filter-v2-continuous")
old_eval=root.with_name("mycobot-21600-eval-sync-render")
stop=run/"STOP"
base_step=25200
target_step=26400

def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ",1)[1].split()[0]!="Z"
    except FileNotFoundError:
        return False

def stopped():
    if stop.exists():
        ev.log("STOP_REQUESTED")
        raise SystemExit

pid=int((run/"run.pid").read_text())
ev.log("AWAITING_TRAINING_CHECKPOINT",target_step,pid)
while alive(pid):
    stopped()
    time.sleep(4)
stopped()
assert "TRAIN_COMPLETE 26400" in (run/"run.log").read_text()
targets=((base_step,original/"checkpoints/step-00025200"),
         (target_step,run/"checkpoints/step-00026400"))
for step,checkpoint in targets:
    for name in ("adapter_model.safetensors","optimizer.pt","random-state.pt","mycobot-policy.json"):
        assert (checkpoint/name).stat().st_size>0
    assert json.loads((checkpoint.parent/f"validation-{step:08d}.json").read_text())["step"]==step
for _ in range(60):
    stopped()
    busy=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
    if not busy:break
    time.sleep(2)
else:raise RuntimeError("GPU remains used after training")
cases=json.loads((root/"cases.json").read_text())
reference=json.loads((old_eval/"acceptance-25200-10/summary.json").read_text())
assert len(cases)==10 and cases[0]["seed"]==1800000
results={}
for step,checkpoint in targets:
    stopped()
    tag=f"acceptance-{step}-10"
    report=ev.evaluate(tag,checkpoint,cases,workers=1)
    render=(root/tag/"worker-0/isaac.log").read_text(errors="replace")
    assert "RENDER_QA_PASSED" in render and "Unable to load denoiser weights" not in render
    ev.compare(reference,report)
    rows=[]
    counts=defaultdict(Counter)
    for row in report["rows"]:
        outcome=json.loads(Path(row["episode"]).read_text())["retreat_assessment"]
        assert outcome["placement_success"]==row["success"]
        assert not outcome["full_success"] or outcome["placement_success"]
        rows.append(row|{"retreat":outcome})
        counts[row["shape"]].update(n=1,placement_success=int(outcome["placement_success"]),full_success=int(outcome["full_success"]))
    result={"step":step,
            "placement_success":sum(row["retreat"]["placement_success"] for row in rows),
            "full_success":sum(row["retreat"]["full_success"] for row in rows),
            "by_shape":dict(counts),"rows":rows}
    ev.write_json(root/tag/"retreat-summary.json",result)
    results[step]=result
    ev.log("RETREAT_SCORE",step,result["placement_success"],result["full_success"],len(rows))
comparison={"baseline":results[base_step],"updated":results[target_step]}
ev.write_json(root/"comparison.json",comparison)
ev.log("PAIRED_RETREAT_EVALUATION_COMPLETE",base_step,target_step)
