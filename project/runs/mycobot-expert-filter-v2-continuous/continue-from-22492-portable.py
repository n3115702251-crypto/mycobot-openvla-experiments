
from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import time

run=Path(__file__).resolve().parent
evaluation=run.with_name("mycobot-21600-eval-sync-render")
baseline_dir=run.with_name("mycobot-expert-filter-v2-16800-19200-eval")
output=run/"checkpoints"
stop=run/"STOP-from-22492"
template=json.loads((run/"run.json").read_text())["command"]

def note(*args):
    print(datetime.now().astimezone().isoformat(timespec="seconds"),*args,flush=True)

def checkpoint(step):
    return output/f"step-{step:08d}"

def verified(step):
    try:
        required=("adapter_model.safetensors","optimizer.pt","random-state.pt","mycobot-policy.json")
        return all((checkpoint(step)/name).stat().st_size>0 for name in required) and json.loads((output/f"validation-{step:08d}.json").read_text())["step"]==step
    except (OSError,KeyError,ValueError):
        return False

def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ",1)[1].split()[0]!="Z"
    except FileNotFoundError:
        return False

def gpu_clear():
    for _ in range(60):
        if stop.exists():
            return False
        pids=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
        if not pids:
            return True
        time.sleep(2)
    raise RuntimeError("GPU remains occupied")

def wait_for_21600():
    tag="acceptance-21600-10"
    pid=int((evaluation/f"{tag}.pid").read_text())
    note("WAITING_FOR_EVAL_21600",pid)
    while alive(pid):
        if stop.exists():
            return False
        time.sleep(5)
    if "RENDER_AND_PAIRED_SCENES_VERIFIED" not in (evaluation/f"{tag}.log").read_text():
        raise RuntimeError("21600 evaluation did not complete verification")
    summary=json.loads((evaluation/tag/"summary.json").read_text())
    assert len(summary["rows"])==10
    note("EVAL_21600_VERIFIED",sum(row["success"] for row in summary["rows"]),10)
    return gpu_clear()

def evaluate_24000():
    sys.path.insert(0,str(evaluation))
    import evaluate_optix as ev
    cases=json.loads((evaluation/"cases.json").read_text())
    reference=json.loads((evaluation/"acceptance-21600-10/summary.json").read_text())
    initial=json.loads((baseline_dir/"acceptance-19200-10/summary.json").read_text())
    assert len(cases)==10 and cases[0]["seed"]==1800000
    artifact=Path("/usr/share/nvidia/nvoptix.bin")
    digest=hashlib.sha256()
    with artifact.open("rb") as stream:
        for block in iter(lambda:stream.read(1024**2),b""):
            digest.update(block)
    assert digest.hexdigest()=="d5eacd24c18bda32f0b40d82c6fb2597c6b8fc72294b16a71c22ce164b9c26a2"
    tag="acceptance-24000-10"
    note("VALIDATING_24000",checkpoint(24000))
    result=ev.evaluate(tag,checkpoint(24000),cases,workers=1)
    log=(evaluation/tag/"worker-0/isaac.log").read_text(errors="replace")
    assert "RENDER_QA_PASSED" in log and "Unable to load denoiser weights" not in log
    ev.compare(reference,result)
    ev.compare(initial,result)
    note("EVAL_24000_VERIFIED",sum(x["success"] for x in result["rows"]),10)

def train_next(step,target):
    command=list(template)
    for flag,value in (("--start",checkpoint(step)),("--until",target),("--stop-file",stop)):
        command[command.index(flag)+1]=str(value)
    log_path=run/f"resume-{step}-{target}.log"
    with log_path.open("xb",buffering=0) as log:
        log.write(f"{datetime.now().astimezone().isoformat()} RESUME {step} {target}\n".encode())
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        note("SEGMENT_START",step,target,child.pid)
        if child.wait():
            raise RuntimeError(f"Trainer failed, see {log_path}")
    if verified(target):
        return target
    if stop.exists():
        steps=[int(p.name[5:]) for p in output.glob("step-*") if p.name[5:].isdigit()]
        return max(s for s in steps if verified(s))
    raise RuntimeError(f"No verified checkpoint at step {target}")

step=22492
assert verified(step) and (run/"STOP-live").exists()
preserved=int(sys.argv[1])
note("SUPERVISOR_UPDATED_WAITING_FOR_22800",preserved)
while alive(preserved):
    time.sleep(3)
if verified(22800):
    step=22800
    note("CHECKPOINT_VERIFIED",step)
elif stop.exists():
    steps=[int(p.name[5:]) for p in output.glob("step-*") if p.name[5:].isdigit()]
    step=max(s for s in steps if verified(s))
else:
    raise RuntimeError("Preserved trainer exited before step 22800 was saved")
if wait_for_21600():
    while not stop.exists():
        if shutil.disk_usage(run).free<2*1024**3:
            note("DISK_SPACE_LOW",step)
            break
        step=train_next(step,(step//1200+1)*1200)
        note("CHECKPOINT_VERIFIED",step)
        if step==24000 and not stop.exists():
            if not gpu_clear():break
            evaluate_24000()
            if not gpu_clear():break
note("TRAINING_STOPPED",step)
