
from pathlib import Path
import json, os, subprocess, sys
run = Path(__file__).resolve().parent
ev = '/root/autodl-tmp/vla-project/checks/mycobot-render-audit-20261115/no-denoise/equivalent-render-probe-28122'
plan = json.loads((run/"run.json").read_text())
cmd = plan["train_command"]
ckpt = run/"checkpoints/step-00013200"
required = ("adapter_model.safetensors","optimizer.pt","random-state.pt","mycobot-policy.json")
def complete(p):
    return all((p/f).is_file() for f in required)
for attempt in range(2):
    if complete(ckpt) and (run/"checkpoints/validation-00013200.json").is_file():
        break
    with (run/"training.log").open("a") as log:
        code = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=os.environ | {"MYCOBOT_PREPROCESS_WORKERS":"6","OMP_NUM_THREADS":"8"}).returncode
    if code == 0 and complete(ckpt):
        break
    resumable = [p for p in (run/"checkpoints").glob("step-*") if complete(p) and p != ckpt]
    if not resumable or complete(ckpt) or attempt:
        raise RuntimeError(f"Training exited {code}. See training.log.")
    cmd[cmd.index("--start")+1] = str(max(resumable))
    print("TRAIN_RESUME",cmd[cmd.index("--start")+1],flush=True)
assert complete(ckpt)
print("TRAIN_COMPLETE",ckpt,flush=True)
sys.path.insert(0,ev)
import evaluate_optix as evaluator
evaluator.R = run
cases = json.loads((run/"cases-20.json").read_text())
evaluator.evaluate("closed-loop-20",ckpt,cases,workers=1)
