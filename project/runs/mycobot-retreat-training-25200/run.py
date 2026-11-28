
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
from collections import Counter
import json, os, subprocess, sys
import numpy as np
run=Path(__file__).resolve().parent
sys.path.insert(0,str(run))
import train as t
cmd=json.loads((run/"run.json").read_text())["command"]
manifest=Path(cmd[cmd.index("--dataset")+1])
args=SimpleNamespace(dataset=manifest,history_version=t.TRAVEL_VERSION)
weights=t.PLACE_WEIGHTS
assert abs(sum(weights.values())-1.0)<1e-10
assert {k:weights[k] for k in ("uniform","close","retreat_start","retreat_continue")}=={
    "uniform":.49,"close":.04,"retreat_start":.06,"retreat_continue":.03}
pools,_=t.read_episodes(args,t.read_manifest(manifest),weights)
assert len(pools["retreat_start"])==1061 and len(pools["retreat_continue"])==2551
groups=t.shape_pools(pools,weights)
t.audit_sampler(groups,weights)
rng=np.random.default_rng(25200)
sampler=t.Sampler(groups,rng)
stages,probabilities=zip(*weights.items())
actual_shapes=Counter()
for _ in range(1000):
    for sample,*_ in t.plan_batches(stages,probabilities,28,sampler,rng,True):
        actual_shapes[sample.shape,sample.rim]+=1
assert sum(actual_shapes.values())==28000
for shape in t.SHAPES:
    amount=sum(x for (key,_),x in actual_shapes.items() if key==shape)
    assert abs(amount/28000-.2)<.012,(shape,amount)
    if shape in t.ROLLING:
        assert abs(actual_shapes[shape,True]/amount-.5)<.025
print("ACTUAL_SAMPLER_CHECK",json.dumps({f"{shape}/{int(rim)}":n for (shape,rim),n in actual_shapes.items()}),flush=True)
env=os.environ.copy()
env.pop("CUDA_VISIBLE_DEVICES",None)
assert not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
if (run/"STOP").exists():
    raise SystemExit("Training stopped before start")
log=run/"resume-25200-26400.log"
with log.open("xb",buffering=0) as out:
    out.write(f"{datetime.now().astimezone().isoformat()} RESUME 25200 26400\n".encode())
    child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=env)
    print(datetime.now().astimezone().isoformat(timespec="seconds"),"TRAIN_STARTED",25200,26400,child.pid,flush=True)
    child.wait()
    if child.returncode:
        raise RuntimeError(f"Training failed with exit {child.returncode}")
cp=run/"checkpoints/step-00026400"
report=cp.parent/"validation-00026400.json"
if (run/"STOP").exists() and not report.is_file():
    print("STOPPED_EARLY")
    raise SystemExit
for filename in ("adapter_model.safetensors","optimizer.pt","random-state.pt","mycobot-policy.json"):
    assert (cp/filename).stat().st_size>0
assert json.loads(report.read_text())["step"]==26400
print(datetime.now().astimezone().isoformat(timespec="seconds"),"TRAIN_COMPLETE",26400,flush=True)
