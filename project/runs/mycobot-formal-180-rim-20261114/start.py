import json, os, subprocess, time
from pathlib import Path
r=Path(__file__).resolve().parent
cmd=json.loads((r/"run.json").read_text())["command"]
print("DATA_CHECK_START",flush=True)
with (r/"check-data.log").open("x") as log:
    subprocess.run([*cmd,"--check-data"],stdout=log,stderr=subprocess.STDOUT,check=True)
for _ in range(30):
    v=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader"],text=True)
    if not v.strip(): break
    time.sleep(2)
else:
    raise RuntimeError("The preceding evaluation still occupies GPU memory")
print("TRAINING_START",flush=True)
with (r/"training-00001200.log").open("x") as log:
    subprocess.run([*cmd,"--until","1200","--output",str(r/"checkpoints")],stdout=log,stderr=subprocess.STDOUT,check=True)
print("SEGMENT_COMPLETE 1200",flush=True)
