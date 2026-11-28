
from pathlib import Path
import json,os,subprocess
here=Path(__file__).resolve().parent
cmd=json.loads((here/"run.json").read_text())["command"]
checkpoint=here/"checkpoints/step-00012000"
def complete(path):
    return all((path/f).is_file() for f in ("adapter_model.safetensors","optimizer.pt","random-state.pt","mycobot-policy.json"))
for attempt in range(2):
    with (here/"training.log").open("a") as dest:
        result=subprocess.run(cmd,stdout=dest,stderr=subprocess.STDOUT).returncode
    if result == 0 and complete(checkpoint) and (here/"checkpoints/validation-00012000.json").is_file():
        print("TRAIN_COMPLETE",checkpoint,flush=True)
        break
    intermediates=[d for d in (here/"checkpoints").glob("step-*") if d != checkpoint and complete(d)]
    if attempt or complete(checkpoint) or not intermediates:
        raise RuntimeError(f"Training exited with {result}, inspect training.log")
    cmd[cmd.index("--start")+1]=str(max(intermediates))
    print("TRAIN_RESUME",cmd[cmd.index("--start")+1],flush=True)
