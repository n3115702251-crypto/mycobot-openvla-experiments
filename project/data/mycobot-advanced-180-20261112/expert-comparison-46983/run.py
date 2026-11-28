from pathlib import Path
import json,os,signal,subprocess,time
out=Path(__file__).resolve().parent
root=out.parent.parent.parent
data=out.parent
env=os.environ | {"MYCOBOT_KIT_THREADS":"4","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
seed=min(x["seed"] for x in json.loads((out/"sphere-manifest.json").read_text()))
for variant in ("feedback","original"):
    print("START",variant,flush=True)
    cmd=[str(root/"tools/collect_mycobot.sh"),"--config",str(out/f"{variant}-config.json"),
         "--shape","sphere","--split","train","--appearance","everyday","--seed",str(seed),
         "--output",str(out/variant),"--replay-manifest",str(out/"sphere-manifest.json"),"--min-free-gb","7"]
    for attempt in range(2):
        with (out/f"{variant}.log").open("a") as log:
            proc=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            rc=proc.wait(timeout=800)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try: proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            rc="timeout"
        done=[]
        for p in sorted((out/variant).glob("*/episode.json")):
            if not p.parent.name.endswith(".partial"):
                e=json.loads(p.read_text())
                done.append((e["seed"],e["reason"]))
        print("RESULT",variant,rc,done,flush=True)
        if len(done)==10: break
print("DONE",flush=True)
