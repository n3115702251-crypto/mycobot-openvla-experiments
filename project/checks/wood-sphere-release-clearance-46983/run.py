from pathlib import Path
import json,os,signal,subprocess,time

r=Path("/root/autodl-tmp/vla-project")
d=Path(__file__).resolve().parent
cases=[("sphere",680039,["--replay-manifest",str(d/"sphere-manifest.json")],240)]
previous = int((d.parent / "wood-sphere-release-compensation-46983" / "pid").read_text())
while True:
    try:
        state = Path(f"/proc/{previous}/stat").read_text().split(") ",1)[1][0]
    except FileNotFoundError:
        break
    if state == "Z":
        break
    time.sleep(2)
for shape,seed,extra,timeout in cases:
    print("START",shape,time.time(),flush=True)
    cmd=[str(r/"tools/collect_mycobot.sh"),"--config",str(d/"config.json"),"--shape",shape,
         "--split","train","--appearance","everyday","--seed",str(seed),"--output",str(d/shape),*extra]
    with (d/f"{shape}.log").open("x") as log:
        proc=subprocess.Popen(cmd,cwd=r,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
            env=os.environ|{"MYCOBOT_KIT_THREADS":"4","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
            start_new_session=True)
        try:
            code=proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            code="timeout"
    results=[]
    for p in sorted((d/shape).glob("*/episode.json")):
        if p.parent.name.endswith(".partial"):continue
        e=json.loads(p.read_text())
        results.append([e["seed"],e["reason"]])
    print("EXIT",shape,code,results,flush=True)
print("DONE",flush=True)
