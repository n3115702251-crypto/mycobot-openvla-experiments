from pathlib import Path
from collections import Counter
import fcntl,json,os,signal,subprocess,time,shutil

out=Path(__file__).resolve().parent
root=out.parent.parent
episodes=out/"episodes"
episodes.mkdir(exist_ok=True)
lock=(out/"collector.lock").open("w")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
jobs={"sphere":(710000,150),"cylinder-side":(720000,100)}
env=os.environ|{"MYCOBOT_KIT_THREADS":"4","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}

def successes(folder,shape):
    return sum(bool(json.loads(p.read_text())["success"]) for p in folder.glob(f"train-{shape}-[0-9]*/episode.json")
               if not p.parent.name.endswith(".partial"))

def launch(shape,seed,remaining,folder,tag,attempts,balanced):
    cmd=[str(root/"tools/collect_mycobot.sh"),"--config",str(out/"config.json"),
         "--shape",shape,"--split","train","--appearance","everyday","--seed",str(seed),
         "--output",str(folder),"--count",str(remaining),"--max-attempts",str(attempts),
         "--physics-only","--min-free-gb","7"]
    if balanced:cmd.append("--balance-sampling")
    log=out/f"{tag}-{shape}.log"
    with log.open("a") as f:
        p=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    print("START",tag,shape,p.pid,remaining,flush=True)
    return p,log,time.time()

def poll(state):
    p,log,start=state
    rc=p.poll()
    if rc is None and time.time()-max(start,log.stat().st_mtime)>150:
        print("RESTART stalled",p.pid,flush=True)
        os.killpg(p.pid,signal.SIGTERM)
        try:rc=p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            rc=p.wait()
    return rc

pilot=out/"pilot"
for shape,(seed,quota) in jobs.items():
    count=successes(pilot,shape)
    for retry in range(2):
        if count>=2:break
        state=launch(shape,seed-1000,2-count,pilot,"pilot",10,False)
        while poll(state) is None:time.sleep(2)
        count=successes(pilot,shape)
    print("PILOT RESULT",shape,count,flush=True)
    if count<2:raise SystemExit(4)

running={}
for shape,(seed,quota) in jobs.items():
    remaining=quota-successes(episodes,shape)
    if remaining>0:
        running[shape]=(launch(shape,seed,remaining,episodes,"train",remaining*5+20,True),0)
        time.sleep(12)
while running:
    for shape,(state,retry) in list(running.items()):
        rc=poll(state)
        if rc is None:continue
        seed,quota=jobs[shape]
        done=successes(episodes,shape)
        print("EXIT",shape,rc,done,quota,flush=True)
        if done>=quota:
            del running[shape]
        elif retry<2 and shutil.disk_usage(out).free>=7e9:
            remaining=quota-done
            running[shape]=(launch(shape,seed,remaining,episodes,"train",remaining*5+20,True),retry+1)
            time.sleep(12)
        else:
            print("INCOMPLETE",shape,done,quota,flush=True)
            del running[shape]
    time.sleep(3)
print("DONE", {shape:successes(episodes,shape) for shape in jobs},flush=True)
