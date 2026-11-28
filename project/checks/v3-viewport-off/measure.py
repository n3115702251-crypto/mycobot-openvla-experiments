from pathlib import Path
import json,os,subprocess,time
project=Path("/root/autodl-tmp/vla-project")
root=Path(__file__).resolve().parent
for mode in ("camera_only", "continuous"):
 out=root/mode
 log=root/(mode+".log")
 env=os.environ | {"MYCOBOT_KIT_THREADS":"4","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                   "MYCOBOT_RENDER_ON_CAPTURE": "0", "MYCOBOT_DISABLE_VIEWPORT": "1" if mode=="camera_only" else "0"}
 cmd=[str(project/"tools/collect_mycobot.sh"),"--split","train","--shape","cube","--seed","10000",
      "--appearance","nominal","--count","2","--max-attempts","2","--output",str(out)]
 start=time.monotonic()
 with log.open("x") as stream:
  proc=subprocess.Popen(cmd,cwd=project,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   rc=proc.wait(timeout=170)
  except subprocess.TimeoutExpired:
   import signal
   os.killpg(proc.pid,signal.SIGTERM)
   proc.wait(timeout=15)
   rc="timeout"
 rows=list(out.glob("*/episode.json"))
 print(json.dumps({"mode":mode,"wall_seconds":round(time.monotonic()-start,2),"rc":rc,
                   "successful":sum(json.loads(f.read_text())["success"] for f in rows)}),flush=True)
