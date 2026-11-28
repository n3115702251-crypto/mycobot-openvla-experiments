from pathlib import Path
import json,subprocess,os,time,signal
d=Path(__file__).parent
r=d.parent.parent.parent
old=r/"data/mycobot-advanced-180-20261112"
start=time.monotonic()
while time.monotonic()-start<240:
 p=subprocess.run(["pgrep","-af","[m]ycobot_collect.py"],capture_output=True,text=True)
 if "--shape cylinder-side --split test" not in p.stdout:break
 time.sleep(4)
cmd=[str(r/"tools/collect_mycobot.sh"),"--config",str(d/"flat-config.json"),"--shape","sphere","--split","train",
 "--seed","709000","--appearance","everyday","--replay-manifest",str(d/"flat-manifest.json"),"--output",str(d/"flat")]
with (d/"flat.log").open("x") as f:
 p=subprocess.Popen(cmd,cwd=r,env=os.environ|{"MYCOBOT_KIT_THREADS":"4","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 try:print("EXIT",p.wait(timeout=160),flush=True)
 except subprocess.TimeoutExpired:
  os.killpg(p.pid,signal.SIGTERM);print("TIMEOUT",flush=True)
