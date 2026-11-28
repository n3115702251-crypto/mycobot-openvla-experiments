from pathlib import Path
import os,signal,subprocess,time
r=Path("/root/autodl-tmp/vla-project")
d=Path(__file__).resolve().parent
old = int((d / "compare.pid").read_text())
while (stat := Path(f"/proc/{old}/stat")).exists() and stat.read_text().split(") ", 1)[1][0] != "Z":
 time.sleep(1)
for mode,extra in [("direct",["--physics-only"])]:
 cmd=[str(r/"tools/collect_mycobot.sh"),"--config",str(r/"configs/mycobot-collection-advanced-yellow.json"),
      "--shape","box","--split","train","--seed","630110","--appearance","everyday",
      "--count","2","--max-attempts","2","--output",str(d/mode),*extra]
 with (d/f"{mode}.log").open("x") as log:
  print("START",mode,flush=True)
  t=time.monotonic()
  proc=subprocess.Popen(cmd,cwd=r,env=os.environ|{"MYCOBOT_KIT_THREADS":"4","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
        stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
  try:
   status=proc.wait(timeout=110)
  except subprocess.TimeoutExpired:
   os.killpg(proc.pid,signal.SIGTERM)
   try:
    proc.wait(timeout=5)
   except subprocess.TimeoutExpired:
    os.killpg(proc.pid,signal.SIGKILL)
    proc.wait()
   status="timeout"
  print("EXIT",mode,status,round(time.monotonic()-t,1),flush=True)
