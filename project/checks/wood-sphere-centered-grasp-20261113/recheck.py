from pathlib import Path
import os,signal,subprocess,time

r=Path("/root/autodl-tmp/vla-project")
out=Path(__file__).resolve().parent
replay=r/"data/mycobot-advanced-180-20261112/yellow-rule-replay"
old=int((out/"pilot.pid").read_text())
def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ",1)[1][0]!="Z"
    except FileNotFoundError:
        return False
while alive(old):
    time.sleep(2)
cmd=[str(r/"tools/collect_mycobot.sh"),"--config",str(r/"configs/mycobot-collection-wood-sphere.json"),
    "--shape","sphere","--split","train","--appearance","everyday","--seed","680039",
    "--output",str(out/"recheck"),"--replay-manifest",str(out/"manifest.json")]
with (out/"recheck.log").open("x") as log:
    proc=subprocess.Popen(cmd,cwd=r,env=os.environ|{"MYCOBOT_KIT_THREADS":"4","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
        stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    try:
        code=proc.wait(timeout=210)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGTERM)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
        code="timeout"
print("WOOD PILOT EXIT",code,flush=True)
with (replay/"run.log").open("a") as log:
    proc=subprocess.Popen(["python3",str(replay/"replay.py")],stdin=subprocess.DEVNULL,
                         stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(replay/"replay.pid").write_text(str(proc.pid)+chr(10))
print("YELLOW REPLAY RESUMED",proc.pid,flush=True)
