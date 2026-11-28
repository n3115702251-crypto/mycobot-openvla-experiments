from pathlib import Path
import os,signal,subprocess,time,json
r=Path("/root/autodl-tmp/vla-project")
out=Path(__file__).parent
replay=r/"data/mycobot-advanced-180-20261112/yellow-rule-replay"
previous = int((out.parent / "feedback-expert-20261113-contact" / "compare.pid").read_text())
while (proc_stat := Path(f"/proc/{previous}/stat")).exists() and proc_stat.read_text().split(") ",1)[1][0] != "Z":
    time.sleep(2)
deadline=time.monotonic()+240
while time.monotonic()<deadline:
    status=json.loads((replay/"status.json").read_text()).get("cube",{})
    if status.get("replayed")==status.get("planned")==37:
        break
    time.sleep(4)
pid=int((replay/"replay.pid").read_text())
p=Path(f"/proc/{pid}")
if p.exists() and str(replay/"replay.py").encode() in (p/"cmdline").read_bytes():
    os.kill(pid,signal.SIGSTOP)
    try:
        workers=[]
        for kid in map(int,(p/f"task/{pid}/children").read_text().split()):
            cmd=Path(f"/proc/{kid}/cmdline").read_bytes()
            if not cmd: continue
            assert b"--replay-manifest" in cmd and str(replay/"episodes").encode() in cmd
            workers.append(kid)
        os.kill(pid,signal.SIGTERM)
        for kid in workers:
            try: os.killpg(kid,signal.SIGTERM)
            except ProcessLookupError: pass
    finally:
        try: os.kill(pid,signal.SIGCONT)
        except ProcessLookupError: pass
    time.sleep(.8)
else:
    print("Replay worker had already exited",flush=True)
try:
    cfg=r/"configs/mycobot-collection-feedback-expert.json"
    cases=[
        ("sphere","680039",["--replay-manifest",str(out/"sphere-manifest.json")],230),
    ]
    for shape,seed,extra,timeout in cases:
        print("START",shape,flush=True)
        cmd=[str(r/"tools/collect_mycobot.sh"),"--config",str(cfg),"--shape",shape,
             "--split","train","--appearance","everyday","--seed",seed,
             "--output",str(out/shape),*extra]
        with (out/f"{shape}.log").open("x") as log:
            proc=subprocess.Popen(cmd,cwd=r,env=os.environ|{"MYCOBOT_KIT_THREADS":"4","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            try:
                code=proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
                code="timeout"
        print("EXIT",shape,code,flush=True)
finally:
    with (replay/"run.log").open("a") as log:
        proc=subprocess.Popen(["python3",str(replay/"replay.py")],stdin=subprocess.DEVNULL,
                             stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (replay/"replay.pid").write_text(str(proc.pid)+chr(10))
    print("YELLOW REPLAY RESUMED",proc.pid,flush=True)
