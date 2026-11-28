from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
from math import dist
import os
import subprocess
import threading

PROJECT = Path("/root/autodl-tmp/vla-project")
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/"fresh-test"
ENV = os.environ | {"MYCOBOT_KIT_THREADS":"8","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2"}
UP_TICKS = 3
SIDE_TICKS = 2
CONTROL_HZ = 5

def measure(row, intervention):
    original=json.loads(Path(row["episode"]).read_text())
    steps=original["steps"][:-1]
    close=next(i for i,s in enumerate(steps) if s["action"][6]==0)
    onset=close+4
    assert all(steps[i]["action"][6]==0 for i in range(onset,onset+UP_TICKS+SIDE_TICKS))
    next_index=0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, body):
            data=json.dumps(body,allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path!="/health":
                self.send_error(404)
                return
            self.reply({"ready":True,"camera":original["camera"],"action_convention":original["action_convention"]})

        def do_POST(self):
            nonlocal next_index
            if self.path!="/action" or self.headers.get("X-Instruction")!=original["instruction"]:
                self.send_error(400)
                return
            self.rfile.read(int(self.headers["Content-Length"]))
            action=steps[next_index]["action"].copy()
            offset=next_index-onset
            if intervention and 0<=offset<UP_TICKS:
                action[2]=.010
            if intervention and UP_TICKS<=offset<UP_TICKS+SIDE_TICKS:
                action[1]=.012
            next_index+=1
            self.reply({"action":action})

    shape,seed=original["shape"],original["seed"]
    path=ROOT/f'{shape}-{seed}-{"probe" if intervention else "control"}'
    path.mkdir()
    with HTTPServer(("127.0.0.1",0),Handler) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            command=[str(PROJECT/"tools/collect_mycobot.sh"),"--split","test","--shape",shape,"--seed",str(seed),
                     "--appearance",original["appearance"]["profile"],"--output",str(path/"episodes"),
                     "--policy-port",str(server.server_address[1]),"--policy-horizon-seconds","4",
                     "--policy-floor-margin-m",".002"]
            with (path/"collect.log").open("x") as log:
                subprocess.run(command,cwd=PROJECT,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=180)
        finally:
            server.shutdown()
            thread.join()
    files=list((path/"episodes").glob("*/episode.json"))
    if len(files)!=1:
        raise RuntimeError(f"Missing single diagnostic episode at {path}")
    trial=json.loads(files[0].read_text())
    for field in ("camera","appearance","start_m","goal_m"):
        if trial[field]!=original[field]:
            raise RuntimeError(f"Scenario {field} differs for {seed}")
    final=trial["steps"]
    i0,i1,i2=onset,onset+UP_TICKS,onset+UP_TICKS+SIDE_TICKS
    def coords(i):
        t=final[i]
        return t["tcp"][:3],t["policy"]["object_m"]
    if len(final)<=i2:
        result={"shape":shape,"seed":seed,"intervention":intervention,"reason":trial["reason"],
                "workspace_stop":trial.get("workspace_stop"),"episode":str(files[0])}
    else:
        a,b=coords(i0); c,d=coords(i1); f,g=coords(i2)
        result={"shape":shape,"seed":seed,"intervention":intervention,"episode":str(files[0]),
                "probe_start_s":round(final[i0]["timestamp"],3),
                "start_tcp_error_vs_original_mm":round(1000*dist(a,steps[i0]["tcp"][:3]),3),
                "start_object_error_vs_original_mm":round(1000*dist(b,steps[i0]["policy"]["object_m"]),3),
                "tcp_lift_mm":round(1000*(c[2]-a[2]),3),"object_lift_mm":round(1000*(d[2]-b[2]),3),
                "tcp_forward_mm":round(1000*(f[1]-c[1]),3),"object_forward_mm":round(1000*(g[1]-d[1]),3),
                "projected_steps":sum(s.get("policy",{}).get("floor_projected",False) for s in final),
                "workspace_stop":trial.get("workspace_stop"),
                "last_observed_s":round(final[-1]["timestamp"],3)}
    print("MOVEMENT_RESULT "+json.dumps(result),flush=True)
    return result

if __name__=="__main__":
    rows=json.loads((SOURCE/"summary.json").read_text())["results"]
    rows=[row for row in rows if row["seed"] in (2500201,2500301)]
    if len(rows)!=2 or any(r["success"] for r in rows):
        raise RuntimeError("Expected the two failed scenarios")
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs=[executor.submit(measure,row,active) for row in rows for active in (False,True)]
        results=[job.result() for job in jobs]
    tmp=ROOT/"summary.json.partial"
    tmp.write_text(json.dumps({"trials":results},indent=2)+"\n")
    tmp.replace(ROOT/"summary.json")
