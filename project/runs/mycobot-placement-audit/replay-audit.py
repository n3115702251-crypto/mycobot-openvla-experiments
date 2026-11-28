from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
from math import ceil, dist
import os
import subprocess
import threading
import time

P = Path("/root/autodl-tmp/vla-project")
RUN = Path(__file__).resolve().parent
DATA = P/"data/mycobot-expert-160/episodes"
ENV = os.environ | {"MYCOBOT_KIT_THREADS":"8","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2"}
CASES = (("cube",1000000,0),("box",1020000,0),("cylinder",1002000,0),
         ("box",1020100,0),("box",1020100,.002))


def replay(case):
    shape,seed,margin = case
    teacher = json.loads(next(DATA.glob(f"validation-{shape}-{seed}-*/episode.json")).read_text())
    actions = [s["action"] for s in teacher["steps"][:-1]]
    index = 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self.reply({"ready":True,"camera":teacher["camera"],"action_convention":teacher["action_convention"]})

        def do_POST(self):
            nonlocal index
            if self.path != "/action" or self.headers["X-Instruction"] != teacher["instruction"]:
                self.send_error(400)
                return
            self.rfile.read(int(self.headers["Content-Length"]))
            action = actions[index] if index < len(actions) else [0.0]*6+[actions[-1][6]]
            index += 1
            self.reply({"action":action})

    out = RUN/f"replay-{shape}-{seed}-{'projected' if margin else 'strict'}"
    out.mkdir()
    with HTTPServer(("127.0.0.1",0),Handler) as server:
        port=server.server_address[1]
        th=threading.Thread(target=server.serve_forever,daemon=True)
        th.start()
        try:
            args=[str(P/"tools/collect_mycobot.sh"),"--split","validation","--shape",shape,"--seed",str(seed),
                  "--appearance",teacher["appearance"]["profile"],"--output",str(out/"episodes"),
                  "--policy-port",str(port),"--policy-horizon-seconds",str(ceil(teacher["steps"][-1]["timestamp"]+1)),
                  "--policy-floor-margin-m",str(margin)]
            with (out/"collect.log").open("x") as stream:
                rc=subprocess.run(args,cwd=P,env=ENV,stdout=stream,stderr=subprocess.STDOUT,timeout=210).returncode
        finally:
            server.shutdown()
            th.join()
    f=next((out/"episodes").glob("*/episode.json"))
    episode=json.loads(f.read_text())
    assert episode["seed"]==seed and episode["start_m"]==teacher["start_m"] and episode["goal_m"]==teacher["goal_m"]
    aligned=[(x,y) for x,y in zip(teacher["steps"],episode["steps"]) if abs(x["timestamp"]-y["timestamp"])<1e-6]
    result={"shape":shape,"seed":seed,"floor_margin_m":margin,"recorded_actions":len(actions),
            "issued_calls":index,"success":episode["success"],"reason":episode["reason"],"returncode":rc,
            "max_tcp_position_difference_mm":round(1000*max(dist(x["tcp"][:3],y["tcp"][:3]) for x,y in aligned),3),
            "projected_steps":sum(s.get("policy",{}).get("floor_projected",False) for s in episode["steps"]),
            "workspace_stop":episode.get("workspace_stop"),
            "max_lift_cm":round(100*episode["validation"]["max_lift_m"],3),"episode":str(f)}
    print("REPLAY",json.dumps(result)+"\n",end="",flush=True)
    return result


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(replay,CASES))
    stage=RUN/"replay-summary.json.partial"
    stage.write_text(json.dumps({"replays":rows},indent=2)+"\n")
    stage.replace(RUN/"replay-summary.json")
    print("REPLAY_AUDIT_COMPLETE",flush=True)
