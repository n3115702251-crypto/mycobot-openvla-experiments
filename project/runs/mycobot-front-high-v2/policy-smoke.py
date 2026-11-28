from pathlib import Path
import json
import os
import subprocess
import time
import urllib.error
from urllib.request import Request, ProxyHandler, build_opener
PROJECT = Path("/root/autodl-tmp/vla-project")
RUN = Path(__file__).resolve().parent
CHECKPOINT = PROJECT / "checks/front-high-multi-start/gpu-probe/step-00000001"
PORT = 8767
ENV = os.environ | {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "2"}
opener = build_opener(ProxyHandler({}))
url = f"http://127.0.0.1:{PORT}"
episode = next((PROJECT / "data/mycobot-expert-v1/episodes").glob("test-cube-*/episode.json"))
meta = json.loads(episode.read_text())
rgb = (episode.parent / meta["steps"][0]["image"]).read_bytes()
with (RUN / "policy-smoke-server.log").open("x") as log:
    process = subprocess.Popen([str(PROJECT / "envs/openvla/bin/python"), str(PROJECT / "tools/mycobot_policy.py"),
                                "--checkpoint", str(CHECKPOINT), "--port", str(PORT)],
                               stdout=log, stderr=subprocess.STDOUT, env=ENV, cwd=PROJECT)
    try:
        for _ in range(90):
            if process.poll() is not None:
                raise RuntimeError(f"Policy exited {process.returncode}")
            try:
                with opener.open(url + "/health", timeout=2) as response:
                    assert json.load(response)["camera"] == meta["camera"]
                break
            except urllib.error.URLError:
                time.sleep(1)
        else:
            raise TimeoutError("Policy not ready")
        request = Request(url + "/action", rgb, headers={"Content-Type": "image/jpeg",
                          "X-Instruction": meta["instruction"]})
        start = time.monotonic()
        try:
            with opener.open(request, timeout=60) as response:
                action = json.load(response)["action"]
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read().decode()) from exc
        assert len(action) == 7
        print("POLICY_INPUT_OUTPUT_OK", action, "seconds", round(time.monotonic() - start, 3), flush=True)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
