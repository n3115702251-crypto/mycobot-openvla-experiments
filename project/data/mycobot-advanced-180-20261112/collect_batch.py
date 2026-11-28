from collections import Counter
from pathlib import Path
import fcntl
import json
import os
import subprocess

out = Path(__file__).resolve().parent
root = out.parent.parent
episodes = out / "episodes"
logs = out / "logs"
logs.mkdir(exist_ok=True)
lock = (out / "collector.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
quotas = json.loads((out / "quotas.json").read_text())
successes = Counter()
for p in episodes.glob("*/episode.json"):
    if p.parent.name.endswith(".partial"):
        continue
    d = json.loads(p.read_text())
    if d["success"]:
        successes[d["split"], d["shape"]] += 1

for split_index, (split, shapes) in enumerate(quotas.items()):
    for shape_index, (shape, quota) in enumerate(shapes.items()):
        remaining = quota - successes[split, shape]
        if remaining <= 0:
            continue
        seed = 640000 + 1000000 * split_index + 10000 * shape_index
        command = [
            str(root / "tools/collect_mycobot.sh"),
            "--config", str(root / "configs/mycobot-collection-advanced-yellow.json"),
            "--shape", shape, "--split", split, "--appearance", "everyday",
            "--seed", str(seed), "--output", str(episodes),
            "--count", str(remaining), "--max-attempts", str(remaining * 4 + 20),
            "--balance-sampling", "--min-free-gb", "7",
        ]
        print("START", split, shape, remaining, quota, flush=True)
        with (logs / f"{split}-{shape}.log").open("a") as log:
            result = subprocess.run(command, cwd=root, env=os.environ | {"MYCOBOT_KIT_THREADS":"8"},
                                    stdout=log, stderr=subprocess.STDOUT)
        print("EXIT", split, shape, result.returncode, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
print("COMPLETE", flush=True)
