from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.util
import signal
import sys
import time
r=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("collect_v3",r/"collect-v3.py")
collector=importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)
signal.signal(signal.SIGTERM,lambda *_: collector.STOP.set())
signal.signal(signal.SIGINT,lambda *_: collector.STOP.set())
selected=[b for b in collector.PLAN["batches"] if b["id"] in sys.argv[1:]]
assert len(selected)==len(sys.argv)-1
collector.log("EXTRA_BATCHES_BEGIN", batches=[b["id"] for b in selected])
with ThreadPoolExecutor(max_workers=len(selected)) as pool:
 futures=[pool.submit(collector.collect,b) for b in selected]
 for f in futures:
  f.result()
collector.log("EXTRA_BATCHES_COMPLETE")
