from pathlib import Path
import json, subprocess, sys, time
w=Path(sys.argv[1])
eval_pid=int(sys.argv[2])
evaluation=w.parent/"9600-matched-10-clean"
while not (evaluation/"summary.json").is_file():
 try:
  if Path(f"/proc/{eval_pid}/stat").read_text().rsplit(")",1)[1].split()[0]=="Z":
   raise RuntimeError("Evaluation stopped before completing the 10 cases")
 except FileNotFoundError:
  raise RuntimeError("Evaluation stopped before completing the 10 cases")
 time.sleep(3)
cmd=sys.argv[3:]
for mode in ("baseline","gated"):
 with (w/f"{mode}.log").open("a") as f:
  p=subprocess.run(cmd+["--output",str(w/mode)]+(["--probe-gate"] if mode=="gated" else []),
     stdout=f,stderr=subprocess.STDOUT,timeout=100)
  if p.returncode!=0:raise RuntimeError((mode,p.returncode))
old,new=(json.loads((w/mode/"probe.json").read_text()) for mode in ("baseline","gated"))
matches=sum(a["rgb_sha256"]==b["rgb_sha256"] for a,b in zip(old["frames"],new["frames"],strict=True))
joints=max(abs(x-y) for a,b in zip(old["frames"],new["frames"],strict=True)
 for key in ("joints","object_m") for x,y in zip(a[key],b[key],strict=True))
out={"exact_matches":matches,"frames":len(old["frames"]),"max_pose_element_delta":joints,
 "baseline_warm_median_s":old["warm_median_s"],"gated_warm_median_s":new["warm_median_s"],
 "baseline_timing":old["timing"],"gated_timing":new["timing"]}
(w/"comparison.json").write_text(json.dumps(out,indent=2))
print(out, flush=True)
