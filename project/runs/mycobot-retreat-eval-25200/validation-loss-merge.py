
from collections import Counter
from datetime import datetime
from pathlib import Path
import json,time
root=Path.cwd()
pid=int((root/"validation-loss-test-15.pid").read_text())
for _ in range(450):
    try:
        state=Path(f"/proc/{pid}/stat").read_text().split(") ",1)[1].split()[0]
    except FileNotFoundError:
        state=None
    if state in (None,"Z"):break
    time.sleep(2)
else:raise RuntimeError("Held-out validation job did not finish")
assert "VALID_LOSS_ALL_COMPLETE 13" in (root/"validation-loss-test-15.log").read_text()
a=json.loads((root/"validation-losses.json").read_text())
b=json.loads((root/"validation-losses-test-15.json").read_text())
assert a["definition"]==b["definition"] and a["dataset_manifest"]==b["dataset_manifest"]
assert a["episodes"]==b["episodes"]==15 and a["action_frames"]+b["action_frames"]==1570
group={"definition":a["definition"],"dataset_manifest":a["dataset_manifest"],
       "sample_set":"merged30","episodes":30,"action_frames":1570,
       "source_frame_counts":{"validation":a["action_frames"],"heldout15":b["action_frames"]},"results":[]}
old={r["checkpoint"]:r for r in a["results"]}
other={r["checkpoint"]:r for r in b["results"]}
assert old.keys()==other.keys() and len(old)==13
for label,x in old.items():
    y=other[label]
    assert x["path"]==y["path"] and x["by_phase"].keys()==y["by_phase"].keys()
    phases={}
    for phase,d in x["by_phase"].items():
        e=y["by_phase"][phase]
        frames=d["frames"]+e["frames"]
        tokens=d["tokens"]+e["tokens"]
        total=d["total"]+e["total"]
        assert tokens==8*frames
        phases[phase]={"frames":frames,"tokens":tokens,"total":total,"loss":total/tokens}
    overall=sum(q["total"] for q in phases.values())/sum(q["tokens"] for q in phases.values())
    assert sum(q["frames"] for q in phases.values())==1570
    group["results"].append({"checkpoint":label,"path":x["path"],"loss":overall,"by_phase":phases})
    print(label,round(x["loss"],6),round(y["loss"],6),round(overall,6),round(phases["retreat"]["loss"],6),flush=True)
out=root/"validation-losses-merged-30.json"
temp=out.with_suffix(".json.partial")
temp.write_text(json.dumps(group,indent=2)+"\n")
temp.replace(out)
print(datetime.now().astimezone().isoformat(timespec="seconds"),"VALIDATION_MERGE_COMPLETE",len(group["results"]),flush=True)
