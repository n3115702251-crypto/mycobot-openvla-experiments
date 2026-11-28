from collections import Counter
from math import dist
from pathlib import Path
import json, statistics, sys

root=Path(__file__).resolve().parent
base=root.parents[2]/"runs/mycobot-formal-180-rim-20261114"
cases=json.loads((root/"matched-10-cases.json").read_text())
expected={c["seed"]:c for c in cases}
assert len(expected)==10 and 1803002 not in expected
groups={}
for step in (4800,7200,9600):
    folder=root/f"{step}-matched-10-clean"
    if not (folder/"summary.json").exists():continue
    plan=json.loads((folder/"plan.json").read_text())
    assert plan["cases"]==cases and plan["renderer"]=="PathTracing-64spp-no-OptiX-1subframe"
    assert plan["checkpoint"].endswith(f"step-{step:08d}")
    before=base/f"validation-{step}-physx-table"
    noisy=json.loads((before/"summary.json").read_text())["rows"]
    old={d["seed"]:d for d in noisy if d["seed"] in expected}
    summary=json.loads((folder/"summary.json").read_text())
    result={}
    for row in summary["rows"]:
        seed=row["seed"]
        f=Path(row["episode"])
        m=json.loads(f.read_text())
        assert seed not in result and seed in expected
        assert m["appearance"]==old[seed]["appearance"]
        assert max(dist(m[key],old[seed][key]) for key in ("start_m","goal_m"))<.0005
        assert abs(sum(x*y for x,y in zip(m["start_object_quat_xyzw"],old[seed]["start_object_quat_xyzw"])))>.99999
        assert m["camera"]["resolution_wh"]==[1280,960]
        assert m["render_contract"]=={"mode":"PathTracing","spp":64,"denoiser_requested":False,"subframes":1}
        frames=[f.parent/x["image"] for x in m["steps"]]
        assert len(frames)==len(set(frames)) and all(p.is_file() for p in frames)
        sizes=[p.stat().st_size for p in frames]
        result[seed]={"shape":row["shape"],"success":row["success"],"reason":row["reason"],
                      "noisy_success":old[seed]["success"],"frames":len(frames),
                      "median_jpeg_bytes":int(statistics.median(sizes)),
                      "above_500kb":sum(size>=500000 for size in sizes),
                      "lift_mm":round(1000*m["validation"]["max_lift_m"],1),
                      "appearance":m["appearance"]["profile"]}
    assert result.keys()==expected.keys()
    print(step,"cleared",sum(d["success"] for d in result.values()),"/ 10",
          "noisy",sum(d["noisy_success"] for d in result.values()),"/ 10",
          "abnormal JPEG screening hits",sum(x["above_500kb"] for x in result.values()),
          "fails",dict(Counter(d["reason"] for d in result.values() if not d["success"])))
    for shape in ("cube","box","cylinder","cylinder-side","sphere"):
        subset=[d for d in result.values() if d["shape"]==shape]
        print(shape,sum(d["success"] for d in subset),"/",len(subset))
    groups[step]=result

if len(groups)==3:
    final=root/"matched-clean-comparison.json"
    final.write_text(json.dumps(groups,indent=2))
    for seed in sorted(expected):
        print(seed,expected[seed]["shape"],[groups[step][seed]["success"] for step in (4800,7200,9600)])
