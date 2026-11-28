
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import csv, gc, json, math, subprocess, sys, time

root=Path(__file__).resolve().parent
new=root.with_name("mycobot-retreat-training-25200")
old=root.with_name("mycobot-expert-filter-v2-continuous")
project=root.parents[1]
sys.path.insert(0,str(project/"tools"))
import torch
from PIL import Image
from peft import PeftModel
from mycobot_history import RobotHistory
from mycobot_train import collate,load_base,load_processor,make_example,read_manifest

def log(*args):
    print(datetime.now().astimezone().isoformat(timespec="seconds"),*args,flush=True)

def wait_for_checkpoint():
    pid=int((new/"run.pid").read_text())
    log("AWAITING_NEW_26400",pid)
    for _ in range(900):
        p=Path(f"/proc/{pid}/stat")
        if not p.exists() or p.read_text().split(") ",1)[1].split()[0]=="Z":
            break
        time.sleep(2)
    else:raise RuntimeError("Timed out waiting for the new training job")
    assert "TRAIN_COMPLETE 26400" in (new/"run.log").read_text()
    assert not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()

wait_for_checkpoint()
torch.set_num_threads(2)
assert torch.cuda.is_available()
device=torch.device("cuda:0")
original_report=json.loads((root/"validation-losses-merged-30.json").read_text())
targets=[(row["checkpoint"],Path(row["path"])) for row in original_report["results"]]
assert len(targets)==13 and len({p for _,p in targets})==13
configs=[json.loads((p/"mycobot-policy.json").read_text()) for _,p in targets]
keys=("dataset_manifest","history_version","action_statistics","action_convention","camera","base_model")
assert all(all(c[key]==configs[0][key] for key in keys) for c in configs)
meta=configs[0]
dataset=Path(meta["dataset_manifest"])
manifest=read_manifest(dataset)
processor=load_processor()
pad=processor.tokenizer.pad_token_id
if pad is None:
    pad=processor.tokenizer.eos_token_id
samples=defaultdict(list)
episode_count=0
audit=[]
selected=[]
seen=set()
for ep in sorted((dataset.parent.parent/"episodes").glob("*/episode.json")):
    data=json.loads(ep.read_text())
    split=data["split"]
    if split not in ("validation","test"):continue
    assert data["success"] and data["source"]=="expert" and data["seed"] not in seen
    assert data["camera"]==meta["camera"] and data["action_convention"]==meta["action_convention"]
    seen.add(data["seed"])
    actions=data["steps"][:-1]
    first_close=next(i for i,step in enumerate(actions) if step["action"][6]<.5)
    base=data["start_m"][:2]
    displacement=max(math.dist(step["object_m"][:2],base) for step in actions[:first_close+1])*1000
    centering=math.dist(actions[first_close]["tcp"][:2],actions[first_close]["object_m"][:2])*1000
    flags=[]
    if displacement>=6:flags.append("preclose_object_shift")
    if centering>=8:flags.append("off_center_first_close")
    audit.append({"split":split,"shape":data["shape"],"seed":data["seed"],"kept":not flags,
                  "preclose_peak_mm":round(displacement,4),"first_close_error_mm":round(centering,4),
                  "flags":"+".join(flags),"frames":len(actions)})
    if not flags:selected.append((ep,data))
assert len(audit)==165 and len(selected)==126
counts=Counter((r["split"],r["shape"],"kept" if r["kept"] else "excluded") for r in audit)
with (root/"validation-filter-165.csv").open("x",newline="",encoding="utf-8-sig") as stream:
    records=csv.DictWriter(stream,fieldnames=list(audit[0]))
    records.writeheader()
    records.writerows(audit)
log("FILTER_COMPLETE",len(audit),len(selected),sorted(counts.items()))
for ep,data in selected:
    episode_count+=1
    history=RobotHistory(meta["history_version"])
    for step in data["steps"][:-1]:
        assert not step["terminal"]
        x,y,z=step["tcp"][:3]
        with Image.open(ep.parent/step["image"]) as image:
            sample=make_example(processor,image,data["instruction"],step["action"],meta["action_statistics"],history.observe(z,(x,y)))
        history.issued(step["action"][6]>=.5)
        sample["pixel_values"]=sample["pixel_values"].to(torch.bfloat16)
        assert int(sample["labels"].ne(-100).sum())==8
        samples[step.get("expert_phase","unlabeled")].append(sample)
frame_count=sum(len(phase) for phase in samples.values())
assert episode_count==126 and frame_count==6088
log("VALIDATION_INPUT",episode_count,frame_count,{k:len(v) for k,v in samples.items()})
path=root/"validation-losses-filtered-126.json"
report={"definition":"mean masked action-token cross entropy including EOS",
        "dataset_manifest":str(dataset),"sample_set":"filtered126","episodes":episode_count,
        "action_frames":frame_count,"source_episodes":165,"excluded_episodes":39,
        "filter":{"preclose_xy_displacement_mm":6,"first_close_xy_error_mm":8},
        "audit":"validation-filter-165.csv","results":[]}
batch_size=56
for label,path_ck in targets:
    log("VALID_LOSS_START",label)
    base=load_base(device)
    base.config.use_cache=False
    base.norm_stats[meta["dataset_id"]]={"action":{k:meta["action_statistics"][k] for k in ("q01","q99","mask")}}
    model=PeftModel.from_pretrained(base,str(path_ck),is_trainable=False)
    model.eval()
    totals={}
    with torch.inference_mode(), torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        for phase,group in sorted(samples.items()):
            accum=0.
            tokens=0
            offset=0
            while offset<len(group):
                section=group[offset:offset+batch_size]
                try:
                    batch=collate(section,pad,device)
                    result=model(**batch)
                    mean=float(result.loss)
                except torch.OutOfMemoryError:
                    if batch_size<=28:
                        raise
                    batch=None
                    batch_size=28
                    gc.collect()
                    torch.cuda.empty_cache()
                    log("VALIDATION_BATCH_FALLBACK",batch_size)
                    continue
                if not math.isfinite(mean):
                    raise ValueError(f"Nonfinite loss at {label}/{phase}")
                count=8*len(section)
                accum+=mean*count
                tokens+=count
                offset+=len(section)
                del batch,result
            log("VALID_PHASE_DONE",label,phase,len(group),round(accum/tokens,6))
            totals[phase]={"frames":len(group),"tokens":tokens,"total":accum,"loss":accum/tokens}
    overall=sum(item["total"] for item in totals.values())/sum(item["tokens"] for item in totals.values())
    report["results"].append({"checkpoint":label,"path":str(path_ck),"loss":overall,"by_phase":totals})
    temp=path.with_suffix(".json.partial")
    temp.write_text(json.dumps(report,indent=2)+"\n")
    temp.replace(path)
    log("VALID_LOSS_DONE",label,overall,totals["retreat"]["loss"],"batch",batch_size,
        "peak_allocated_gib",round(torch.cuda.max_memory_allocated()/1024**3,2))
    del model,base
    gc.collect()
    torch.cuda.empty_cache()
log("VALID_LOSS_ALL_COMPLETE",len(report["results"]))
