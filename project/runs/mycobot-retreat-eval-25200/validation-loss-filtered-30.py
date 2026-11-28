
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import csv, gc, json, math, random, subprocess, sys, time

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
audit_file=root/"validation-filter-165.csv"
with audit_file.open(newline="",encoding="utf-8-sig") as stream:
    audit={int(row["seed"]):row for row in csv.DictReader(stream)}
assert len(audit)==165
eligible={seed for seed,row in audit.items() if row["kept"]=="True"}
assert len(eligible)==126
old_test=set(json.loads((root/"validation-losses-test-15.json").read_text())["episode_seeds"])
previous=set(seed for seed,row in audit.items() if row["split"]=="validation")|old_test
assert len(previous)==30
retained=previous&eligible
assert len(retained)==22
rng=random.Random(25200)
selected=set(retained)
for shape in sorted({row["shape"] for row in audit.values()}):
    retained_count=sum(audit[seed]["shape"]==shape for seed in retained)
    options=sorted(seed for seed in eligible-previous if audit[seed]["shape"]==shape)
    selected.update(rng.sample(options,6-retained_count))
counts=Counter(audit[seed]["shape"] for seed in selected)
assert len(selected)==30 and len(counts)==5 and all(n==6 for n in counts.values())
selected_report=[audit[seed]|{"selection":"retained" if seed in retained else "replacement"} for seed in sorted(selected)]
with (root/"validation-filtered-30-manifest.json").open("x") as stream:
    json.dump(selected_report,stream,indent=2)
log("FILTERED_VALIDATION_SELECTION",len(selected),len(retained),sorted(selected-retained),dict(counts))
for ep in sorted((dataset.parent.parent/"episodes").glob("*/episode.json")):
    data=json.loads(ep.read_text())
    if data["seed"] not in selected:continue
    assert data["split"] in ("validation","test") and data["success"] and data["camera"]==meta["camera"] and data["action_convention"]==meta["action_convention"]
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
assert episode_count==30 and frame_count==sum(int(audit[seed]["frames"]) for seed in selected)
log("VALIDATION_INPUT",episode_count,frame_count,{k:len(v) for k,v in samples.items()})
path=root/"validation-losses-filtered-30.json"
report={"definition":"mean masked action-token cross entropy including EOS",
        "dataset_manifest":str(dataset),"sample_set":"filtered30","episodes":episode_count,
        "action_frames":frame_count,"source_episodes":165,"excluded_episodes":39,"eligible_episodes":126,
        "selection_seed":25200,"episode_seeds":sorted(selected),"retained_previous":len(retained),
        "filter":{"preclose_xy_displacement_mm":6,"first_close_xy_error_mm":8},
        "audit":"validation-filter-165.csv","sample_manifest":"validation-filtered-30-manifest.json","results":[]}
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
            for offset in range(0,len(group),28):
                section=group[offset:offset+28]
                batch=collate(section,pad,device)
                result=model(**batch)
                mean=float(result.loss)
                if not math.isfinite(mean):
                    raise ValueError(f"Nonfinite loss at {label}/{phase}")
                count=8*len(section)
                accum+=mean*count
                tokens+=count
                del batch,result
            totals[phase]={"frames":len(group),"tokens":tokens,"total":accum,"loss":accum/tokens}
    overall=sum(item["total"] for item in totals.values())/sum(item["tokens"] for item in totals.values())
    report["results"].append({"checkpoint":label,"path":str(path_ck),"loss":overall,"by_phase":totals})
    temp=path.with_suffix(".json.partial")
    temp.write_text(json.dumps(report,indent=2)+"\n")
    temp.replace(path)
    log("VALID_LOSS_DONE",label,overall,totals["retreat"]["loss"])
    del model,base
    gc.collect()
    torch.cuda.empty_cache()
log("VALID_LOSS_ALL_COMPLETE",len(report["results"]))
