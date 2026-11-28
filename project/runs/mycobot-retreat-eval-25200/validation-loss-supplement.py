
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import gc, json, math, subprocess, sys, time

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

priority_pid=int((root/"validation-loss.pid").read_text())
log("WAITING_FOR_PRIORITY_LOSSES",priority_pid)
for _ in range(600):
    try:
        state=Path(f"/proc/{priority_pid}/stat").read_text().split(") ",1)[1].split()[0]
    except FileNotFoundError:
        state=None
    if state in (None,"Z"):
        break
    time.sleep(2)
else:raise RuntimeError("Priority loss calculation did not finish")
assert "VALID_LOSS_ALL_COMPLETE 5" in (root/"validation-loss.log").read_text()
wait_for_checkpoint()
torch.set_num_threads(2)
assert torch.cuda.is_available()
device=torch.device("cuda:0")
early=root.with_name("mycobot-expert-filter-v2-16800")
targets=[
    ("15600",early/"checkpoints/step-00015600"),
    ("16800",early/"checkpoints/step-00016800"),
    ("18000",old/"checkpoints/step-00018000"),
    ("20400",old/"checkpoints/step-00020400"),
    ("22492",old/"checkpoints/step-00022492"),
    ("22800",old/"checkpoints/step-00022800"),
    ("24000",old/"checkpoints/step-00024000"),
    ("26944",old/"checkpoints/step-00026944")]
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
for ep in sorted((dataset.parent.parent/"episodes").glob("*/episode.json")):
    data=json.loads(ep.read_text())
    if data["split"]!="validation":continue
    assert data["success"] and data["camera"]==meta["camera"] and data["action_convention"]==meta["action_convention"]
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
assert episode_count==manifest["counts"]["validation"]==15 and frame_count==752
log("VALIDATION_INPUT",episode_count,frame_count,{k:len(v) for k,v in samples.items()})
path=root/"validation-losses.json"
report=json.loads(path.read_text())
assert report["dataset_manifest"]==str(dataset) and report["episodes"]==episode_count and report["action_frames"]==frame_count
assert len(report["results"])==5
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
