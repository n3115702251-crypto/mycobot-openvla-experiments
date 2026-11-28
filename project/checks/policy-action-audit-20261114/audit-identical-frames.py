from pathlib import Path
from collections import defaultdict
import json, math, sys
from functools import lru_cache
from uuid import uuid4

import numpy as np
from PIL import Image
import torch
from peft import PeftModel

P=Path.cwd()
R=P/"runs/mycobot-formal-180-rim-20261114"
sys.path.insert(0,str(P/"tools"))
from mycobot_history import RobotHistory
from mycobot_train import load_base, load_processor, prefix_ids
from mycobot_robot import in_workspace

cases = {
  1801001: ("wrist", {7200:[0,4,8,12,16,18],9600:[0,4,8,12,16,20,21]}),
  1803002: ("wrist", {7200:[0,4,8,12,16,19],9600:[0,4,8,12,16,18]}),
  1800003: ("transport", {7200:[20,24,28,32],9600:[19,20,25,29,30,40,59,60,61,64,70,75,80]}),
  1803001: ("release", {7200:[22,25,28,31,34,37],9600:[26,32,37,40,41,45,57,65,66,67]}),
  1803004: ("release", {7200:[46,51,52,53,54,55],9600:[49,53,54,55,56,57]}),
  1804000: ("grasp", {7200:[10,13,14,15,17],9600:[10,13,14,15,17]}),
}

@lru_cache
def get_episode(step,seed):
    p,= (R/f"validation-{step}-physx-table"/"episodes").glob(f"*-{seed}-*/episode.json")
    d=json.loads(p.read_text())
    h=RobotHistory("previous-grip-and-tool-travel-v2")
    hs=[]
    for s in d["steps"][:-1]:
        hs.append(h.observe(s["tcp"][2],s["tcp"][:2]))
        h.issued(s["action"][-1]>=.5)
    return p,d,hs

device=torch.device("cuda:0")
processor=load_processor()
base=load_base(device)
paths={s:R/f"checkpoints/step-{s:08d}" for s in (7200,9600)}
model=PeftModel.from_pretrained(base,str(paths[7200]),adapter_name="s7200").eval()
model.load_adapter(str(paths[9600]),adapter_name="s9600")
n=base.vocab_size
meta=json.loads((paths[7200]/"mycobot-policy.json").read_text())
stats=meta["action_statistics"]
key=meta["dataset_id"]
base.norm_stats[key]={"action":{k:stats[k] for k in ("q01","q99","mask")}}
a, b=np.array(stats["q01"]), np.array(stats["q99"])
mask=np.array(stats["mask"])
def score(picture,instruction,state):
    ids=torch.tensor([prefix_ids(processor,instruction,state)],device=device)
    with torch.inference_mode():
        generated=model.generate(ids,attention_mask=torch.ones_like(ids),pixel_values=picture,
            max_new_tokens=7,do_sample=False,use_cache=True,return_dict_in_generate=True,output_scores=True)
    tokens=generated.sequences[0,ids.shape[1]:].cpu().numpy()
    raw=generated.sequences[0,-7:].cpu().numpy()
    assert len(raw)==7
    idx=np.clip(n-raw-1,0,len(base.bin_centers)-1)
    x=base.bin_centers[idx]
    action=np.where(mask,(x+1)*.5*(b-a)+a,x)
    action[6]=float(action[6]>=.5)
    result={"a":action.tolist(),"valid":len(tokens)==7 and bool(((tokens>=n-256)&(tokens<n)).all()),
       "tokens":tokens.tolist()}
    probs=[]
    for index in (0,1,5,6):
        if index>=len(generated.scores): continue
        s=generated.scores[index][0].float()
        best=torch.topk(s,3)
        probs.append((index,[int(k) for k in best.indices.cpu()], [round(float(v),3) for v in (best.values-s.logsumexp(0)).exp().cpu()]))
    result["top"]=probs
    return result

output=Path(sys.argv[1])
with output.open("x") as stream:
 for seed,(kind,steps) in cases.items():
    for source,ticks in steps.items():
        p,d,hs=get_episode(source,seed)
        for tick in ticks:
            if tick>=len(hs): continue
            s=d["steps"][tick]
            with Image.open(p.parent/s["image"]) as img:
                picture=processor.image_processor.apply_transform(img.convert("RGB")).unsqueeze(0).to(device=device,dtype=torch.bfloat16)
            row={"seed":seed,"kind":kind,"source":source,"tick":tick,"history":hs[tick],
               "stored":s["policy"]["requested_action"],"object_m":s["object_m"],"tcp":s["tcp"][:3],
               "q6":s["joints"][-1], "goal":d["goal_m"]}
            for step in (7200,9600):
                model.set_adapter(f"s{step}")
                row[str(step)]=score(picture,d["instruction"],hs[tick])
            if kind in ("release","transport") and ", tool traveled " in hs[tick]:
                state=hs[tick]
                alternative=state.replace("lateral steady 0 steps","lateral steady 4 steps") if "lateral steady 0 steps" in state else state.replace("lateral steady 4 steps","lateral steady 0 steps")
                if alternative!=state and tick%2==0:
                    row["counterfactual"]={"history":alternative,"9600":score(picture,d["instruction"],alternative)}
            print(json.dumps(row),file=stream,flush=True)
            print("DONE",seed,source,tick,flush=True)
