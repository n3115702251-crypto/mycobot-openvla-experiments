"""Continue OpenVLA LoRA with observable robot history and transition sampling."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import json
from math import dist
import os
import sys
import time

import numpy as np
from PIL import Image
import torch
from peft import PeftModel

PROJECT = Path("/root/autodl-tmp/vla-project")
sys.path.insert(0, str(PROJECT / "tools"))
from mycobot_history import SUPPORTED_VERSIONS, TRAVEL_VERSION, VERSION, RobotHistory
from mycobot_robot import in_workspace
from mycobot_train import collate, load_base, load_processor, make_example, prefix_ids, read_manifest, save_checkpoint

STAGE_WEIGHTS = {"uniform": .55, "close": .05, "lift": .08, "settle": .04,
                 "transfer": .22, "release": .06}
PLACE_WEIGHTS = {"uniform": .45, "approach": .025, "grasp_descent": .025, "close": .04,
                 "lift": .055, "settle": .02, "transfer": .12, "before_place": .03,
                 "place": .13, "place_lower": .04, "release": .04, "retreat": .025}


@dataclass(frozen=True)
class Sample:
    image: Path
    instruction: str
    state: str
    action: list
    shape: str
    seed: int
    annotated: bool = False


def read_episodes(args, metadata, weights):
    source = args.dataset.resolve().parent.parent / "episodes"
    pools = defaultdict(list)
    validation = []
    counts = Counter()
    dropped = 0
    for file in sorted(source.glob("*/episode.json")):
        if file.parent.name.endswith(".partial"):
            continue
        episode = json.loads(file.read_text())
        split = episode["split"]
        if not episode["success"] or split == "test":
            continue
        if episode["camera"] != metadata["camera"] or episode["action_convention"] != metadata["action_convention"]:
            raise ValueError(f"Wrong camera or actions in {file}")
        counts[split] += 1
        h = RobotHistory(args.history_version)
        samples = []
        safe = []
        for st in episode["steps"][:-1]:
            x,y,z = st["tcp"][:3]
            dx,dy,dz, *rest = st["action"]
            samples.append(Sample(file.parent / st["image"],episode["instruction"],h.observe(z,(x,y)),
                                  st["action"],episode["shape"],episode["seed"],"expert_phase" in st))
            safe.append(in_workspace([x+dx,y+dy,z+dz]))
            h.issued(st["action"][6] >= .5)
        close = next(i for i,s in enumerate(samples) if s.action[6] == 0)
        lift = next(i for i in range(close,len(samples)) if samples[i].action[2] > .008)
        if samples[0].annotated:
            forward = [i for i in range(lift,len(samples))
                       if episode["steps"][i]["expert_phase"] in ("transfer","transfer_via")
                       and np.linalg.norm(samples[i].action[:2]) > .008 and samples[i].action[6] == 0]
        else:
            forward = [i for i in range(lift,len(samples)) if samples[i].action[1] > .008 and samples[i].action[6] == 0]
        transfer = forward[0]
        release = next(i for i in range(transfer,len(samples)) if samples[i].action[6] == 1)
        events = {"preclose": close-1, "close": close, "lift": lift, "settle": transfer-1,
                  "transfer": transfer, "mid": forward[len(forward)//2], "release": release}
        if args.history_version == TRAVEL_VERSION:
            pose = episode["steps"]
            goal = episode["goal_m"]
            place = next(i for i in range(transfer+1,release) if samples[i].action[2]<-.008
                         and pose[i]["tcp"][2]>episode["start_m"][2]+.020
                         and dist(pose[i]["tcp"][:2],goal[:2])<.035)
            approach = next(i for i in range(close) if np.linalg.norm(samples[i].action[:2]) > .008)
            grasp_descent = max(i for i in range(close) if samples[i].action[2] < -.006)
            place_lower = min(range(place+1,release),key=lambda i:samples[i].action[2])
            retreat = next(i for i in range(release,len(samples))
                           if samples[i].action[6]==1 and samples[i].action[2]>.006)
            events.update(approach=approach,grasp_descent=grasp_descent,before_place=place-1,
                          place=place,place_lower=place_lower,retreat=retreat)
        if split == "train":
            pools["uniform"].extend(sample for sample,ok in zip(samples,safe) if ok)
            dropped += sum(not ok for ok in safe)
            for name in weights.keys()-{"uniform"}:
                i = events[name]
                if safe[i]:
                    pools[name].append(samples[i])
        else:
            validation.extend((name,samples[i]) for name,i in events.items())
    if counts != {"train":metadata["counts"]["train"],"validation":metadata["counts"]["validation"]}:
        raise ValueError(f"Split counts differ from manifest: {counts}")
    print("HISTORY_DATA", dict(counts), {k:len(v) for k,v in pools.items()},
          "validation_frames",len(validation),"guard_excluded_actions",dropped,flush=True)
    return pools,validation


def validate(model, processor, rows, stats, key, device):
    hits = Counter()
    details = []
    model.eval()
    with torch.inference_mode():
        for phase,s in rows:
            with Image.open(s.image) as im:
                pixels = processor.image_processor.apply_transform(im.convert("RGB"))
            ids = torch.tensor([prefix_ids(processor,s.instruction,s.state)],device=device)
            action = np.asarray(model.predict_action(input_ids=ids,attention_mask=torch.ones_like(ids),
                               pixel_values=pixels.unsqueeze(0).to(device=device,dtype=torch.bfloat16),
                               unnorm_key=key,do_sample=False,use_cache=True),dtype=float)
            opened = bool(action[6] >= .5)
            expert_xyz = np.asarray(s.action[:3])
            aligned = np.dot(action[:3],expert_xyz) > .5*np.linalg.norm(action[:3])*np.linalg.norm(expert_xyz)
            if s.annotated:
                transfer_ok = (not opened and np.linalg.norm(action[:2]) > .008
                               and np.dot(action[:2],expert_xyz[:2]) > .5*np.linalg.norm(action[:2])*np.linalg.norm(expert_xyz[:2]))
            else:
                transfer_ok = not opened and action[1] > .008
            ok = {
                "approach": opened and aligned and np.linalg.norm(action[:3])>.004,
                "grasp_descent": opened and action[2]<-.005,
                "preclose": opened,
                "close": not opened,
                "lift": not opened and action[2] > .008,
                "settle": not opened,
                "transfer": transfer_ok,
                "mid": transfer_ok,
                "before_place": not opened,
                "place": not opened and action[2] < -.008,
                "place_lower": not opened and action[2] < -.005,
                "release": opened,
                "retreat": opened and action[2] > .005,
            }[phase]
            hits[phase] += int(ok)
            details.append({"phase":phase,"shape":s.shape,"seed":s.seed,"hit":bool(ok),
                            "dy_m":round(float(action[1]),6),"dz_m":round(float(action[2]),6),"open":opened})
    model.train()
    return dict(hits),details


def augment_lateral_dwell(state, extra_steps):
    # A safe lowering action remains valid if the same settled pose is reached late.
    prefix, marker, tail = state.partition("lateral steady ")
    if not marker:
        return state
    ticks, _, rest = tail.partition(" steps")
    return f"{prefix}{marker}{min(4,int(ticks)+extra_steps)} steps{rest}"


def run(args):
    metadata = read_manifest(args.dataset)
    stats = metadata["action_statistics"]
    saved = json.loads((args.start / "mycobot-policy.json").read_text())
    if saved["action_convention"] != metadata["action_convention"]:
        raise ValueError("Starting checkpoint uses a different action convention")
    if args.warm_start:
        if saved.get("history_version") != args.history_version:
            raise ValueError("Warm start requires the same robot history encoding")
    elif any(saved[k]!=metadata[k] for k in ("action_statistics","camera","dataset_id")):
        raise ValueError("Starting checkpoint uses a different training contract")
    weights = PLACE_WEIGHTS if args.history_version == TRAVEL_VERSION else STAGE_WEIGHTS
    pools,validation = read_episodes(args,metadata,weights)
    if args.check_data:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for training")
    if args.steps < 1 or args.micro_batch < 1 or args.save_every < 1:
        raise ValueError("steps, micro-batch and save interval must be positive")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda",0)
    processor = load_processor()
    base = load_base(device)
    base.config.use_cache = False
    key = metadata["dataset_id"]
    base.norm_stats[key] = {"action":{k:stats[k] for k in ("q01","q99","mask")}}
    model = PeftModel.from_pretrained(base,str(args.start),is_trainable=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=args.lr)
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    if not args.profile_only:
        args.output.mkdir(parents=True,exist_ok=True)
    stages, probabilities = zip(*weights.items())
    for step in range(1,args.steps+1):
        begin = time.monotonic()
        selected = rng.choice(stages,args.micro_batch,p=probabilities)
        examples = []
        for name in selected:
            pool = pools[name]
            sample = pool[rng.integers(len(pool))]
            state = sample.state
            if args.history_version == TRAVEL_VERSION and name in ("place", "place_lower", "release", "retreat"):
                state = augment_lateral_dwell(state, int(rng.integers(5)))
            with Image.open(sample.image) as image:
                if args.history_version == TRAVEL_VERSION and rng.random() < .5:
                    gain = rng.uniform(.98,1.02)
                    offset = rng.uniform(-2,2)
                    lut = [max(0,min(255,round(gain*v+offset))) for v in range(256)]
                    image = image.point(lut*3)
                examples.append(make_example(processor,image,sample.instruction,sample.action,stats,state))
        batch = collate(examples,pad_id,device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0)
        optimizer.step()
        torch.cuda.synchronize()
        print(json.dumps({"step":step,"loss":float(loss.detach()),
                          "samples_per_second":args.micro_batch/(time.monotonic()-begin),
                          "peak_reserved_gib":torch.cuda.max_memory_reserved()/1024**3}),flush=True)
        if not args.profile_only and (step % args.save_every == 0 or step == args.steps):
            save_checkpoint(args,model,processor,optimizer,step,metadata,history_version=args.history_version)
            hits,details = validate(model,processor,validation,stats,key,device)
            report = {"step":step,"hits":hits,"cases":details}
            body = json.dumps(report,indent=2)+"\n"
            final = args.output/f"validation-{step:08d}.json"
            temp = final.with_suffix(".json.partial")
            temp.write_text(body)
            temp.replace(final)
            print("VALIDATION",json.dumps({"step":step,"hits":hits}),flush=True)
            key_stages = ("close","lift","transfer","mid","release")
            if args.history_version == TRAVEL_VERSION:
                key_stages += ("approach","grasp_descent","place","place_lower","retreat")
            if step >= 320 and min(hits[k] for k in key_stages) >= 8:
                break


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    cli = ArgumentParser()
    cli.add_argument("--dataset",type=Path,required=True)
    cli.add_argument("--start",type=Path,required=True)
    cli.add_argument("--warm-start",action="store_true",help="Use existing adapter weights with a new camera and action statistics")
    cli.add_argument("--output",type=Path)
    cli.add_argument("--steps",type=int,default=480)
    cli.add_argument("--micro-batch",type=int,default=28)
    cli.add_argument("--save-every",type=int,default=160)
    cli.add_argument("--seed",type=int,default=123)
    cli.add_argument("--lr",type=float,default=1e-4)
    cli.add_argument("--history-version",choices=SUPPORTED_VERSIONS,default=VERSION)
    cli.add_argument("--profile-only",action="store_true")
    cli.add_argument("--check-data",action="store_true")
    args = cli.parse_args()
    if args.output is None and not (args.profile_only or args.check_data):
        cli.error("--output is required for training")
    run(args)
