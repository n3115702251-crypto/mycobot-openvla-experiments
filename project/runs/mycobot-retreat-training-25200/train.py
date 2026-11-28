"""Continue OpenVLA LoRA with observable robot history and transition sampling."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import json
from math import cos, dist, pi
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

from prefetch import BatchPreparation, plan_batches, prepare_example

SHAPES = ("cube", "box", "cylinder", "cylinder-side", "sphere")
ROLLING = {"cylinder-side", "sphere"}

STAGE_WEIGHTS = {"uniform": .55, "close": .05, "lift": .08, "settle": .04,
                 "transfer": .22, "release": .06}
PLACE_WEIGHTS = {
    "uniform": .49, "approach": .06, "grasp_descent": .07, "preclose": .04,
    "close": .04, "lift": .05, "settle": .015, "transfer": .065,
    "before_place": .015, "place": .035, "place_lower": .015,
    "release": .015, "retreat_start": .06, "retreat_continue": .03,
}


@dataclass(frozen=True)
class Sample:
    image: Path
    instruction: str
    state: str
    action: list
    shape: str
    seed: int
    annotated: bool = False
    rim: bool = False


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
                                  st["action"],episode["shape"],episode["seed"],"expert_phase" in st,
                                  bool(episode.get("target_rim"))))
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
            transition_pools = {"retreat_start", "retreat_continue"}
            if transition_pools <= weights.keys():
                retreat_steps = [
                    sample for i, sample in enumerate(samples)
                    if i >= release and safe[i]
                    and episode["steps"][i].get("expert_phase") == "retreat"
                    and sample.action[6] >= .5 and sample.action[2] > .003
                ]
                if len(retreat_steps) < 2:
                    raise ValueError(f"Expected both first and later retreat frames in {file}")
                pools["retreat_start"].append(retreat_steps[0])
                pools["retreat_continue"].extend(retreat_steps[1:])
            for name in weights.keys()-{"uniform"}-transition_pools:
                i = events[name]
                # Keep the exact transition and separately sample neighboring actions
                # from the expert's approach, descent, and transport phases.
                indices = {
                    "approach": range(max(0, grasp_descent - 5), grasp_descent),
                    "grasp_descent": range(max(0, close - 5), close),
                    "transfer": forward,
                    "place_lower": range(place + 1, release),
                }.get(name, [i]) if args.history_version == TRAVEL_VERSION else [i]
                for j in indices:
                    a = samples[j].action
                    if not safe[j]:
                        continue
                    if name == "grasp_descent" and (a[6] != 1 or a[2] >= -.001):
                        continue
                    if name == "approach" and (a[6] != 1 or
                                                pose[j].get("expert_phase") != "pregrasp"):
                        continue
                    if name == "place_lower" and a[2] >= -.001:
                        continue
                    pools[name].append(samples[j])
                if i not in indices and safe[i] and name == "approach":
                    pools[name].append(samples[i])
        else:
            validation.extend((name,samples[i]) for name,i in events.items())
    if counts != {"train":metadata["counts"]["train"],"validation":metadata["counts"]["validation"]}:
        raise ValueError(f"Split counts differ from manifest: {counts}")
    print("HISTORY_DATA", dict(counts), {k:len(v) for k,v in pools.items()},
          "validation_frames",len(validation),"guard_excluded_actions",dropped,flush=True)
    return pools,validation


def shape_pools(pools, weights):
    result = {}
    for name in weights:
        grouped = defaultdict(list)
        for sample in pools[name]:
            grouped[(sample.shape, sample.rim)].append(sample)
        expected = {(shape, rim) for shape in SHAPES
                    for rim in ((False, True) if shape in ROLLING else (False,))}
        if grouped.keys() != expected:
            raise ValueError(f"{name} does not cover required shape and rim groups: {grouped.keys()}")
        result[name] = grouped
    return result


def select_group(group, rng):
    shape = SHAPES[rng.integers(len(SHAPES))]
    rim = shape in ROLLING and bool(rng.integers(2))
    return shape, rim


def select_sample(group, rng):
    items = group[select_group(group, rng)]
    return items[rng.integers(len(items))]


class Sampler:
    def __init__(self, groups, rng):
        self.groups = groups
        self.rng = rng
        self.coverage = {}

    def draw(self, stage):
        group = self.groups[stage]
        key = select_group(group, self.rng)
        items = group[key]
        if stage != "uniform":
            return items[self.rng.integers(len(items))]
        order, cursor = self.coverage.get(key, (None, len(items)))
        if cursor == len(items):
            order, cursor = self.rng.permutation(len(items)), 0
        self.coverage[key] = order, cursor + 1
        return items[order[cursor]]

    def save_state(self):
        return {key: (torch.as_tensor(order), cursor) for key, (order, cursor) in self.coverage.items()}

    def restore_state(self, data):
        self.coverage = {key:(order.numpy(), cursor) for key, (order, cursor) in data.items()}


def learning_rate(step, steps, maximum):
    warmup = min(100, max(1, steps // 10))
    if step <= warmup:
        return maximum * (.5 + .5 * step / warmup)
    progress = min(1., (step - warmup) / (steps - warmup))
    return maximum * (.25 + .75 * (1 + cos(pi * progress)) / 2)


def audit_sampler(groups, weights):
    rng = np.random.default_rng(123)
    stages, probabilities = zip(*weights.items())
    draws = 100_000
    stages_seen, shapes_seen, rims_seen = Counter(), Counter(), Counter()
    for stage in rng.choice(stages, draws, p=probabilities):
        sample = select_sample(groups[stage], rng)
        stages_seen[stage] += 1
        shapes_seen[sample.shape] += 1
        rims_seen[(sample.shape, sample.rim)] += 1
    if any(abs(stages_seen[stage] / draws - p) > .008 for stage, p in weights.items()):
        raise ValueError(f"Unexpected stage proportions: {stages_seen}")
    if any(abs(shapes_seen[shape] / draws - .2) > .008 for shape in SHAPES):
        raise ValueError(f"Unexpected shape proportions: {shapes_seen}")
    if any(abs(rims_seen[(shape, True)] / shapes_seen[shape] - .5) > .02 for shape in ROLLING):
        raise ValueError(f"Unexpected rim proportions: {rims_seen}")
    print("SAMPLER_AUDIT", json.dumps({
        "draws": draws, "stage": dict(stages_seen), "shape": dict(shapes_seen),
        "rim": {shape: rims_seen[(shape, True)] for shape in sorted(ROLLING)},
        "pool_sizes": {stage: {f"{shape}/{int(rim)}":len(group)
                        for (shape,rim),group in g.items()} for stage,g in groups.items()}
    }), flush=True)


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
    groups = shape_pools(pools, weights)
    if args.check_data:
        audit_sampler(groups, weights)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for training")
    if args.steps < 1 or args.micro_batch < 1 or args.save_every < 1:
        raise ValueError("steps, micro-batch and save interval must be positive")
    if args.preprocess_workers:
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    sampler = Sampler(groups, rng)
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
    first_step = 1
    if args.resume:
        saved_state = torch.load(args.start / "optimizer.pt", map_location="cpu", weights_only=True)
        if not 0 < saved_state["step"] < (args.until or args.steps):
            raise ValueError("Resume checkpoint step is outside the requested range")
        resume = torch.load(args.start / "random-state.pt", map_location="cpu", weights_only=True)
        if (resume["batch"], resume["lr"], resume["steps"]) != (args.micro_batch, args.lr, args.steps):
            raise ValueError("Resume batch or learning rate differs")
        optimizer.load_state_dict(saved_state["optimizer"])
        rng.bit_generator.state = resume["numpy"]
        saved_dataset = Path(saved["dataset_manifest"]).resolve()
        current_dataset = args.dataset.resolve()
        if saved_dataset == current_dataset:
            sampler.restore_state(resume["sampler"])
        else:
            print("SAMPLER_RESET training dataset changed", saved_dataset, current_dataset, flush=True)
        torch.set_rng_state(resume["cpu"])
        torch.cuda.set_rng_state(resume["cuda"], device)
        first_step = saved_state["step"] + 1
        del saved_state, resume
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    if not args.profile_only:
        args.output.mkdir(parents=True,exist_ok=True)
    stages, probabilities = zip(*weights.items())
    last_step = args.until or args.steps
    if not first_step <= last_step or (last_step > args.steps and not args.extend):
        raise ValueError("Invalid final step for this segment")
    augment = args.history_version == TRAVEL_VERSION
    prepare = partial(prepare_example, processor=processor, stats=stats,
                      make_example=make_example, augment_lateral_dwell=augment_lateral_dwell)

    def next_jobs():
        return plan_batches(stages,probabilities,args.micro_batch,sampler,rng,augment)

    with BatchPreparation(args.preprocess_workers,prepare) as preparation:
        preparation.submit(next_jobs())
        for step in range(first_step,last_step+1):
            begin = before_input = time.monotonic()
            stop_requested = args.stop_file is not None and args.stop_file.exists()
            save_now = not args.profile_only and (stop_requested or step % args.save_every == 0 or step == last_step)
            examples = preparation.take()
            coverage_at_step = sum(cursor for _,cursor in sampler.coverage.values())
            input_wait = time.monotonic() - before_input
            if not save_now and step < last_step:
                preparation.submit(next_jobs())
            batch = collate(examples,pad_id,device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.0)
            lr = args.continuation_lr if args.continuation_lr is not None else learning_rate(step, args.steps, args.lr)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.step()
            torch.cuda.synchronize()
            print(json.dumps({"step":step,"loss":float(loss.detach()),"lr":lr,
                              "samples_per_second":args.micro_batch/(time.monotonic()-begin),
                              "peak_reserved_gib":torch.cuda.max_memory_reserved()/1024**3,
                              "uniform_frames":coverage_at_step, "input_wait_s":input_wait}),flush=True)
            if save_now:
                save_checkpoint(args,model,processor,optimizer,step,metadata,history_version=args.history_version)
                state_path = args.output / f"step-{step:08d}" / "random-state.pt"
                temp_state = state_path.with_suffix(".pt.partial")
                torch.save({"numpy":rng.bit_generator.state, "cpu":torch.get_rng_state(),
                            "cuda":torch.cuda.get_rng_state(device), "batch":args.micro_batch, "lr":args.lr,
                            "steps":args.steps,"sampler":sampler.save_state()}, temp_state)
                temp_state.replace(state_path)
                hits,details = validate(model,processor,validation,stats,key,device)
                report = {"step":step,"hits":hits,"cases":details}
                body = json.dumps(report,indent=2)+"\n"
                final = args.output/f"validation-{step:08d}.json"
                temp = final.with_suffix(".json.partial")
                temp.write_text(body)
                temp.replace(final)
                print("VALIDATION",json.dumps({"step":step,"hits":hits}),flush=True)
                if stop_requested:
                    print("STOP_CHECKPOINT_SAVED", step, flush=True)
                    break
                if step < last_step:
                    preparation.submit(next_jobs())


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    cli = ArgumentParser()
    cli.add_argument("--dataset",type=Path,required=True)
    cli.add_argument("--start",type=Path,required=True)
    cli.add_argument("--warm-start",action="store_true",help="Use existing adapter weights with a new camera and action statistics")
    cli.add_argument("--output",type=Path)
    cli.add_argument("--steps",type=int,default=480)
    cli.add_argument("--until",type=int)
    cli.add_argument("--stop-file",type=Path)
    cli.add_argument("--extend",action="store_true",help="Resume beyond the original schedule at its final learning rate")
    cli.add_argument("--micro-batch",type=int,default=28)
    cli.add_argument("--save-every",type=int,default=160)
    cli.add_argument("--seed",type=int,default=123)
    cli.add_argument("--lr",type=float,default=1e-4)
    cli.add_argument("--continuation-lr", type=float, help="Fixed LR for an explicitly resumed segment")
    cli.add_argument("--history-version",choices=SUPPORTED_VERSIONS,default=VERSION)
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--profile-only",action="store_true")
    cli.add_argument("--check-data",action="store_true")
    cli.add_argument("--preprocess-workers",type=int,default=int(os.environ.get("MYCOBOT_PREPROCESS_WORKERS","6")))
    args = cli.parse_args()
    if not 0 <= args.preprocess_workers <= 12:
        cli.error("Preprocessing workers must be between 0 and 12")
    if args.output is None and not (args.profile_only or args.check_data):
        cli.error("--output is required for training")
    if args.extend and (not args.resume or args.until is None or args.until <= args.steps):
        cli.error("--extend requires a resume beyond the original schedule")
    if args.resume and (args.warm_start or args.profile_only or args.check_data):
        cli.error("--resume requires a training run using the saved camera and action statistics")
    if args.continuation_lr is not None and (not args.resume or not 0 < args.continuation_lr < float("inf")):
        cli.error("--continuation-lr requires resume and a finite positive learning rate")
    run(args)
