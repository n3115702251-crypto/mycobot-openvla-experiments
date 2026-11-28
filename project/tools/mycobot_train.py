"""Local, single-GPU BF16 LoRA training on prepared myCobot RLDS episodes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import LoraConfig, PeftModel, get_peft_model

from mycobot_dataset import ACTION_CONVENTION, normalize


ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/openvla-7b"
SPACE_TOKEN_ID = 29871
BINS = np.linspace(-1.0, 1.0, 256)


def load_processor():
    return AutoProcessor.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)


def prompt(instruction: str, state=None):
    instruction = instruction.strip().lower().rstrip(".?!")
    question = f"In: What action should the robot take to {instruction}?"
    if state is not None:
        question += f"\nRobot state: {state}."
    return question + "\nOut:"


def prefix_ids(processor, instruction, state=None):
    ids = processor.tokenizer(prompt(instruction, state), add_special_tokens=True).input_ids
    return ids if ids[-1] == SPACE_TOKEN_ID else [*ids, SPACE_TOKEN_ID]


def make_example(processor, image, instruction, action, stats, state=None):
    tokens = prefix_ids(processor, instruction, state)
    # Same 256 bins and terminal-vocabulary mapping as upstream ActionTokenizer.
    normalized = normalize(action, stats)
    action_ids = (processor.tokenizer.vocab_size - np.digitize(normalized, BINS)).tolist()
    target = action_ids + [processor.tokenizer.eos_token_id]
    return {
        "input_ids": torch.tensor(tokens + target, dtype=torch.long),
        "labels": torch.tensor([-100] * len(tokens) + target, dtype=torch.long),
        "pixel_values": processor.image_processor.apply_transform(image.convert("RGB")),
    }


def collate(examples, pad_id, device):
    ids = pad_sequence([x["input_ids"] for x in examples], batch_first=True, padding_value=pad_id)
    labels = pad_sequence([x["labels"] for x in examples], batch_first=True, padding_value=-100)
    lengths = torch.tensor([len(x["input_ids"]) for x in examples])
    attention = torch.arange(ids.shape[1])[None, :] < lengths[:, None]
    return {
        "input_ids": ids.to(device), "labels": labels.to(device), "attention_mask": attention.to(device),
        "pixel_values": torch.stack([x["pixel_values"] for x in examples]).to(device=device, dtype=torch.bfloat16),
    }


def read_manifest(path):
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata["action_convention"] != ACTION_CONVENTION:
        raise ValueError("Dataset action contract changed")
    return metadata


def training_steps(metadata, seed, repeat):
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import tensorflow_datasets as tfds
    builder = tfds.builder_from_directory(metadata["tfds_dir"])
    data = builder.as_dataset(split="train", shuffle_files=False)
    data = data.flat_map(lambda episode: episode["steps"])
    data = data.filter(lambda step: tf.logical_not(step["is_terminal"]))
    if repeat:
        data = data.shuffle(1024, seed=seed, reshuffle_each_iteration=True).repeat()
    options = tf.data.Options()
    options.threading.private_threadpool_size = 4
    data = data.with_options(options).prefetch(2)
    yield from tfds.as_numpy(data)


def load_base(device):
    return AutoModelForVision2Seq.from_pretrained(
        str(MODEL), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="sdpa", trust_remote_code=True, local_files_only=True,
    ).to(device)


def save_checkpoint(args, model, processor, optimizer, completed, metadata, history_version=None):
    final = args.output / f"step-{completed:08d}"
    stage = final.with_name(final.name + ".partial")
    stage.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(stage, safe_serialization=True)
    processor.save_pretrained(stage)
    torch.save({"step": completed, "optimizer": optimizer.state_dict()}, stage / "optimizer.pt")
    (stage / "mycobot-policy.json").write_text(json.dumps({
        "dataset_id": metadata["dataset_id"],
        "action_statistics": metadata["action_statistics"],
        "action_convention": ACTION_CONVENTION,
        "camera": metadata["camera"],
        "dataset_manifest": str(args.dataset.resolve()),
        "base_model": str(MODEL),
        **({"history_version": history_version} if history_version is not None else {}),
    }, indent=2), encoding="utf-8")
    stage.rename(final)
    print("CHECKPOINT", final, flush=True)


def run(args):
    metadata = read_manifest(args.dataset)
    stats = metadata["action_statistics"]
    processor = load_processor()
    steps = training_steps(metadata, args.seed, repeat=not args.cpu_data_check)
    if args.cpu_data_check:
        sample = next(steps)
        example = make_example(processor, Image.fromarray(sample["observation"]["image"]),
                               sample["language_instruction"].decode(), sample["action"], stats)
        assert int(example["labels"].ne(-100).sum()) == 8
        assert example["pixel_values"].ndim == 3 and torch.isfinite(example["pixel_values"]).all()
        assert torch.all(example["input_ids"][-8:-1] < processor.tokenizer.vocab_size)
        print("OPENVLA_CPU_INPUT_OK", tuple(example["pixel_values"].shape), len(example["input_ids"]))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for BF16 LoRA")
    if metadata["camera"].get("version") == "synthetic-smoke":
        raise ValueError("Training requires captured episodes")
    if args.steps <= 0 or args.micro_batch <= 0 or args.accumulate <= 0 or args.save_every <= 0:
        raise ValueError("Steps, micro batch, accumulation and save interval must be positive")
    if not args.profile_only:
        args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda", 0)
    model = load_base(device)
    model.config.use_cache = False
    completed = 0
    if args.resume:
        saved = json.loads((args.resume / "mycobot-policy.json").read_text())
        if saved["action_statistics"] != stats or saved["camera"] != metadata["camera"]:
            raise ValueError("Checkpoint camera or action statistics differ from dataset")
        model = PeftModel.from_pretrained(model, str(args.resume), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=32, lora_alpha=16, lora_dropout=0.0,
                                                target_modules="all-linear", bias="none"))
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    if args.resume:
        saved_state = torch.load(args.resume / "optimizer.pt", map_location=device, weights_only=True)
        optimizer.load_state_dict(saved_state["optimizer"])
        completed = saved_state["step"]
    print("TRAIN_START", torch.cuda.get_device_name(), args.micro_batch, args.accumulate, flush=True)
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    for offset in range(1, args.steps + 1):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.accumulate):
            examples = []
            for _ in range(args.micro_batch):
                sample = next(steps)
                examples.append(make_example(processor, Image.fromarray(sample["observation"]["image"]),
                                             sample["language_instruction"].decode(), sample["action"], stats))
            batch = collate(examples, pad_id, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            (loss / args.accumulate).backward()
            loss_sum += float(loss.detach())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        step = completed + offset
        print(json.dumps({
            "step": step, "loss": loss_sum / args.accumulate,
            "samples_per_second": args.micro_batch * args.accumulate / (time.monotonic() - start),
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        }), flush=True)
        if not args.profile_only and (step % args.save_every == 0 or offset == args.steps):
            save_checkpoint(args, model, processor, optimizer, step, metadata)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--cpu-data-check", action="store_true")
    parser.add_argument("--profile-only", action="store_true", help="Measure real optimizer steps without writing checkpoints")
    args = parser.parse_args()
    if not (args.cpu_data_check or args.profile_only) and args.output is None:
        parser.error("--output is required for training")
    run(args)
