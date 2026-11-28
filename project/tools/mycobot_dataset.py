"""Episode recorder, validation, and RLDS preparation for myCobot grasping."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
from PIL import Image


ACTION_DIM = 7
SPLITS = ("train", "validation", "test")
ACTION_CONVENTION = {
    "frame": "robot_base",
    "translation": "delta metres",
    "rotation": "extrinsic xyz delta radians, left-compose in robot base",
    "gripper": "absolute target: 0 closed, 1 open",
    "recording": "observation before command; last observation has no action",
}


class EpisodeRecorder:
    def __init__(self, root: Path, metadata: dict):
        self.root = root
        self.name = f"{metadata['split']}-{metadata['shape']}-{metadata['seed']}-{uuid4().hex[:8]}"
        self.path = root / (self.name + ".partial")
        self.path.mkdir(parents=True, exist_ok=False)
        self.metadata = metadata
        self.steps = []

    def append(self, rgb, action, timestamp, joints, tcp, terminal=False):
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected uint8 HxWx3 camera RGB")
        filename = f"{len(self.steps):06d}.jpg"
        Image.fromarray(image).save(self.path / filename, quality=95, subsampling=0)
        self.steps.append({
            "image": filename,
            "action": np.asarray(action, dtype=float).tolist(),
            "timestamp": float(timestamp),
            "joints": np.asarray(joints, dtype=float).tolist(),
            "tcp": np.asarray(tcp, dtype=float).tolist(),
            "terminal": bool(terminal),
        })

    def finish(self, success: bool, reason: str):
        record = dict(self.metadata, steps=self.steps, success=success, reason=reason,
                      action_convention=ACTION_CONVENTION)
        (self.path / "episode.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        if success:
            check_episode(self.path / "episode.json")
        result = self.root / self.name
        self.path.rename(result)
        return result


def check_episode(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("split") not in SPLITS or not isinstance(d.get("seed"), int):
        raise ValueError(f"{path}: invalid split or seed")
    if not d.get("instruction") or d.get("action_convention") != ACTION_CONVENTION:
        raise ValueError(f"{path}: missing instruction or incompatible action representation")
    steps = d.get("steps", [])
    if len(steps) < 2 or [s["terminal"] for s in steps] != [False] * (len(steps) - 1) + [True]:
        raise ValueError(f"{path}: exactly one terminal observation is required")
    stamps = np.asarray([s["timestamp"] for s in steps], dtype=float)
    if not np.isfinite(stamps).all() or not np.all(np.diff(stamps) > 0):
        raise ValueError(f"{path}: timestamps must increase")
    resolution = tuple(d["camera"]["resolution_wh"])
    for s in steps:
        for field, width in (("action", ACTION_DIM), ("joints", 6), ("tcp", 7)):
            values = np.asarray(s[field])
            if values.shape != (width,) or not np.isfinite(values).all():
                raise ValueError(f"{path}: invalid {field}")
        if s["action"][6] not in (0.0, 1.0):
            raise ValueError(f"{path}: gripper command must be binary")
        frame = Path(s["image"])
        if frame.name != str(frame) or frame.suffix != ".jpg":
            raise ValueError(f"{path}: unexpected image filename")
        with Image.open(path.parent / frame) as image:
            if image.mode != "RGB" or image.size != resolution:
                raise ValueError(f"{path}: inconsistent camera resolution or format")
            image.verify()
    return d


def stats_for_training(episodes):
    actions = np.asarray([s["action"] for episode in episodes for s in episode["steps"][:-1]], dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
        raise ValueError("No valid training actions")
    q01, q99 = np.quantile(actions, (0.01, 0.99), axis=0)
    constant = np.ptp(actions, axis=0) < 1e-8
    mask = (q99 - q01) >= 1e-8
    mask[6] = False
    constant[6] = False
    return {
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        "mask": mask.tolist(),
        "constant_mask": constant.tolist(),
        "constant_values": actions[0].tolist(),
        "training_actions": len(actions),
    }


def normalize(action, stats):
    action = np.asarray(action, dtype=np.float64)
    q01, q99 = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    mask = np.asarray(stats["mask"], dtype=bool)
    normalized = action.copy()
    normalized[mask] = 2 * (action[mask] - q01[mask]) / (q99[mask] - q01[mask]) - 1
    normalized[np.asarray(stats["constant_mask"], dtype=bool)] = 0
    return np.clip(normalized, -1, 1).astype(np.float32)


def convert(episode_root: Path, output: Path):
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import tensorflow_datasets as tfds
    from tensorflow_datasets.core.utils import gcs_utils

    # The builder uses only local episode files and must never query cloud metadata.
    gcs_utils._is_gcs_disabled = True

    by_split = {split: [] for split in SPLITS}
    seeds = {}
    camera = None
    for p in sorted(episode_root.glob("*/episode.json")):
        if p.parent.name.endswith(".partial"):
            continue
        if not json.loads(p.read_text(encoding="utf-8")).get("success"):
            continue
        d = check_episode(p)
        if d["seed"] in seeds:
            raise ValueError(f"Repeated scenario seed in {p} and {seeds[d['seed']]}")
        seeds[d["seed"]] = p
        if camera is not None and d["camera"] != camera:
            raise ValueError("The dataset must use one versioned camera configuration")
        camera = d["camera"]
        by_split[d["split"]].append((p, d))
    if any(not by_split[k] for k in SPLITS):
        raise ValueError("Prepare successful, disjoint train, validation and test episodes")
    if output.exists():
        raise FileExistsError(f"Use a new dataset output directory: {output}")
    output.mkdir(parents=True)
    width, height = camera["resolution_wh"]
    stats = stats_for_training([d for _, d in by_split["train"]])

    class MycobotPickPlace(tfds.core.GeneratorBasedBuilder):
        VERSION = tfds.core.Version("1.0.0")

        def _info(self):
            features = tfds.features
            return tfds.core.DatasetInfo(builder=self, features=features.FeaturesDict({
                "episode_id": features.Text(),
                "episode_metadata": features.Text(),
                "steps": features.Dataset({
                    "observation": {
                        "image": features.Image(shape=(height, width, 3), encoding_format="jpeg"),
                        "joint_position": features.Tensor(shape=(6,), dtype=np.float32),
                        "tcp_pose": features.Tensor(shape=(7,), dtype=np.float32),
                        "timestamp": np.float64,
                    },
                    "action": features.Tensor(shape=(7,), dtype=np.float32),
                    "language_instruction": features.Text(),
                    "is_first": np.bool_,
                    "is_last": np.bool_,
                    "is_terminal": np.bool_,
                    "reward": np.float32,
                    "discount": np.float32,
                }),
            }))

        def _split_generators(self, dl_manager):
            return {split: self._generate_examples(episodes) for split, episodes in by_split.items()}

        def _generate_examples(self, episodes):
            for p, d in episodes:
                steps = []
                for index, s in enumerate(d["steps"]):
                    last = s["terminal"]
                    steps.append({
                        "observation": {
                            "image": str(p.parent / s["image"]),
                            "joint_position": np.asarray(s["joints"], dtype=np.float32),
                            "tcp_pose": np.asarray(s["tcp"], dtype=np.float32),
                            "timestamp": s["timestamp"],
                        },
                        "action": np.asarray(s["action"], dtype=np.float32),
                        "language_instruction": d["instruction"],
                        "is_first": index == 0,
                        "is_last": last,
                        "is_terminal": last,
                        "reward": float(last),
                        "discount": float(not last),
                    })
                yield p.parent.name, {
                    "episode_id": p.parent.name,
                    "episode_metadata": json.dumps({k: v for k, v in d.items() if k != "steps"}),
                    "steps": steps,
                }

    builder = MycobotPickPlace(data_dir=str(output))
    builder.download_and_prepare()
    metadata = {
        "tfds_dir": str(builder.data_path),
        "counts": {k: len(v) for k, v in by_split.items()},
        "camera": camera,
        "action_convention": ACTION_CONVENTION,
        "dataset_id": "mycobot_pick_place",
        "action_statistics": stats,
    }
    (output / "dataset-manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def smoke_test(output: Path):
    root = output / "episodes"
    for i, split in enumerate(SPLITS):
        rec = EpisodeRecorder(root, {
            "split": split, "seed": i + 1000, "shape": "cube",
            "instruction": "pick up the cube and place it in the marked target area",
            "camera": {"version": "synthetic-smoke", "resolution_wh": [32, 24]},
            "synthetic": True,
        })
        rgb = np.full((24, 32, 3), 80 + i * 25, dtype=np.uint8)
        for step, value in enumerate([0.001, 0.002, 0.003, 0.0] if i == 0 else [0.1, 0.12, 0.14, 0.0]):
            rec.append(rgb, [value, 0, 0, 0, 0, 0, 1.0], step * 0.2,
                       np.zeros(6), [0, 0, 0.1, 1, 0, 0, 0], terminal=step == 3)
        rec.finish(True, "synthetic validation only")
    metadata = convert(root, output / "rlds")
    assert metadata["action_statistics"]["q99"][0] < 0.0031
    import tensorflow_datasets as tfds
    reopened = tfds.builder_from_directory(metadata["tfds_dir"])
    ep = next(iter(reopened.as_dataset(split="train", shuffle_files=False)))
    step = next(iter(ep["steps"]))
    assert tuple(step["observation"]["image"].shape) == (24, 32, 3)
    assert tuple(step["action"].shape) == (7,)
    print("RLDS_CPU_SMOKE_OK", metadata["counts"], metadata["tfds_dir"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test(args.output)
    else:
        if args.episodes is None:
            parser.error("--episodes is required unless --smoke-test is used")
        print(json.dumps(convert(args.episodes.resolve(), args.output.resolve()), indent=2))
