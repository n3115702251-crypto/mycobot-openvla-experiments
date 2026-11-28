"""Save the GUI-edited camera calibration for reproducible collection."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pxr import Usd

from mycobot_scene import CONFIG, ROOT, camera_info, config


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version", required=True)
    args = cli.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,63}", args.version):
        cli.error("Use a version such as workbench-v1")
    cfg = config()
    stage = Usd.Stage.Open(str(ROOT / cfg["scene"]))
    old = cfg["camera"].get("locked")
    cfg["camera"]["version"] = args.version
    camera = camera_info(stage, cfg)
    optics = [camera[k] for k in ("focal_length", "horizontal_aperture", "vertical_aperture")]
    matrix = np.asarray(camera["usd_camera_to_world"])
    if not np.isfinite(matrix).all() or not all(x > 0 for x in optics):
        raise ValueError("Invalid camera pose or focal settings")
    if old is not None and old["version"] == args.version and old != camera:
        raise ValueError("Camera changed. Use a new version.")
    cfg["camera"].update(confirmed=True, locked=camera)
    calibration_dir = ROOT / "configs/camera-versions"
    calibration_dir.mkdir(exist_ok=True)
    snapshot = calibration_dir / (args.version + ".json")
    if snapshot.exists() and json.loads(snapshot.read_text()) != camera:
        raise ValueError(f"Camera version already exists with different parameters: {snapshot}")
    snapshot.write_text(json.dumps(camera, indent=2) + "\n")
    new = CONFIG.with_suffix(".json.tmp")
    new.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    new.replace(CONFIG)
    print("CAMERA_LOCKED", snapshot)
