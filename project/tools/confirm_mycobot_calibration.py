"""Confirm the candidate robot calibration after a successful Isaac Sim trial."""
import argparse
import json
from pathlib import Path

from check_mycobot_calibration import check
from mycobot_dataset import check_episode
from mycobot_scene import CONFIG, ROOT, config


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("episode", type=Path)
    args = cli.parse_args()
    path = args.episode.resolve()
    if not path.is_relative_to(ROOT / "checks"):
        cli.error("Use the single-cube commissioning result under the project checks directory")
    cfg = config()
    episode = check_episode(path)
    result = episode["success"] and episode["reason"] == "placed_and_stable"
    if not result or episode["shape"] != "cube" or episode["source"] != "expert":
        raise ValueError("The recorded commissioning cube was not successfully grasped and placed")
    expected = dict(cfg["robot_calibration"])
    expected.pop("confirmed", None)
    observed = dict(episode["robot_calibration"])
    observed.pop("confirmed", None)
    if observed != expected:
        raise ValueError("The calibration changed after the recorded trial")
    check(cfg)
    cfg["robot_calibration"]["confirmed"] = True
    temporary = CONFIG.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    temporary.replace(CONFIG)
    print("SIMULATION_CALIBRATION_CONFIRMED", path)
