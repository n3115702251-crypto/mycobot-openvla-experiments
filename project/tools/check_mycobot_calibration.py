"""CPU-only calibration validation using the official URDF kinematics."""
import argparse
import itertools
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from mycobot_robot import Arm, GRIPPER_JOINT, make_transform
from mycobot_scene import ROOT, SHAPES, config


def check(cfg):
    calibration = cfg["robot_calibration"]
    for field, length in (("tcp_offset_m", 3), ("tcp_down_rpy_rad", 3), ("home_joints_rad", 6)):
        values = np.asarray(calibration[field], dtype=float)
        if values.shape != (length,) or not np.isfinite(values).all():
            raise ValueError(f"Set the measured calibration field {field}")
    urdf = ROOT / cfg["robot_urdf"]
    gripper = ElementTree.parse(urdf).find(f".//joint[@name='{GRIPPER_JOINT}']/limit")
    lo, hi = float(gripper.get("lower")), float(gripper.get("upper"))
    grip = np.asarray([calibration["gripper_open_rad"], calibration["gripper_closed_rad"]], dtype=float)
    if not np.isfinite(grip).all() or not np.all((lo <= grip) & (grip <= hi)) or abs(grip[0] - grip[1]) < .025:
        raise ValueError(f"Set distinct calibrated open and close values within [{lo}, {hi}] radians")
    arm = Arm(urdf, calibration["tcp_offset_m"])
    home = np.asarray(calibration["home_joints_rad"], dtype=float)
    if not np.all((arm.low <= home) & (home <= arm.high)):
        raise ValueError("Home joint calibration exceeds URDF joint limits")
    down = Rotation.from_euler("xyz", calibration["tcp_down_rpy_rad"])
    failures = []
    cases = 0
    for shape, size in SHAPES.items():
        for x, y in itertools.product((.145, .187), (-.072, -.048, .048, .072)):
            q = home
            for z in (size[2]/2 + .045, size[2]/2):
                cases += 1
                try:
                    q = arm.solve(make_transform([x, y, z], down), q)
                except ValueError as exc:
                    failures.append((shape, x, y, z, str(exc)))
    if failures:
        raise ValueError(f"{len(failures)} of {cases} workspace pose checks failed: {failures[:5]}")
    print("KINEMATICS_PREFLIGHT_OK", cases)


if __name__ == "__main__":
    check(config())
