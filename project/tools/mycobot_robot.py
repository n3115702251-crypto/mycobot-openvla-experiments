"""myCobot URDF kinematics and the shared base-frame action convention."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ARM_JOINTS = (
    "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3",
    "joint5_to_joint4", "joint6_to_joint5", "joint6output_to_joint6",
)
GRIPPER_JOINT = "gripper_controller"
MIN_TCP_HEIGHT_M = .004
MAX_TCP_HEIGHT_M = .32
MAX_TCP_RADIUS_M = .30


def within_policy_reach(position):
    """Check outer reach. In simulation, PhysX resolves contact with the table."""
    return np.isfinite(position).all() and position[2] <= MAX_TCP_HEIGHT_M and np.linalg.norm(position) <= MAX_TCP_RADIUS_M


def in_workspace(position):
    return MIN_TCP_HEIGHT_M <= position[2] and within_policy_reach(position)


def safe_policy_position(current, requested, max_step, floor_margin):
    """Project a small floor overshoot into the existing workspace."""
    if in_workspace(requested):
        return requested
    if floor_margin <= 0 or not MIN_TCP_HEIGHT_M-floor_margin <= requested[2] < MIN_TCP_HEIGHT_M:
        return None
    bounded = requested.copy()
    bounded[2] = MIN_TCP_HEIGHT_M
    if in_workspace(bounded) and np.linalg.norm(bounded-current) <= max_step + 1e-6:
        return bounded
    return None


def make_transform(xyz, rotation):
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation.as_matrix()
    transform[:3, 3] = xyz
    return transform


def clip_norm(vector, limit):
    vector = np.asarray(vector, dtype=float)
    if not np.isfinite(vector).all() or limit <= 0:
        raise ValueError("Invalid motion limit or action")
    magnitude = np.linalg.norm(vector)
    return vector * min(1, limit / max(magnitude, 1e-12))


class Arm:
    def __init__(self, urdf: Path, tcp_offset):
        xml = ET.parse(urdf).getroot()
        joints_by_child = {j.find("child").get("link"): j for j in xml.findall("joint")}
        chain = []
        link = "gripper_base"
        while link in joints_by_child:
            joint = joints_by_child[link]
            chain.append(joint)
            link = joint.find("parent").get("link")
        self.root_link = link
        self.chain = []
        limits = []
        names = []
        for joint in reversed(chain):
            origin = joint.find("origin")
            xyz = [0, 0, 0] if origin is None else list(map(float, origin.get("xyz", "0 0 0").split()))
            rpy = [0, 0, 0] if origin is None else list(map(float, origin.get("rpy", "0 0 0").split()))
            transform = make_transform(xyz, Rotation.from_euler("xyz", rpy))
            if joint.get("type") == "fixed":
                self.chain.append((transform, None))
                continue
            if joint.get("type") != "revolute":
                raise ValueError("Unexpected non-revolute joint in arm chain")
            names.append(joint.get("name"))
            axis = np.array(list(map(float, joint.find("axis").get("xyz").split())))
            self.chain.append((transform, axis / np.linalg.norm(axis)))
            limit = joint.find("limit")
            limits.append([float(limit.get("lower")), float(limit.get("upper"))])
        if tuple(names) != ARM_JOINTS:
            raise ValueError(f"Unexpected arm joint order: {names}")
        self.low, self.high = np.asarray(limits).T
        self.tcp = make_transform(tcp_offset, Rotation.identity())

    def fk(self, joints):
        current = np.eye(4, dtype=float)
        index = 0
        for origin, axis in self.chain:
            current = current @ origin
            if axis is not None:
                current[:3, :3] = current[:3, :3] @ Rotation.from_rotvec(axis * joints[index]).as_matrix()
                index += 1
        return current @ self.tcp

    def solve(self, goal, current):
        def residual(q):
            pose = self.fk(q)
            position = (pose[:3, 3] - goal[:3, 3]) / 0.02
            rotation = Rotation.from_matrix(goal[:3, :3] @ pose[:3, :3].T).as_rotvec()
            return np.concatenate((position, rotation))
        result = least_squares(residual, np.clip(current, self.low + 1e-7, self.high - 1e-7),
                               bounds=(self.low, self.high), max_nfev=60)
        error = residual(result.x)
        if np.linalg.norm(error[:3]) > 0.10 or np.linalg.norm(error[3:]) > 0.08:
            raise ValueError(f"IK unreachable: {np.linalg.norm(error[:3])*0.02:.4f} m")
        return result.x


def decode_action(current_pose, action, task):
    action = np.asarray(action, dtype=float)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Expected seven finite action values")
    position = current_pose[:3, 3] + clip_norm(action[:3], task["max_translation_m"])
    rpy = clip_norm(action[3:6], task["max_rotation_rad"])
    rotation = Rotation.from_euler("xyz", rpy) * Rotation.from_matrix(current_pose[:3, :3])
    return make_transform(position, rotation), float(action[6] >= 0.5)


def encode_action(current_pose, target_pose, grip):
    delta = target_pose[:3, 3] - current_pose[:3, 3]
    rotation = Rotation.from_matrix(target_pose[:3, :3] @ current_pose[:3, :3].T).as_euler("xyz")
    return np.r_[delta, rotation, float(grip >= 0.5)]


def pose_state(pose):
    quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
    return np.r_[pose[:3, 3], quat[3], quat[:3]]
