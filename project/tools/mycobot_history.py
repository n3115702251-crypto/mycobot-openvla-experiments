"""Causal robot state reconstructed from applied commands and observed tool height."""

from collections import deque
from math import atan2, degrees, isfinite, dist

VERSION = "previous-grip-and-tool-height-v1"
TRAVEL_VERSION = "previous-grip-and-tool-travel-v2"
RECOVERY_VERSION = "tool-pose-and-recent-motion-v3"
SUPPORTED_VERSIONS = (VERSION, TRAVEL_VERSION, RECOVERY_VERSION)


class RobotHistory:
    def __init__(self, version=VERSION):
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"Unknown robot history version: {version}")
        self.version = version
        self.close_z = None
        self.close_xy = None
        self.previous_xy = None
        self.lateral_steady = 0
        self.previous_z = None
        self.closed_ticks = 0
        self.recent_xy = deque(maxlen=3)

    def observe(self, z, xy=None, *, tool_rotation=None, wrist_angle=None):
        if self.version == RECOVERY_VERSION:
            if xy is None or tool_rotation is None or wrist_angle is None:
                raise ValueError("Pose history requires TCP position, rotation and wrist angle")
            x, y = map(float, xy)
            axis = tool_rotation[:, 0]
            yaw = degrees(atan2(float(axis[1]), float(axis[0])))
            if not all(isfinite(v) for v in (x, y, z, yaw, wrist_angle)):
                raise ValueError("Non-finite tool state")
            self.previous_xy = (x, y)
            self.previous_z = z
            px, py = self.recent_xy[0] if self.recent_xy else (x, y)
            self.recent_xy.append((x, y))
            grip = "open" if self.close_z is None else "closed"
            lift_mm = 0 if self.close_z is None else round((z - self.close_z) * 1000)
            return (f"gripper command {grip}, tool xyz mm {round(x*1000)} {round(y*1000)} {round(z*1000)}, "
                    f"tool yaw {5*round(yaw/5)} deg, wrist joint {5*round(degrees(wrist_angle)/5)} deg, "
                    f"recent xy mm {2*round((x-px)*500)} {2*round((y-py)*500)}, rise {lift_mm} mm")

        dz = 0.0 if self.previous_z is None else z - self.previous_z
        self.previous_z = z
        if self.version == TRAVEL_VERSION:
            if xy is None:
                raise ValueError("Tool travel history requires XY coordinates")
            xy = tuple(map(float, xy))
            dxy = 0.0 if self.previous_xy is None else dist(xy, self.previous_xy)
            self.previous_xy = xy
        if self.close_z is None:
            return "previous gripper command open"
        motion = "rising" if dz > .003 else "lowering" if dz < -.003 else "steady"
        height_cm = max(-2, min(8, round((z - self.close_z) * 100)))
        if self.version == TRAVEL_VERSION:
            travel = dist(xy, self.close_xy)
            self.lateral_steady = min(self.lateral_steady+1, 4) if travel >= .035 and dxy < .004 else 0
            if travel >= .035:
                travel_cm = min(20, round(travel * 100))
                return (f"previous gripper command closed, tool traveled {travel_cm} cm, "
                        f"lateral steady {self.lateral_steady} steps, lifted {height_cm} cm, tool {motion}")
        ticks = min(self.closed_ticks, 20)
        return f"previous gripper command closed, {ticks} closed steps, lifted {height_cm} cm, tool {motion}"

    def issued(self, gripper_open):
        if gripper_open:
            self.close_z = None
            self.close_xy = None
            self.closed_ticks = 0
            self.lateral_steady = 0
        else:
            if self.close_z is None:
                self.close_z = self.previous_z
                self.close_xy = self.previous_xy
            self.closed_ticks += 1
