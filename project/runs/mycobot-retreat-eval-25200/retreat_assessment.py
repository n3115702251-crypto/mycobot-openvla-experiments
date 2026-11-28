
from dataclasses import dataclass
from typing import Optional


@dataclass
class RetreatAssessment:
    placement_horizon: float
    settle_seconds: float
    retreat_seconds: float = 2.5
    retreat_m: float = .020

    stable_since: Optional[float] = None
    placed_at: Optional[float] = None
    released_at: Optional[float] = None
    release_z_m: Optional[float] = None
    retreated_at: Optional[float] = None
    max_raise_m: Optional[float] = None
    last_raise_m: Optional[float] = None
    reclosed: bool = False
    displaced: bool = False
    has_closed: bool = False

    def executed_command(self, stamp, z, lifted, open_command):
        if not open_command:
            self.has_closed = True
            if self.released_at is not None:
                self.reclosed = True
        elif lifted and self.has_closed and self.released_at is None:
            self.released_at = stamp
            self.release_z_m = z

    def observe(self, stamp, z, lifted, inside, resting, physically_open, open_command):
        tolerance = 1e-5
        stable = lifted and inside and resting and physically_open and open_command
        if stable:
            if self.stable_since is None:
                self.stable_since = stamp
        else:
            self.stable_since = None
        settled = self.stable_since is not None and stamp - self.stable_since >= self.settle_seconds - tolerance
        if self.placed_at is None and settled and stamp <= self.placement_horizon + tolerance:
            self.placed_at = stamp
        if self.released_at is None:
            return
        if self.placed_at is not None and not inside:
            self.displaced = True
        self.last_raise_m = z - self.release_z_m
        if stamp <= self.released_at + self.retreat_seconds + tolerance:
            if self.max_raise_m is None:
                self.max_raise_m = self.last_raise_m
            else:
                self.max_raise_m = max(self.max_raise_m, self.last_raise_m)
            if (
                self.placed_at is not None and settled and physically_open
                and not self.reclosed and not self.displaced
                and self.last_raise_m >= self.retreat_m - tolerance
            ):
                self.retreated_at = stamp

    def done(self, stamp):
        tolerance = 1e-5
        if self.placed_at is None:
            return stamp >= self.placement_horizon - tolerance
        if self.released_at is None:
            return True
        return (
            self.retreated_at is not None or self.reclosed or self.displaced
            or stamp >= self.released_at + self.retreat_seconds - tolerance
        )

    def result(self, stop_reason):
        if self.retreated_at is not None:
            reason = "placed_and_retreated"
        elif self.placed_at is None:
            reason = "placement_failed"
        elif self.reclosed:
            reason = "reclosed_after_release"
        elif self.displaced:
            reason = "object_left_goal_after_placement"
        elif self.released_at is None:
            reason = "missing_release"
        elif stop_reason not in ("placed_and_stable", "time_limit"):
            reason = stop_reason
        else:
            reason = "retreat_did_not_complete"
        return {
            "placement_success": self.placed_at is not None,
            "full_success": self.retreated_at is not None,
            "reason": reason,
            "first_release_s": self.released_at,
            "stable_placement_s": self.placed_at,
            "successful_retreat_s": self.retreated_at,
            "release_tcp_z_m": self.release_z_m,
            "max_raise_within_window_m": self.max_raise_m,
            "last_observed_raise_m": self.last_raise_m,
            "threshold_m": self.retreat_m,
            "window_s": self.retreat_seconds,
        }
