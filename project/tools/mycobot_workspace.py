"""Yellow work area and deterministic sampling in table coordinates."""
import numpy as np

def bounds(workspace):
    if "outer_radius_m" in workspace:
        r = workspace["outer_radius_m"]
        return np.array([-workspace["rear_clearance_m"],-r]), np.array([r,r])
    return np.array([workspace["x_m"][0],workspace["y_m"][0]]), np.array([workspace["x_m"][1],workspace["y_m"][1]])

def workspace_clearance(workspace, center, half):
    """Conservative clearance of a projected footprint from the yellow boundary."""
    lower, upper = bounds(workspace)
    clearance = min(np.min(center - half - lower), np.min(upper - center - half))
    if "outer_radius_m" in workspace:
        closest = np.linalg.norm(np.maximum(np.abs(center) - half, 0))
        farthest = np.linalg.norm(np.abs(center) + half)
        clearance = min(clearance, closest - workspace["inner_radius_m"],
                        workspace["outer_radius_m"] - farthest)
    return float(clearance)


def valid_placement(workspace, start, goal, object_half, goal_half):
    lower, upper = bounds(workspace)
    if np.any(start-object_half < lower) or np.any(start+object_half > upper):
        return False
    if np.any(goal-goal_half < lower) or np.any(goal+goal_half > upper):
        return False
    if "outer_radius_m" in workspace:
        for center,half in ((start,object_half),(goal,goal_half)):
            if center[0] < 0:
                return False
            closest = np.linalg.norm(np.maximum(np.abs(center)-half,0))
            farthest = np.linalg.norm(np.abs(center)+half)
            if closest < workspace["inner_radius_m"] or farthest > workspace["outer_radius_m"]:
                return False
    gap = np.maximum(np.abs(start-goal) - object_half - goal_half, 0)
    return np.linalg.norm(gap) >= workspace["min_gap_m"]

def direction_bin(start,goal):
    dx,dy = goal-start
    return int(np.floor((np.arctan2(dy,dx)+np.pi/8)/(np.pi/4)))%8


def sample_placement(workspace, rng, object_half, goal_half, direction=None):
    lower, upper = bounds(workspace)
    start_lower = lower+object_half
    goal_lower = lower+goal_half
    if "outer_radius_m" in workspace:
        start_lower[0] = max(0.,start_lower[0])
        goal_lower[0] = max(0.,goal_lower[0])
    # Conditioning on direction makes candidate pairs less common.
    max_candidates = 512 if direction is None else 8192
    for _ in range(max_candidates):
        start = rng.uniform(start_lower, upper-object_half)
        goal = rng.uniform(goal_lower, upper-goal_half)
        if direction is not None and direction_bin(start,goal) != direction:
            continue
        if valid_placement(workspace,start,goal,object_half,goal_half):
            return start,goal
    raise ValueError("No non-overlapping object and goal fit inside the yellow workspace")

def transfer_waypoints(workspace, start, goal, object_half):
    """Route an object around the central keep-out zone at the lift height."""
    if workspace is None or "inner_radius_m" not in workspace:
        return []
    a,b = np.asarray(start[:2]),np.asarray(goal[:2])
    d = b-a
    closest = a + np.clip(-(a @ d)/(d @ d),0,1)*d
    clearance = workspace["inner_radius_m"]+np.linalg.norm(object_half)+.005
    if np.linalg.norm(closest) >= clearance:
        return []
    first,last = np.arctan2(a[1],a[0]),np.arctan2(b[1],b[0])
    n = max(1,int(np.ceil(abs(last-first)/np.deg2rad(15))))
    angles = np.linspace(first,last,n+1)
    radius = workspace["transfer_radius_m"]
    return [np.array([radius*np.cos(angle),radius*np.sin(angle),goal[2]+.045]) for angle in angles]
