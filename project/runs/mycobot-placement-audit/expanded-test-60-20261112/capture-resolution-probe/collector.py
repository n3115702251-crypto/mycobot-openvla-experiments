"""Collect an expert episode or evaluate a local OpenVLA policy in Isaac Sim 6.0."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
from urllib.request import ProxyHandler, Request, build_opener

from isaacsim import SimulationApp


def configure_physics(stage, robot_path, urdf, drives):
    """Author the actuator and mimic constraints in the episode's own USD layer."""
    from math import degrees
    from xml.etree import ElementTree

    from pxr import PhysxSchema, Usd, UsdPhysics

    from mycobot_robot import ARM_JOINTS, GRIPPER_JOINT

    joints = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(robot_path))
              if p.IsA(UsdPhysics.RevoluteJoint)}
    for name in (*ARM_JOINTS, GRIPPER_JOINT):
        gains = drives["gripper" if name == GRIPPER_JOINT else "arm"]
        drive = UsdPhysics.DriveAPI.Apply(joints[name], "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(gains["stiffness"])
        drive.CreateDampingAttr(gains["damping"])
        drive.CreateMaxForceAttr(gains["max_torque_nm"])

    followers = {}
    for joint in ElementTree.parse(urdf).getroot().findall("joint"):
        mimic = joint.find("mimic")
        if mimic is None:
            continue
        name = joint.get("name")
        leader = mimic.get("joint")
        if leader != GRIPPER_JOINT:
            raise ValueError(f"Unexpected mimic leader {leader} for {name}")
        multiplier = float(mimic.get("multiplier", 1))
        offset = float(mimic.get("offset", 0))
        axis = UsdPhysics.RevoluteJoint(joints[name]).GetAxisAttr().Get()
        schema = PhysxSchema.PhysxMimicJointAPI.Apply(joints[name], f"rot{axis}")
        schema.CreateReferenceJointRel().SetTargets([joints[leader].GetPath()])
        schema.CreateGearingAttr(-multiplier)
        schema.CreateOffsetAttr(-degrees(offset))
        followers[name] = (multiplier, offset)
    if not followers:
        raise ValueError("The official adaptive gripper must contain mimic joints")
    return followers


def execute(app, args, cfg, directory):
    import numpy as np
    import omni.timeline
    from PIL import Image
    from pxr import Usd, UsdPhysics
    from scipy.spatial.transform import Rotation
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.replicator.core as rep

    from mycobot_dataset import ACTION_CONVENTION, EpisodeRecorder
    from mycobot_history import RobotHistory
    from mycobot_robot import (ARM_JOINTS, GRIPPER_JOINT, Arm, decode_action, encode_action,
                               make_transform, pose_state, safe_policy_position)
    from mycobot_scene import ROOT, camera_info, make_episode_scene

    task = cfg["task"]
    calibration = cfg["robot_calibration"]
    base = ROOT / cfg["scene"]
    stage_file = directory / "episode.usda"
    start, goal, size, appearance = make_episode_scene(stage_file, base, cfg, args.shape, args.seed, args.appearance)
    stage = Usd.Stage.Open(str(stage_file))
    camera = camera_info(stage, cfg)
    if not args.commission and camera != cfg["camera"]["locked"]:
        raise ValueError("Camera has changed since confirmation. Lock a new camera version before collection.")
    roots = [str(prim.GetPath()) for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/MyCobot"))
             if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError(f"Expected one imported myCobot articulation, found {roots}")
    followers = configure_physics(stage, "/World/MyCobot", ROOT / cfg["robot_urdf"], task["joint_drives"])
    stage.GetRootLayer().Save()
    del stage

    opener = build_opener(ProxyHandler({}))
    instruction = f"Pick up the {args.shape} and place it inside the green target area."
    history = None
    if args.policy_port:
        host = f"http://127.0.0.1:{args.policy_port}"
        with opener.open(host + "/health", timeout=15) as response:
            health = json.load(response)
        if (health.get("camera"), health.get("action_convention")) != (camera, ACTION_CONVENTION):
            raise ValueError("The policy camera or action convention does not match this scene.")
        if health.get("history_version") is not None:
            history = RobotHistory(health["history_version"])

    opened_stage, _ = open_stage(str(stage_file))
    if not opened_stage:
        raise RuntimeError("Failed to open the episode stage in Isaac Sim")
    for _ in range(600):
        if not is_stage_loading():
            break
        app.update()
    else:
        raise RuntimeError("The local episode stage did not finish loading")
    timeline = omni.timeline.get_timeline_interface()
    app.set_setting("/app/player/useFixedTimeStepping", True)
    physics_hz = task["physics_hz"]
    control_hz = task["control_hz"]
    if physics_hz % control_hz:
        raise ValueError("Control rate must divide the physics rate")
    SimulationManager.set_physics_dt(1 / physics_hz, "/World/PhysicsScene")
    width, height = camera["resolution_wh"]
    rep.orchestrator.set_capture_on_play(False)
    render_product = rep.create.render_product(camera["prim"], (width, height))
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annotator.attach(render_product)
    robot = Articulation(roots[0])
    obj = RigidPrim("/World/Object")
    timeline.play()
    for _ in range(5):
        app.update()

    arm = Arm(ROOT / cfg["robot_urdf"], calibration["tcp_offset_m"])
    ids = robot.get_dof_indices(list(ARM_JOINTS)).numpy().tolist()
    gripper = robot.get_dof_indices([GRIPPER_JOINT]).numpy().tolist()
    home = np.asarray(calibration["home_joints_rad"], dtype=float)
    opened, closed = calibration["gripper_open_rad"], calibration["gripper_closed_rad"]

    def command(q, grip):
        robot.set_dof_position_targets([q.tolist()], dof_indices=ids)
        robot.set_dof_position_targets([[opened if grip else closed]], dof_indices=gripper)

    def advance(duration):
        now = SimulationManager.get_simulation_time()
        for _ in range(240):
            app.update()
            elapsed = SimulationManager.get_simulation_time() - now
            if elapsed >= duration - 1e-5:
                if elapsed > duration + 1 / physics_hz + 1e-5:
                    raise RuntimeError(f"Physics tick exceeded control budget: {elapsed:.4f}s")
                return
        raise RuntimeError("Simulation time stopped advancing")

    def observe():
        before = SimulationManager.get_simulation_time()
        timeline.pause()
        try:
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=True)
                rgb = np.asarray(rgb_annotator.get_data())
                if rgb.dtype == np.uint8 and rgb.shape[:2] == (height, width):
                    image = rgb[..., :3].copy()
                    if image.std() > 3 and image.mean() > 8:
                        break
            else:
                raise RuntimeError("ObservationCamera returned no valid RGB frame")
        finally:
            timeline.play()
        if abs(SimulationManager.get_simulation_time() - before) > 1e-5:
            raise RuntimeError("Simulation advanced while capturing a control observation")
        q = robot.get_dof_positions(dof_indices=ids).numpy()[0].copy()
        if not np.isfinite(q).all():
            raise RuntimeError("Unexpected joint data")
        return q, arm.fk(q), image

    def object_position():
        p = obj.get_world_poses()[0].numpy()[0].copy()
        if not np.isfinite(p).all():
            raise RuntimeError("Invalid object position")
        return p

    follower_ids = robot.get_dof_indices(list(followers)).numpy().tolist()
    multipliers, offsets = np.asarray(list(followers.values())).T
    reset_ids = ids + gripper + follower_ids
    reset_pose = np.r_[home, opened, multipliers * opened + offsets]
    robot.set_dof_positions([reset_pose.tolist()], dof_indices=reset_ids)
    robot.set_dof_velocities(np.zeros((1, len(reset_ids))), dof_indices=reset_ids)
    command(home, True)
    if args.commission:
        print("RESET_BEFORE_PHYSICS", robot.get_dof_positions(dof_indices=reset_ids).numpy()[0].tolist(), flush=True)
    for _ in range(5):
        advance(1 / control_hz)
    actual = robot.get_dof_positions(dof_indices=reset_ids).numpy()[0]
    home_error = float(np.max(np.abs(actual[:len(ids)] - home)))
    mimic_error = float(np.max(np.abs(actual[len(ids)+1:] - (multipliers * actual[len(ids)] + offsets))))
    targets = robot.get_dof_position_targets(dof_indices=ids + gripper).numpy()[0]
    gripper_error = abs(float(actual[len(ids)]) - opened)
    print("HOME_DRIVE_CHECK", {"arm_error_rad": home_error, "mimic_error_rad": mimic_error,
                               "gripper_error_rad": gripper_error, "actual_rad": actual.tolist(),
                               "target_rad": targets.tolist()}, flush=True)
    if home_error > .12 or mimic_error > .04 or gripper_error > .04:
        raise RuntimeError("Position drives or gripper mimic constraints did not hold at reset")
    start = object_position()
    goal[2] = start[2]
    down = Rotation.from_euler("xyz", calibration["tcp_down_rpy_rad"])
    approach = np.array([0, 0, .045])
    phases = [
        ("pregrasp", start + approach, 1, 0),
        ("descend", start, 1, 0),
        ("close", start, 0, .6),
        ("lift", start + approach, 0, .2),
        ("transfer", goal + approach, 0, .2),
        ("place", goal + [0, 0, .003], 0, 0),
        ("release", goal + [0, 0, .003], 1, .6),
        ("retreat", goal + approach, 1, .2),
    ]
    if not args.policy_port:
        q_guess = home
        for name, position, _, _ in phases:
            try:
                q_guess = arm.solve(make_transform(position, down), q_guess)
            except ValueError as exc:
                raise ValueError(f"{name} IK preflight failed for seed {args.seed}: {exc}") from exc
    recorder = EpisodeRecorder(args.output, {
        "split": args.split, "shape": args.shape, "seed": args.seed, "instruction": instruction,
        "camera": camera, "appearance": appearance, "source": "policy" if args.policy_port else "expert",
        "robot_calibration": calibration, "control_hz": control_hz,
        "simulation_drives": task["joint_drives"],
        "start_m": start.tolist(), "goal_m": goal.tolist(),
    })
    t0 = SimulationManager.get_simulation_time()
    previous = start
    max_lift = 0.0
    phase = 0
    hold_since = None
    stable_since = None
    last_grip = True
    reason = "time_limit"
    period = 1 / control_hz
    phase_started = 0.0
    horizon = args.policy_horizon_seconds or task["max_episode_seconds"]
    if args.policy_port:
        recorder.metadata["policy_horizon_seconds"] = horizon
        recorder.metadata["policy_floor_margin_m"] = args.policy_floor_margin_m
        recorder.metadata["score_terminal_observation"] = True
    if history is not None:
        recorder.metadata["history_version"] = history.version
    def placement_flags(p, prior, grip_position):
        inside = np.all(np.abs(p[:2] - goal[:2]) + np.linalg.norm(size[:2])/2
                        <= task["target_half_width_m"])
        resting = abs(p[2] - goal[2]) <= .005 and np.linalg.norm(p - prior) <= .002
        opened_enough = abs(grip_position - opened) <= max(.015, .20 * abs(opened - closed))
        return bool(inside), bool(resting), bool(opened_enough)

    try:
        for tick in range(int(horizon * control_hz)):
            stamp = SimulationManager.get_simulation_time() - t0
            q, tcp, image = observe()
            p = object_position()
            actual_grip = float(robot.get_dof_positions(dof_indices=gripper).numpy()[0, 0])
            if not args.policy_port and stamp - phase_started > 9.0:
                reason = "stalled_" + phases[phase][0]
                break
            if args.commission and tick % (2 * control_hz) == 0:
                print("CHECKOUT", round(stamp, 3), phases[phase][0],
                      "tcp", tcp[:3, 3].round(4).tolist(), "object", p.round(4).tolist(),
                      "gripper_rad", round(actual_grip, 4), flush=True)
            max_lift = max(max_lift, float(p[2] - start[2]))
            lifted = max_lift >= task["minimum_lift_m"]
            inside, resting, opened_enough = placement_flags(p, previous, actual_grip)
            previous = p
            if args.policy_port:
                jpeg = io.BytesIO()
                Image.fromarray(image).save(jpeg, format="JPEG", quality=95, subsampling=0)
                headers = {"Content-Type": "image/jpeg", "X-Instruction": instruction}
                if history is not None:
                    headers["X-Robot-History"] = history.observe(float(tcp[2, 3]), tcp[:2, 3])
                request = Request(host + "/action", jpeg.getvalue(), headers=headers)
                with opener.open(request, timeout=60) as response:
                    action = json.load(response)["action"]
                target, grip = decode_action(tcp, action, task)
                requested = target[:3, 3].copy()
                permitted = safe_policy_position(tcp[:3, 3], requested, task["max_translation_m"],
                                                 args.policy_floor_margin_m)
                if permitted is None:
                    reason = "policy_target_outside_workspace"
                    recorder.metadata["workspace_stop"] = {
                        "tick": tick, "target_m": requested.tolist(),
                        "observed_tcp_m": tcp[:3, 3].tolist(), "requested_action": action,
                    }
                    break
                target[:3, 3] = permitted
                policy_record = {
                    "requested_action": action, "requested_tcp_m": requested.tolist(),
                    "permitted_tcp_m": permitted.tolist(), "floor_projected": not np.array_equal(requested, permitted),
                    "object_m": p.tolist(), "gripper_rad": actual_grip, "inside_goal": inside,
                    "resting": resting, "gripper_open": opened_enough,
                }
            else:
                name, position, grip, hold = phases[phase]
                target = make_transform(position, down)
                remaining = encode_action(tcp, target, grip)
                # The arm sags several millimetres while carrying an object.
                position_tolerance = {"descend": .003, "close": .006}.get(name, .005)
                near = (np.linalg.norm(remaining[:3]) <= position_tolerance
                        and np.linalg.norm(remaining[3:6]) <= .10)
                if name == "close":
                    near &= (opened - actual_grip) >= .25 * (opened - closed)
                elif name == "place":
                    near &= abs(float(p[2] - goal[2])) <= .009
                elif name == "release":
                    near &= abs(actual_grip - opened) <= .04
                if near:
                    if hold_since is None:
                        hold_since = stamp
                    if stamp - hold_since >= hold - 1e-5 and phase < len(phases) - 1:
                        print("PHASE", name, round(stamp, 3), p.tolist(), flush=True)
                        if name == "lift" and not lifted:
                            reason = "object_did_not_lift"
                            break
                        phase += 1
                        phase_started = stamp
                        hold_since = None
                        _, position, grip, _ = phases[phase]
                        target = make_transform(position, down)
                else:
                    hold_since = None
                target, grip = decode_action(tcp, encode_action(tcp, target, grip), task)

            release_verified = grip and opened_enough
            if lifted and inside and resting and release_verified and (args.policy_port or phase == len(phases) - 1):
                if stable_since is None:
                    stable_since = stamp
                if stamp - stable_since >= task["settle_seconds"] - 1e-5:
                    reason = "placed_and_stable"
                    break
            else:
                stable_since = None

            try:
                target_q = arm.solve(target, q)
            except ValueError as exc:
                if not args.policy_port:
                    raise
                reason = "policy_ik_failed"
                recorder.metadata["policy_ik_error"] = str(exc)
                break
            delta_q = np.clip(target_q - q, -task["arm_speed_rad_s"] * period,
                              task["arm_speed_rad_s"] * period)
            target_q = q + delta_q
            action = encode_action(tcp, arm.fk(target_q), grip)
            while (np.linalg.norm(action[:3]) > task["max_translation_m"] + 1e-6
                   or np.linalg.norm(action[3:6]) > task["max_rotation_rad"] + 1e-6):
                delta_q *= .5
                target_q = q + delta_q
                action = encode_action(tcp, arm.fk(target_q), grip)
            recorder.append(image, action, stamp, q, pose_state(tcp))
            if args.policy_port:
                recorder.steps[-1]["policy"] = policy_record
            command(target_q, grip)
            last_grip = grip
            if history is not None:
                history.issued(grip)
            advance(period)

        q, tcp, image = observe()
        stamp = SimulationManager.get_simulation_time() - t0
        p = object_position()
        recorder.append(image, np.zeros(7), stamp, q, pose_state(tcp), terminal=True)
        if args.policy_port:
            max_lift = max(max_lift, float(p[2] - start[2]))
            actual_grip = float(robot.get_dof_positions(dof_indices=gripper).numpy()[0, 0])
            inside, resting, opened_enough = placement_flags(p, previous, actual_grip)
            recorder.steps[-1]["policy"] = {
                "object_m": p.tolist(), "gripper_rad": actual_grip, "inside_goal": inside,
                "resting": resting, "gripper_open": opened_enough,
                "last_open_command": bool(last_grip), "stable_since_s": stable_since,
            }
            if (reason == "time_limit" and max_lift >= task["minimum_lift_m"] and last_grip
                    and inside and resting and opened_enough and stable_since is not None
                    and stamp-stable_since >= task["settle_seconds"]-1e-5):
                reason = "placed_and_stable"
        recorder.metadata["validation"] = {"max_lift_m": max_lift, "final_object_m": p.tolist()}
        print("OBJECT_VALIDATION", recorder.metadata["validation"], flush=True)
        output = recorder.finish(reason == "placed_and_stable", reason)
        print("EPISODE_RESULT", reason, output, flush=True)
        return 0 if reason == "placed_and_stable" else 4
    finally:
        timeline.stop()
        rgb_annotator.detach(render_product)
        render_product.destroy()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=["train", "validation", "test"], required=True)
    cli.add_argument("--shape", choices=["cube", "box", "cylinder"], required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--appearance", choices=["nominal", "everyday"], required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--commission", action="store_true", help="Single cube checkout with draft calibration")
    cli.add_argument("--policy-port", type=int)
    cli.add_argument("--policy-horizon-seconds", type=int)
    cli.add_argument("--policy-floor-margin-m", type=float, default=0.0)
    cli.add_argument("--count", type=int, default=1, help="Number of successful expert episodes or evaluated policy trials")
    cli.add_argument("--max-attempts", type=int, help="Bound expert retries over consecutive unused seeds")
    args = cli.parse_args()
    if args.policy_port is not None and (args.split == "train" or not 1 <= args.policy_port <= 65535):
        cli.error("Policy evaluation requires a held-out split and a valid localhost port")
    if not 0.0 <= args.policy_floor_margin_m <= .002 or (args.policy_floor_margin_m and not args.policy_port):
        cli.error("Floor projection margin must be between 0 and 2 mm and applies only to policy trials.")
    if args.count <= 0 or (args.max_attempts is not None and args.max_attempts < args.count):
        cli.error("Set a positive count and allow at least that many attempts")
    threads = int(os.environ.get("MYCOBOT_KIT_THREADS", "32"))
    if threads < 1:
        cli.error("MYCOBOT_KIT_THREADS must be positive")
    app = SimulationApp({"headless": True, "limit_cpu_threads": threads})
    try:
        from mycobot_scene import ROOT, config
        cfg = config()
        width, height = map(int, os.environ["MYCOBOT_CAPTURE_TEST_SIZE"].split("x"))
        cfg["camera"]["resolution_wh"] = [width,height]
        cfg["camera"]["locked"]["resolution_wh"] = [width,height]
        if args.policy_horizon_seconds is not None and (
            not args.policy_port or not 1 <= args.policy_horizon_seconds <= cfg["task"]["max_episode_seconds"]
        ):
            cli.error("A custom horizon requires policy evaluation and must be within the configured maximum.")
        lo, hi = cfg["seed_ranges"][args.split]
        if not lo <= args.seed <= hi:
            cli.error(f"Seed {args.seed} is outside {args.split} [{lo}, {hi}]")
        if args.commission:
            if (args.policy_port or args.shape != "cube" or args.count != 1 or args.max_attempts not in (None, 1)
                    or not args.output.resolve().is_relative_to(ROOT / "checks")):
                cli.error("Commissioning uses one expert cube and writes only under the project checks directory.")
        elif not cfg["camera"]["confirmed"] or not cfg["robot_calibration"]["confirmed"]:
            cli.error("Lock the edited camera and confirm robot calibration before collecting.")
        if not (ROOT / cfg["robot_usd"]).is_file():
            cli.error("Import the official myCobot asset before collecting.")
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        existing = {
            json.loads(path.read_text(encoding="utf-8"))["seed"]
            for path in args.output.glob("*/episode.json")
            if not path.parent.name.endswith(".partial")
        }
        attempted = 0
        successes = 0
        result = 4
        max_attempts = args.max_attempts or args.count
        for seed in range(args.seed, hi + 1):
            if seed in existing:
                continue
            if attempted >= max_attempts:
                break
            args.seed = seed
            attempted += 1
            print("EPISODE_START", args.split, args.shape, seed, flush=True)
            with TemporaryDirectory(dir=args.output, prefix=".scene-") as work:
                result = execute(app, args, cfg, Path(work))
            successes += result == 0
            if (attempted if args.policy_port else successes) >= args.count:
                break
        print("COLLECTION_SUMMARY", {"attempts": attempted, "successes": successes}, flush=True)
        if args.policy_port and args.count == 1:
            return result
        return 0 if (attempted if args.policy_port else successes) >= args.count else 4
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
