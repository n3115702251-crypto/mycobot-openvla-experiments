"""Collect an expert episode or evaluate a local OpenVLA policy in Isaac Sim 6.0."""
from __future__ import annotations

import argparse
import faulthandler
import io
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, "/root/autodl-tmp/vla-project/tools")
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
    from time import perf_counter

    import numpy as np
    import omni.timeline
    from PIL import Image
    from pxr import PhysxSchema, Usd, UsdPhysics
    from scipy.spatial.transform import Rotation
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.replicator.core as rep

    from mycobot_dataset import ACTION_CONVENTION, EpisodeRecorder
    from mycobot_history import RobotHistory
    from mycobot_robot import (ARM_JOINTS, GRIPPER_JOINT, Arm, decode_action, encode_action,
                               make_transform, pose_state, within_policy_reach)
    from mycobot_scene import ROOT, camera_info, make_episode_scene
    from mycobot_workspace import valid_placement, transfer_waypoints, workspace_clearance

    episode_started = perf_counter()
    timings = dict(physics=0.0, capture=0.0, write=0.0)
    task = cfg["task"]
    wood_sphere = task.get("wood_sphere") if args.shape == "sphere" else None
    release_profile = wood_sphere.get("controlled_release") if wood_sphere else None
    expert_motion = task.get("expert_motion") if not args.policy_port else None
    smooth_phases = {"descend", "lift", "place", "retreat"}
    calibration = cfg["robot_calibration"]
    base = ROOT / cfg["scene"]
    stage_file = directory / "episode.usda"
    start, goal, size, appearance = make_episode_scene(stage_file, base, cfg, args.shape, args.seed, args.appearance)
    stage = Usd.Stage.Open(str(stage_file))
    camera = camera_info(stage, cfg)
    if not args.commission and camera != cfg["camera"]["locked"]:
        raise ValueError("Camera has changed since confirmation. Lock a new camera version before collection.")
    print("EVAL_SETUP USD scene ready", flush=True)
    roots = [str(prim.GetPath()) for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/MyCobot"))
             if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError(f"Expected one imported myCobot articulation, found {roots}")
    release_contact_names = []
    release_contact_paths = ["/World/Table"]
    if release_profile and release_profile.get("trace_finger_contact"):
        fingertip_names = ("gripper_left1", "gripper_right1")
        fingertips = {
            prim.GetName(): str(prim.GetPath())
            for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/MyCobot"))
            if prim.GetName() in fingertip_names and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        if set(fingertips) != set(fingertip_names):
            raise ValueError(f"Expected two fingertip rigid bodies, found {fingertips}")
        release_contact_names = list(fingertip_names)
        release_contact_paths.extend(fingertips[name] for name in release_contact_names)
    followers = configure_physics(stage, "/World/MyCobot", ROOT / cfg["robot_urdf"], task["joint_drives"])
    physics_scene = stage.GetPrimAtPath("/World/PhysicsScene")
    PhysxSchema.PhysxSceneAPI.Apply(physics_scene).CreateTimeStepsPerSecondAttr(int(task["physics_hz"]))
    stage.GetRootLayer().Save()
    del stage

    opener = build_opener(ProxyHandler({}))
    object_name = "horizontal cylinder" if args.shape == "cylinder-side" else args.shape
    instruction = f"Pick up the {object_name} and place it inside the green target area."
    history = None
    if args.policy_port:
        host = f"http://127.0.0.1:{args.policy_port}"
        with opener.open(host + "/health", timeout=15) as response:
            health = json.load(response)
        if (health.get("camera"), health.get("action_convention")) != (camera, ACTION_CONVENTION):
            raise ValueError("The policy camera or action convention does not match this scene.")
        if health.get("history_version") is not None:
            history = RobotHistory(health["history_version"])

    print("EVAL_SETUP opening stage", flush=True)
    opened_stage, _ = open_stage(str(stage_file))
    if not opened_stage:
        raise RuntimeError("Failed to open the episode stage in Isaac Sim")
    for _ in range(600):
        if not is_stage_loading():
            break
        app.update()
    else:
        raise RuntimeError("The local episode stage did not finish loading")
    print("EVAL_SETUP USD stage opened", flush=True)
    timeline = omni.timeline.get_timeline_interface()
    app.set_setting("/app/player/useFixedTimeStepping", True)
    physics_hz = task["physics_hz"]
    control_hz = task["control_hz"]
    if physics_hz % control_hz:
        raise ValueError("Control rate must divide the physics rate")
    stage_now = Usd.Stage.Open(str(stage_file))
    scene_paths = [str(x.GetPath()) for x in stage_now.Traverse() if x.IsA(UsdPhysics.Scene)]
    del stage_now
    if scene_paths != ["/World/PhysicsScene"]:
        raise ValueError(f"Unexpected physics scenes: {scene_paths}")
    SimulationManager.set_default_physics_scene(scene_paths[0])
    if SimulationManager.get_default_physics_scene() != scene_paths[0]:
        raise RuntimeError("Could not bind the authored tabletop physics scene")
    print("EVAL_SETUP PhysX", scene_paths, flush=True)
    timeline.set_time_codes_per_second(physics_hz)
    width, height = camera["resolution_wh"]
    rep.orchestrator.set_capture_on_play(False)
    render_product = rep.create.render_product(camera["prim"], (width, height))
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annotator.attach(render_product)
    cuda_rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cuda", do_array_copy=False)
    render_product.hydra_texture.set_updates_enabled(True)
    robot = Articulation(roots[0])
    obj = RigidPrim("/World/Object", contact_filter_paths=release_contact_paths if release_profile else None)
    if release_profile:
        obj.set_enabled_contact_tracking(True)
    print("EVAL_SETUP render product attached, starting timeline", flush=True)
    timeline.play()
    for _ in range(5):
        app.update()

    print("EVAL_SETUP initial app updates complete", flush=True)
    arm = Arm(ROOT / cfg["robot_urdf"], calibration["tcp_offset_m"])
    ids = robot.get_dof_indices(list(ARM_JOINTS)).numpy().tolist()
    gripper = robot.get_dof_indices([GRIPPER_JOINT]).numpy().tolist()
    home = np.asarray(calibration["home_joints_rad"], dtype=float)
    opened, closed = calibration["gripper_open_rad"], calibration["gripper_closed_rad"]

    def command(q, grip, actual_grip=None):
        robot.set_dof_position_targets([q.tolist()], dof_indices=ids)
        grip_target = opened if grip else closed
        if release_profile and grip and actual_grip is not None:
            grip_target = min(opened, actual_grip + release_profile["open_speed_rad_s"] / control_hz)
        robot.set_dof_position_targets([[grip_target]], dof_indices=gripper)

    def advance(duration, physics_callback=None):
        started = perf_counter()
        now = SimulationManager.get_simulation_time()
        if args.physics_only:
            steps = round(duration * physics_hz)
            SimulationManager.step(steps=steps - 1, callback=physics_callback)
            SimulationManager.step(callback=physics_callback,
                                   update_fabric=SimulationManager.is_fabric_enabled())
            elapsed = SimulationManager.get_simulation_time() - now
            if abs(elapsed - duration) > 1e-5:
                raise RuntimeError(f"Manual physics stepped {elapsed:.6f} s, expected {duration:.6f} s")
            timings["physics"] += perf_counter() - started
            return
        for _ in range(240):
            app.update()
            elapsed = SimulationManager.get_simulation_time() - now
            if elapsed >= duration - 1e-5:
                if elapsed > duration + 1 / physics_hz + 1e-5:
                    raise RuntimeError(f"Physics tick exceeded control budget: {elapsed:.4f}s")
                timings["physics"] += perf_counter() - started
                return
        raise RuntimeError("Simulation time stopped advancing")

    def object_orientation():
        quat = obj.get_world_poses()[1].numpy()[0]
        return Rotation.from_quat(quat[[1,2,3,0]])

    def object_footprint(rotation):
        if args.shape == "sphere":
            return np.full(2,size[0]/2)
        matrix = rotation.as_matrix()
        if args.shape in ("cylinder","cylinder-side"):
            axis = matrix[:2,0 if args.shape == "cylinder-side" else 2]
            return .013*np.abs(axis)+.011*np.sqrt(np.maximum(0.,1-axis**2))
        return np.abs(matrix[:2]) @ (np.array(size)/2)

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
    if args.physics_only:
        timeline.pause()
        app.update()
    print("EVAL_SETUP physics clock", SimulationManager.get_simulation_time(),
          SimulationManager.get_physics_dt(), SimulationManager.get_num_physics_steps(),
          [str(x.prim.GetPath()) for x in SimulationManager.get_physics_scenes()], flush=True)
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
    advanced = cfg.get("advanced_shapes",False)
    initial_rotation = object_orientation() if advanced else Rotation.identity()
    object_half = object_footprint(initial_rotation) if advanced else np.array(size[:2])/2
    if advanced and args.shape in ("box","cylinder-side"):
        axis = initial_rotation.as_matrix()[:,0]
        yaw = (np.arctan2(axis[1],axis[0])+np.pi/2)%np.pi-np.pi/2
        down = Rotation.from_euler("z",yaw)*down
    approach = np.array([0, 0, .045])
    rolling_object = advanced and args.shape in ("sphere","cylinder-side")
    place_height = 0. if rolling_object else .003
    if release_profile and not args.policy_port:
        place_height -= release_profile["support_search_m"]
    centered_grasp = (task.get("sphere_grasp") or wood_sphere) if args.shape == "sphere" and not args.policy_port else None
    side_placement = task.get("side_cylinder_placement") if args.shape == "cylinder-side" and not args.policy_port else None
    sphere_overlap = args.shape == "sphere" and task.get("sphere_goal_overlap", False)
    phases = [
        ("pregrasp", start + approach, 1, 0),
        ("descend", start, 1, 0),
        ("close", start, 0, .6),
        ("lift", start + approach, 0, .2),
        ("transfer", goal + approach, 0, .2),
        ("place", goal + [0, 0, place_height], 0, .4 if rolling_object else 0),
        ("release", goal + [0, 0, place_height], 1, .6),
        ("retreat", goal + approach, 1, .2),
    ]
    workspace = cfg.get("workspace")
    preflight_error = None
    if not args.policy_port:
        via = transfer_waypoints(workspace,start,goal,object_half)
        phases[4:4] = [("transfer_via", p, 0, 0) for p in via]
        q_guess = home
        previous_position = None
        for name, position, _, _ in phases:
            points = [position]
            if expert_motion and previous_position is not None:
                segments = max(1, int(np.ceil(np.linalg.norm(position - previous_position) / .015)))
                points = np.linspace(previous_position, position, segments + 1)[1:]
            try:
                for point in points:
                    next_q = arm.solve(make_transform(point, down), q_guess)
                    if expert_motion and previous_position is not None and np.max(np.abs(next_q - q_guess)) > .8:
                        raise ValueError("Discontinuous IK along the planned segment")
                    q_guess = next_q
            except ValueError as exc:
                if not advanced:
                    raise ValueError(f"{name} IK preflight failed for seed {args.seed}: {exc}") from exc
                preflight_error = f"{name}: {exc}"
                break
            previous_position = position
    results = []
    workloads = ("cpu", "both", "cuda", "cpu", "gated", "gated")
    for mode in workloads:
        if mode == "cuda":
            rgb_annotator.detach(render_product)
        if mode == "both":
            cuda_rgb.attach(render_product)
        if mode == "cpu" and len(results) == 3:
            cuda_rgb.detach(render_product)
            rgb_annotator.attach(render_product)
        durations = []
        camera = []
        physics = []
        checks = []
        for wrist_deg in (0, 5, 10, 5, 0, -5, -10, -5, 0):
            if mode == "gated":
                render_product.hydra_texture.set_updates_enabled(False)
            q_target = home.copy()
            q_target[-1] += np.deg2rad(wrist_deg)
            command(q_target, True)
            start_tick = perf_counter()
            advance(1 / control_hz)
            physics.append(perf_counter() - start_tick)
            expected_time = SimulationManager.get_simulation_time()
            timeline.pause()
            if mode == "gated":
                render_product.hydra_texture.set_updates_enabled(True)
            start_capture = perf_counter()
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
            main_rgb = None
            gpu_rgb = None
            if mode != "cuda":
                main_rgb = np.asarray(rgb_annotator.get_data())[...,:3]
            if mode in ("cuda", "both"):
                gpu_rgb = cuda_rgb.get_data().numpy()[...,:3]
            if mode == "both":
                mismatch = int(np.count_nonzero(main_rgb != gpu_rgb))
                checks.append(mismatch)
                if mismatch:
                    raise RuntimeError(f"GPU and CPU RGB differed in {mismatch} channel samples")
            image = (gpu_rgb if mode=="cuda" else main_rgb).copy()
            if image.shape != (height, width, 3) or image.dtype != np.uint8 or image.std() <= 3 or image.mean() <= 8:
                raise RuntimeError(f"Invalid {mode} RGB {image.shape} {image.dtype}")
            if abs(SimulationManager.get_simulation_time() - expected_time) > 1e-5:
                raise RuntimeError("Simulation advanced during one observation")
            camera.append(perf_counter() - start_capture)
            durations.append(perf_counter() - start_tick)
        row = dict(mode=mode, camera_s=camera, step_s=durations, physics_s=physics, mismatches=checks)
        results.append(row)
        print("RENDER_BENCH", mode, {k: round(float(np.median(row[k][2:])), 4) for k in ("camera_s","step_s","physics_s")}, checks, flush=True)
        (args.output/"speed-study.json").write_text(json.dumps(results, indent=2)+"\n")
    timeline.stop()
    rgb_annotator.detach(render_product)
    render_product.destroy()
    return 0


def main():
    faulthandler.dump_traceback_later(65, repeat=True)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path)
    cli.add_argument("--direction-bin",type=int,choices=range(8),help="Stratify direction in 45-degree bins from +X")
    cli.add_argument("--yaw-bin",type=int,choices=range(6),help="Stratify object yaw in 30-degree bins from -90 degrees")
    cli.add_argument("--split", choices=["train", "validation", "test"], required=True)
    cli.add_argument("--shape", choices=["cube", "box", "cylinder", "cylinder-side", "sphere"], required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--appearance", choices=["nominal", "everyday"], required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--commission", action="store_true", help="Single cube checkout with draft calibration")
    cli.add_argument("--policy-port", type=int)
    cli.add_argument("--policy-horizon-seconds", type=int)
    cli.add_argument("--probe-gate",action="store_true")
    cli.add_argument("--capture-subframes", type=int, choices=(1, 2, 4), default=4)
    cli.add_argument("--physics-only", action="store_true",
                     help="Advance fixed physics steps between camera observations")
    cli.add_argument("--trial-manifest", type=Path, help="Evaluate frozen scenarios in one Isaac Sim process")
    cli.add_argument("--replay-manifest", type=Path, help="Replay the original sampled scenes from a JSON list")
    cli.add_argument("--balance-sampling", action="store_true",
                     help="Cycle through movement directions and applicable yaw bins as episodes are accepted")
    cli.add_argument("--min-free-gb", type=float, default=0,
                     help="Stop before starting an episode if output disk space is below this many GB")
    cli.add_argument("--count", type=int, default=1, help="Number of successful expert episodes or evaluated policy trials")
    cli.add_argument("--max-attempts", type=int, help="Bound expert retries over consecutive unused seeds")
    args = cli.parse_args()
    if args.policy_port is not None and (args.split == "train" or not 1 <= args.policy_port <= 65535):
        cli.error("Policy evaluation requires a held-out split and a valid localhost port")
    if args.count <= 0 or (args.max_attempts is not None and args.max_attempts < args.count):
        cli.error("Set a positive count and allow at least that many attempts")
    replay = {}
    if args.replay_manifest:
        if args.policy_port or args.commission or args.balance_sampling or args.direction_bin is not None or args.yaw_bin is not None:
            cli.error("Replay requires expert collection using the original scene settings")
        rows = json.loads(args.replay_manifest.read_text())
        replay = {row["seed"]: row for row in rows}
        if not replay or len(replay) != len(rows) or any(
            row["shape"] != args.shape or row["split"] != args.split for row in rows
        ):
            cli.error("Replay manifest must contain unique seeds for this split and shape")
    trials = {}
    if args.trial_manifest:
        if not args.policy_port or args.replay_manifest or args.balance_sampling or args.commission:
            cli.error("A trial manifest requires policy evaluation")
        rows = json.loads(args.trial_manifest.read_text())
        trials = {row["seed"]: row for row in rows}
        if not trials or len(trials) != len(rows) or any(row["split"] != args.split for row in rows):
            cli.error("A trial manifest requires unique seeds in the requested split")
    args.replay_of = None
    threads = int(os.environ.get("MYCOBOT_KIT_THREADS", "32"))
    if threads < 1:
        cli.error("MYCOBOT_KIT_THREADS must be positive")
    app = SimulationApp({"headless": True, "limit_cpu_threads": threads,
                         "create_new_stage": False, "disable_viewport_updates": True,
                         "multi_gpu": False, "width": 160, "height": 120,
                         "window_width": 160, "window_height": 120,
                         "extra_args": ["--/renderer/skipWhileMinimized=false","--portable-root","/root/autodl-tmp/vla-project/checks/mycobot-render-audit-20261115/no-denoise/equivalent-render-probe-28122/bench-kit"],
                         "renderer": "PathTracing", "samples_per_pixel_per_frame": 64, "denoiser": False})
    try:
        from mycobot_scene import ROOT, config
        cfg = config() if args.config is None else config(args.config)
        if args.balance_sampling and (
            not cfg.get("advanced_shapes") or args.policy_port or
            args.direction_bin is not None or args.yaw_bin is not None
        ):
            cli.error("Balanced expert sampling requires the advanced config without fixed bins")
        if args.direction_bin is not None or args.yaw_bin is not None:
            if not cfg.get("advanced_shapes"):
                cli.error("Stratified sampling requires the advanced workspace configuration")
            if args.yaw_bin is not None and args.shape not in ("box","cylinder-side"):
                cli.error("Yaw bins apply to box and cylinder-side")
            cfg["sampling"] = {"direction":args.direction_bin,"yaw":args.yaw_bin}
        if args.shape in ("sphere","cylinder-side") and not cfg.get("advanced_shapes"):
            cli.error("This shape requires the advanced workspace configuration")
        if args.policy_horizon_seconds is not None and (
            not args.policy_port or not 1 <= args.policy_horizon_seconds <= cfg["task"]["max_episode_seconds"]
        ):
            cli.error("A custom horizon requires policy evaluation and must be within the configured maximum.")
        lo, hi = cfg["seed_ranges"][args.split]
        if replay and any(not lo <= seed <= hi for seed in replay):
            cli.error("A replay seed is outside the requested split")
        if trials and any(not lo <= seed <= hi for seed in trials):
            cli.error("A trial seed is outside the requested split")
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
        episodes = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in args.output.glob("*/episode.json")
            if not path.parent.name.endswith(".partial")
        ]
        existing = {episode["seed"] for episode in episodes}
        accepted = sum(
            bool(episode["success"]) and episode["shape"] == args.shape and episode["split"] == args.split
            and not episode.get("replay_of")
            for episode in episodes
        )
        attempted = 0
        successes = 0
        result = 4
        max_attempts = args.max_attempts or args.count
        selected_seeds = sorted(trials or replay) if trials or replay else range(args.seed, hi + 1)
        for seed in selected_seeds:
            if seed in existing:
                continue
            if not replay and not trials and attempted >= max_attempts:
                break
            if args.min_free_gb:
                from shutil import disk_usage
                if disk_usage(args.output).free < args.min_free_gb * 1e9:
                    print("COLLECTION_STOP disk_space", args.min_free_gb, flush=True)
                    break
            if args.balance_sampling:
                index = accepted + successes
                direction = index % 8
                yaw = (index // 8 + direction) % 6 if args.shape in ("box", "cylinder-side") else None
                cfg["sampling"] = {"direction": direction, "yaw": yaw}
            if replay:
                scene = replay[seed]
                cfg["sampling"] = scene["sampling"]
                args.appearance = scene["appearance"]
                args.physics_only = scene["physics_only"]
                args.replay_of = scene
            if trials:
                case = trials[seed]
                args.shape = case["shape"]
                args.appearance = case["appearance"]
                cfg["sampling"] = case["sampling"]
            args.seed = seed
            attempted += 1
            print("EPISODE_START", args.split, args.shape, seed, flush=True)
            with TemporaryDirectory(dir=args.output, prefix=".scene-") as work:
                result = execute(app, args, cfg, Path(work))
            successes += result == 0
            if not replay and not trials and (attempted if args.policy_port else successes) >= args.count:
                break
        print("COLLECTION_SUMMARY", {"attempts": attempted, "successes": successes}, flush=True)
        if trials:
            return 0 if attempted + len(set(trials) & existing) == len(trials) else 4
        if replay:
            return 0 if attempted + len(set(replay) & existing) == len(replay) else 4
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
