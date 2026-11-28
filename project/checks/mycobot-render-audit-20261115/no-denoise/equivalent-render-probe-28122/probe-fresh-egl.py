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

    def observe():
        if args.probe_gate:
            render_product.hydra_texture.set_updates_enabled(True)
        started = perf_counter()
        before = SimulationManager.get_simulation_time()
        timeline.pause()
        try:
            for _ in range(3):
                import omni.graph.core as og
                dispatcher = og.get_node_by_path("/Render/PostProcess/SDGPipeline/PostProcessDispatcher")
                seen = dispatcher.get_compute_count() if dispatcher else 0
                rep.orchestrator.step(rt_subframes=args.capture_subframes, delta_time=0.0, pause_timeline=True,
                                      wait_for_render=False)
                begun = perf_counter()
                for updates in range(16):
                    rgb_check = np.asarray(rgb_annotator.get_data())
                    count = dispatcher.get_compute_count() if dispatcher else 0
                    print("DISPATCH",updates,seen,count,rgb_check.shape,flush=True)
                    if rgb_check.dtype == np.uint8 and rgb_check.shape[:2] == (height, width):
                        break
                    if perf_counter()-begun>20:
                        raise RuntimeError("Dispatcher did not return fresh RGB data")
                    app.update()
                else:
                    raise RuntimeError("Dispatcher did not return fresh RGB data")
                print("FRAME_RGB", rgb_check[...,:3].min(), rgb_check[...,:3].max(), rgb_check[...,:3].mean(), flush=True)
                from PIL import Image as ProbeImage
                ProbeImage.fromarray(rgb_check[..., :3]).save(args.output/f"frame-{len(list(args.output.glob('frame-*.png')))}.png")
                rgb = np.asarray(rgb_annotator.get_data())
                if rgb.dtype == np.uint8 and rgb.shape[:2] == (height, width):
                    image = rgb[..., :3].copy()
                    if image.std() > 3 and image.mean() > 8:
                        break
            else:
                raise RuntimeError("ObservationCamera returned no valid RGB frame")
        finally:
            if args.probe_gate:
                render_product.hydra_texture.set_updates_enabled(False)
            if not args.physics_only:
                timeline.play()
        if abs(SimulationManager.get_simulation_time() - before) > 1e-5:
            raise RuntimeError("Simulation advanced while capturing a control observation")
        q = robot.get_dof_positions(dof_indices=ids).numpy()[0].copy()
        if not np.isfinite(q).all():
            raise RuntimeError("Unexpected joint data")
        timings["capture"] += perf_counter() - started
        return q, arm.fk(q), image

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
    # Probe uses the official scene setup and the same physics and capture paths.
    import hashlib
    frames = []
    sample_times = []
    try:
        for tick, wrist_degree in enumerate((0, 5, 10, 5, 0, -5, -10, -5, 0)):
            q_request = home.copy()
            q_request[-1] += np.deg2rad(wrist_degree)
            if args.probe_gate:
                render_product.hydra_texture.set_updates_enabled(False)
            command(q_request, True)
            stamp = perf_counter()
            advance(1 / control_hz)
            q, tcp, image = observe()
            sample_times.append(perf_counter() - stamp)
            frames.append({
                "tick": tick,
                "joints": q.tolist(),
                "object_m": object_position().tolist(),
                "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "seconds": sample_times[-1],
            })
        (args.output / "probe.json").write_text(json.dumps({
            "gated": args.probe_gate, "frames": frames, "timing": timings,
            "warm_median_s": float(np.median(sample_times[2:])),
        }, indent=2))
        print("RENDER_PROBE_OK",args.probe_gate,round(float(np.median(sample_times[2:])),3), flush=True)
        return 0
    finally:
        timeline.stop()
        rgb_annotator.detach(render_product)
        render_product.destroy()
    recorder = EpisodeRecorder(args.output, {
        "split": args.split, "shape": args.shape, "seed": args.seed, "instruction": instruction,
        "camera": camera, "appearance": appearance, "source": "policy" if args.policy_port else "expert",
        "render_contract": {"mode": "PathTracing", "spp": 64, "denoiser_requested": False, "subframes": args.capture_subframes},
        "robot_calibration": calibration, "control_hz": control_hz,
        "simulation_drives": task["joint_drives"],
        "physics_advance": "direct" if args.physics_only else "app_update",
        "start_m": start.tolist(), "goal_m": goal.tolist(),
    })
    if wood_sphere:
        recorder.metadata["object_physics"] = {
            "material": "dry_wood_proxy",
            "density_kg_m3": wood_sphere["density_kg_m3"],
            "nominal_mass_kg": float(wood_sphere["density_kg_m3"] * (4/3) * np.pi * (size[0]/2)**3),
            "ball_table_static_friction": wood_sphere["static_friction"],
            "ball_table_dynamic_friction": wood_sphere["dynamic_friction"],
            "restitution": wood_sphere["restitution"],
        }
    t0 = SimulationManager.get_simulation_time()
    if sphere_overlap:
        recorder.metadata["goal_acceptance"] = "sphere_projection_overlap"
    if side_placement:
        recorder.metadata["side_cylinder_placement"] = side_placement
    if expert_motion:
        recorder.metadata["expert_motion"] = expert_motion
    if release_profile:
        recorder.metadata["controlled_release"] = release_profile
    release_substeps = []
    def trace_release_step(_step, _total):
        forces = obj.get_contact_force_matrix(dt=1/physics_hz).numpy()[0]
        linear, angular = obj.get_velocities()
        release_substeps.append({
            "timestamp_s": SimulationManager.get_simulation_time() - t0,
            "gripper_rad": float(robot.get_dof_positions(dof_indices=gripper).numpy()[0, 0]),
            "table_force_n": forces[0].tolist(),
            "finger_forces_n": dict(zip(release_contact_names, forces[1:].tolist(), strict=True)),
            "ball_linear_m_s": linear.numpy()[0].tolist(),
            "ball_angular_rad_s": angular.numpy()[0].tolist(),
        })

    previous = start
    phase_origin = None
    phase_duration = 0.0
    release_hold_q = None
    supported_tool_z = None
    side_place_drop = 0.0
    release_start_angle = None
    last_arm_target = home.copy()
    max_lift = 0.0
    phase = 0
    hold_since = None
    stable_since = None
    last_grip = True
    target_border = task.get("target_rim", {}).get("width_m", .004)/2
    valid_start = workspace is None or valid_placement(
        workspace, start[:2], goal[:2], object_half, task["target_half_width_m"]+target_border)
    if task.get("target_rim"):
        recorder.metadata["target_rim"] = task["target_rim"]
    if workspace is not None:
        recorder.metadata["workspace"] = workspace
        recorder.metadata["workspace_role"] = "initial_placement"
    if advanced:
        recorder.metadata["start_object_quat_xyzw"] = initial_rotation.as_quat().tolist()
        recorder.metadata["start_object_half_xy_m"] = object_half.tolist()
        recorder.metadata["sampling"] = cfg.get("sampling",{})
    if args.replay_of:
        expected_start = args.replay_of["start_m"]
        expected_goal = args.replay_of["goal_m"]
        recorder.metadata["replay_of"] = {
            "episode": args.replay_of["episode"],
            "start_difference_m": float(np.linalg.norm(start - expected_start)),
            "goal_difference_m": float(np.linalg.norm(goal - expected_goal)),
        }
    reason = "time_limit" if valid_start else "invalid_settled_placement"
    if preflight_error is not None:
        recorder.metadata["expert_ik_error"] = preflight_error
        reason = "expert_ik_preflight"
    period = 1 / control_hz
    phase_started = 0.0
    horizon = args.policy_horizon_seconds or task["max_episode_seconds"]
    if args.policy_port:
        recorder.metadata["policy_horizon_seconds"] = horizon
        recorder.metadata["policy_table_protection"] = "physx_collision_and_joint_drive_limits"
        recorder.metadata["score_terminal_observation"] = True
    if history is not None:
        recorder.metadata["history_version"] = history.version
    track_workspace_clearance = workspace is not None and "outer_radius_m" in workspace
    min_workspace_clearance = float("inf")

    def placement_flags(p, prior, grip_position, footprint):
        half_width = task["target_half_width_m"]
        offset = np.abs(p[:2] - goal[:2])
        if sphere_overlap:
            inside = np.linalg.norm(np.maximum(offset - half_width, 0.0)) < size[0] / 2
        else:
            inside = np.all(offset + footprint <= half_width)
        resting = abs(p[2] - goal[2]) <= .005 and np.linalg.norm(p - prior) <= .002
        opened_enough = abs(grip_position - opened) <= max(.015, .20 * abs(opened - closed))
        return bool(inside), bool(resting), bool(opened_enough)

    try:
        for tick in range(int(horizon * control_hz) if valid_start and preflight_error is None else 0):
            stamp = SimulationManager.get_simulation_time() - t0
            q, tcp, image = observe()
            p = object_position()
            actual_grip = float(robot.get_dof_positions(dof_indices=gripper).numpy()[0, 0])
            table_support_n = None
            finger_forces = None
            if release_profile and not args.policy_port and phases[phase][0] in ("place", "release", "retreat"):
                contact_forces = obj.get_contact_force_matrix(dt=1/physics_hz).numpy()[0]
                table_support_n = abs(float(contact_forces[0, 2]))
                if release_contact_names:
                    finger_forces = dict(zip(release_contact_names, contact_forces[1:].tolist(), strict=True))
            if not args.policy_port and stamp - phase_started > 9.0:
                reason = "stalled_" + phases[phase][0]
                break
            if args.commission and tick % (2 * control_hz) == 0:
                print("CHECKOUT", round(stamp, 3), phases[phase][0],
                      "tcp", tcp[:3, 3].round(4).tolist(), "object", p.round(4).tolist(),
                      "gripper_rad", round(actual_grip, 4), flush=True)
            max_lift = max(max_lift, float(p[2] - start[2]))
            lifted = max_lift >= task["minimum_lift_m"]
            footprint = object_footprint(object_orientation()) if advanced else np.linalg.norm(size[:2])/2
            if track_workspace_clearance:
                clearance = workspace_clearance(workspace, p[:2], footprint)
                min_workspace_clearance = min(min_workspace_clearance, clearance)
            inside, resting, opened_enough = placement_flags(p, previous, actual_grip, footprint)
            object_motion_xy = np.linalg.norm(p[:2]-previous[:2])
            previous_height = previous[2]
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
                if not within_policy_reach(requested):
                    reason = "policy_target_outside_workspace"
                    recorder.metadata["workspace_stop"] = {
                        "tick": tick, "target_m": requested.tolist(),
                        "observed_tcp_m": tcp[:3, 3].tolist(), "requested_action": action,
                    }
                    break
                policy_record = {
                    "requested_action": action, "requested_tcp_m": requested.tolist(),
                    "object_m": p.tolist(), "gripper_rad": actual_grip, "inside_goal": inside,
                    "resting": resting, "gripper_open": opened_enough,
                }
            else:
                name, position, grip, hold = phases[phase]
                if side_placement and name == "place":
                    settled_above_table = (
                        stamp - phase_started > .6 and object_motion_xy <= .001
                        and abs(p[2] - previous_height) <= .001
                        and np.linalg.norm(tcp[:2, 3] - position[:2]) <= .004
                        and p[2] - goal[2] > .0025
                    )
                    if settled_above_table:
                        side_place_drop = min(side_place_drop + .001, side_placement["max_extra_descent_m"])
                    position = position.copy()
                    position[2] -= side_place_drop
                if release_profile and name == "place" and "maximum_support_n" in release_profile:
                    minimum_support = release_profile["minimum_support_n"]
                    maximum_support = release_profile["maximum_support_n"]
                    if supported_tool_z is None and table_support_n >= minimum_support and inside:
                        supported_tool_z = float(arm.fk(last_arm_target)[2, 3])
                    if supported_tool_z is not None:
                        desired_load = np.clip(table_support_n, minimum_support, maximum_support)
                        correction = np.clip(.001 * (table_support_n - desired_load), -.00015, .00035)
                        supported_tool_z = float(np.clip(
                            supported_tool_z + correction, position[2],
                            goal[2] + release_profile.get("support_lift_limit_m", .004)
                        ))
                        position = position.copy()
                        position[2] = supported_tool_z
                target = make_transform(position, down)
                remaining = encode_action(tcp, target, grip)
                # The arm sags several millimetres while carrying an object.
                position_tolerance = {"descend": .003, "close": .006}.get(name, .005)
                near = (np.linalg.norm(remaining[:3]) <= position_tolerance
                        and np.linalg.norm(remaining[3:6]) <= .10)
                if centered_grasp and name in ("pregrasp", "descend"):
                    xy_error = float(np.linalg.norm(tcp[:2, 3] - start[:2]))
                    shift = float(np.linalg.norm(p[:2] - start[:2]))
                    if shift > centered_grasp["max_preclose_shift_m"]:
                        reason = "object_shifted_before_grasp"
                        break
                    near &= xy_error <= centered_grasp["max_center_error_m"]
                    near &= np.linalg.norm(remaining[3:6]) <= .06
                if expert_motion and name in smooth_phases:
                    near &= stamp - phase_started >= phase_duration - 1e-6
                if name == "close":
                    near &= (opened - actual_grip) >= .25 * (opened - closed)
                elif name == "place":
                    near &= abs(float(p[2] - goal[2])) <= (.0025 if rolling_object else .009)
                    if rolling_object:
                        near &= object_motion_xy <= .001
                    if side_placement:
                        near &= inside
                    if release_profile:
                        near &= inside and abs(float(p[2] - goal[2])) <= release_profile["height_tolerance_m"]
                        near &= table_support_n >= release_profile["minimum_support_n"]
                        near &= table_support_n <= release_profile.get("maximum_support_n", float("inf"))
                elif name == "release":
                    if release_hold_q is not None:
                        near = np.linalg.norm(release_hold_q - q) <= .08
                    near &= abs(actual_grip - opened) <= .04
                if near:
                    if hold_since is None:
                        hold_since = stamp
                    if stamp - hold_since >= hold - 1e-5 and phase < len(phases) - 1:
                        print("PHASE", name, round(stamp, 3), p.tolist(), flush=True)
                        if name == "lift" and not lifted:
                            reason = "object_did_not_lift"
                            break
                        if centered_grasp and name == "descend":
                            recorder.metadata["grasp_alignment"] = {
                                "preclose_xy_error_m": xy_error,
                                "preclose_object_shift_m": shift,
                            }
                        if (release_profile or side_placement) and name == "place":
                            release_hold_q = last_arm_target.copy()
                        if release_profile and name == "place":
                            release_start_angle = actual_grip
                            recorder.metadata["release_start"] = {
                                "time_s": stamp, "table_support_n": table_support_n,
                                "ball_center_m": p.tolist(), "gripper_rad": actual_grip,
                            }
                        phase += 1
                        phase_origin = tcp[:3, 3].copy()
                        phase_started = stamp
                        hold_since = None
                        next_name, position, grip, _ = phases[phase]
                        target = make_transform(position, down)
                        if expert_motion and next_name in smooth_phases:
                            distance = np.linalg.norm(position - phase_origin)
                            # Peak first and second derivatives of the unit quintic profile.
                            phase_duration = max(
                                expert_motion["minimum_phase_s"],
                                1.875 * distance / expert_motion["vertical_speed_m_s"],
                                np.sqrt(5.774 * distance / expert_motion["vertical_acceleration_m_s2"]),
                            )
                else:
                    hold_since = None
                tracking_table_load = phases[phase][0] == "place" and supported_tool_z is not None
                if expert_motion and phases[phase][0] in smooth_phases and not tracking_table_load:
                    progress = np.clip((stamp - phase_started + period) / phase_duration, 0., 1.)
                    fraction = progress**3 * (10. + progress * (-15. + 6. * progress))
                    target[:3, 3] = phase_origin + fraction * (position - phase_origin)
                action_to_target = encode_action(tcp, target, grip)
                if centered_grasp and phases[phase][0] == "descend":
                    action_to_target[2] = max(action_to_target[2], -centered_grasp["max_descent_step_m"])
                target, grip = decode_action(tcp, action_to_target, task)

            release_verified = grip and opened_enough
            if lifted and inside and resting and release_verified and (args.policy_port or phase == len(phases) - 1):
                if stable_since is None:
                    stable_since = stamp
                if stamp - stable_since >= task["settle_seconds"] - 1e-5:
                    reason = "placed_and_stable"
                    break
            else:
                stable_since = None

            release_compensation_m = 0.0
            try:
                if release_hold_q is not None and phases[phase][0] == "release":
                    target_q = release_hold_q
                    compensation = release_profile and release_profile.get("pad_sweep_compensation")
                    if compensation:
                        # Both mimic chains share this gripper-frame Y displacement.
                        angle = min(opened, actual_grip + release_profile["open_speed_rad_s"] * period)
                        travel = angle - release_start_angle
                        pivot = .016 * (np.cos(angle) - np.cos(release_start_angle))
                        pivot -= .027 * (np.sin(angle) - np.sin(release_start_angle))
                        taper = np.clip((.35 - travel) / .15, 0., 1.)
                        release_compensation_m = float(np.clip(
                            compensation["gain"] * pivot * taper,
                            -compensation["max_offset_m"], compensation["max_offset_m"],
                        ))
                        pose = arm.fk(release_hold_q)
                        pose[2, 3] += release_compensation_m
                        target_q = arm.solve(pose, q)
                else:
                    target_q = arm.solve(target, q)
            except ValueError as exc:
                if not args.policy_port and not expert_motion:
                    raise
                reason = "policy_ik_failed" if args.policy_port else "expert_ik_failed"
                recorder.metadata["policy_ik_error" if args.policy_port else "expert_ik_error"] = str(exc)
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
            write_started = perf_counter()
            recorder.append(image, action, stamp, q, pose_state(tcp))
            timings["write"] += perf_counter() - write_started
            if workspace is not None:
                recorder.steps[-1]["object_m"] = p.tolist()
                if track_workspace_clearance:
                    recorder.steps[-1]["object_workspace_clearance_m"] = clearance
                if not args.policy_port:
                    recorder.steps[-1]["expert_phase"] = phases[phase][0]
            if args.policy_port:
                recorder.steps[-1]["policy"] = policy_record
            if table_support_n is not None:
                recorder.steps[-1]["release_feedback"] = {
                    "table_support_n": table_support_n, "gripper_rad": actual_grip,
                }
                if finger_forces is not None:
                    recorder.steps[-1]["release_feedback"]["finger_forces_n"] = finger_forces
                if release_profile.get("pad_sweep_compensation"):
                    recorder.steps[-1]["release_feedback"]["wrist_z_offset_m"] = release_compensation_m
            command(target_q, grip, actual_grip)
            last_arm_target = target_q
            last_grip = grip
            if history is not None:
                history.issued(grip)
            trace_step = None
            if release_contact_names and args.physics_only and phases[phase][0] == "release":
                trace_step = trace_release_step
            advance(period, physics_callback=trace_step)

        q, tcp, image = observe()
        stamp = SimulationManager.get_simulation_time() - t0
        p = object_position()
        recorder.append(image, np.zeros(7), stamp, q, pose_state(tcp), terminal=True)
        if workspace is not None:
            recorder.steps[-1]["object_m"] = p.tolist()
        footprint = object_footprint(object_orientation()) if advanced else np.linalg.norm(size[:2])/2
        if track_workspace_clearance:
            clearance = workspace_clearance(workspace, p[:2], footprint)
            min_workspace_clearance = min(min_workspace_clearance, clearance)
            recorder.steps[-1]["object_workspace_clearance_m"] = clearance
        if args.policy_port:
            max_lift = max(max_lift, float(p[2] - start[2]))
            actual_grip = float(robot.get_dof_positions(dof_indices=gripper).numpy()[0, 0])
            inside, resting, opened_enough = placement_flags(p, previous, actual_grip, footprint)
            recorder.steps[-1]["policy"] = {
                "object_m": p.tolist(), "gripper_rad": actual_grip, "inside_goal": inside,
                "resting": resting, "gripper_open": opened_enough,
                "last_open_command": bool(last_grip), "stable_since_s": stable_since,
            }
            if (reason == "time_limit" and max_lift >= task["minimum_lift_m"] and last_grip
                    and inside and resting and opened_enough and stable_since is not None
                    and stamp-stable_since >= task["settle_seconds"]-1e-5):
                reason = "placed_and_stable"
        if release_substeps:
            recorder.metadata["release_substeps"] = release_substeps
        recorder.metadata["validation"] = {"max_lift_m": max_lift, "final_object_m": p.tolist()}
        if track_workspace_clearance:
            recorder.metadata["validation"]["min_object_workspace_clearance_m"] = min_workspace_clearance
        print("OBJECT_VALIDATION", recorder.metadata["validation"], flush=True)
        write_started = perf_counter()
        output = recorder.finish(reason == "placed_and_stable", reason)
        timings["write"] += perf_counter() - write_started
        print("EPISODE_TIMING", args.seed, len(recorder.steps),
              {k: round(v, 3) for k, v in timings.items()},
              "total", round(perf_counter() - episode_started, 3), flush=True)
        print("EPISODE_RESULT", reason, output, flush=True)
        return 0 if reason == "placed_and_stable" else 4
    finally:
        timeline.stop()
        rgb_annotator.detach(render_product)
        render_product.destroy()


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
                         "extra_args": ["--/renderer/skipWhileMinimized=false","--portable-root=/root/autodl-tmp/vla-project/checks/mycobot-render-audit-20261115/no-denoise/equivalent-render-probe-28122/fresh-kit-egl"],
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
