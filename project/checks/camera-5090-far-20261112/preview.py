"""Render the project's observation camera for visual scene acceptance."""
import argparse
import traceback
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("scene", type=Path)
parser.add_argument("image", type=Path)
args = parser.parse_args()

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})
try:
    import numpy as np
    from PIL import Image
    from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
    import omni.replicator.core as rep

    import json
    from mycobot_scene import ROOT, config, make_episode_scene
    cfg = config()
    spec = json.loads((args.image / "candidates.json").read_text())
    start, goal, size, _ = make_episode_scene(args.scene, ROOT / cfg["scene"], cfg, spec["shape"], spec["scene_seed"], "nominal")
    print("PREVIEW_SCENE", start, goal, size, flush=True)
    opened, _ = open_stage(str(args.scene))
    if not opened:
        raise RuntimeError(f"Cannot open {args.scene}")
    for _ in range(350):
        if not is_stage_loading():
            break
        app.update()
    else:
        raise RuntimeError("The scene did not finish opening")
    import json
    import omni.timeline
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from isaacsim.core.experimental.prims import Articulation
    from mycobot_robot import ARM_JOINTS, GRIPPER_JOINT

    import omni.usd
    stage = omni.usd.get_context().get_stage()
    robot = stage.GetPrimAtPath("/World/MyCobot")
    root = next(p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    cfg_path = ROOT / "configs/mycobot-collection.json"
    from mycobot_collect import configure_physics

    cfg = json.loads(cfg_path.read_text())
    calibration = cfg["robot_calibration"]
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        followers = configure_physics(stage, "/World/MyCobot",
                                      cfg_path.parent.parent / cfg["robot_urdf"],
                                      cfg["task"]["joint_drives"])
    arm = Articulation(str(root.GetPath()))
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(5):
        app.update()
    joints = list(ARM_JOINTS) + [GRIPPER_JOINT] + list(followers)
    indices = arm.get_dof_indices(joints).numpy().tolist()
    opened = calibration["gripper_open_rad"]
    follower_positions = [multiplier * opened + offset for multiplier, offset in followers.values()]
    home = [calibration["home_joints_rad"] + [opened] + follower_positions]
    arm.set_dof_positions(home, dof_indices=indices)
    arm.set_dof_velocities(np.zeros((1, len(indices))), dof_indices=indices)
    arm.set_dof_position_targets(home, dof_indices=indices)
    for _ in range(6):
        app.update()
    timeline.pause()

    def capture(camera_path, destination):
        product = rep.create.render_product(camera_path, tuple(spec["resolution"]))
        color = rep.AnnotatorRegistry.get_annotator("rgb")
        color.attach(product)
        try:
            rep.orchestrator.set_capture_on_play(False)
            for _ in range(6):
                app.update()
                rep.orchestrator.step(rt_subframes=12, delta_time=0.0, pause_timeline=False)
                image = np.asarray(color.get_data())
                print("RGB_FRAME", camera_path, image.shape, image.dtype, flush=True)
                if image.shape[:2] == tuple(reversed(spec["resolution"])) and image.dtype == np.uint8 and image[..., :3].std() > 3:
                    Image.fromarray(image[..., :3]).save(destination)
                    print("OBSERVATION_CAMERA_RENDER_OK", destination, flush=True)
                    return
            raise RuntimeError(f"No usable RGB frame from {camera_path}")
        finally:
            color.detach(product)
            product.destroy()

    camera_path = cfg["camera"]["prim"]
    camera = UsdGeom.Xformable(stage.GetPrimAtPath(camera_path))
    def capture_set(candidates, prefix=""):
        for candidate in candidates:
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                pose = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*candidate["position"]), Gf.Vec3d(*spec["look_at"]), Gf.Vec3d(0, 0, 1)).GetInverse()
                transform = camera.GetOrderedXformOps()
                assert len(transform) == 1, transform
                transform[0].Set(pose)
            capture(camera_path, args.image / (prefix + candidate["id"] + ".png"))

    capture_set(spec["candidates"])
    timeline.play()
    app.update()
    preclose = [spec["preclose_joints"] + [opened] + follower_positions]
    arm.set_dof_positions(preclose, dof_indices=indices)
    arm.set_dof_velocities(np.zeros((1, len(indices))), dof_indices=indices)
    arm.set_dof_position_targets(preclose, dof_indices=indices)
    app.update()
    timeline.pause()
    measured = arm.get_dof_positions(dof_indices=indices).numpy()[0][:6]
    print("PRECLOSE_JOINT_MAX_ERROR_RAD", float(np.max(np.abs(measured-spec["preclose_joints"]))), flush=True)
    capture_set(spec["candidates"] + spec["side_candidates"], "grasp-")
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
