"""Create the editable USD workspace and deterministic episode scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from mycobot_workspace import bounds, sample_placement

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs/mycobot-collection.json"
SHAPES = {
    "cube": (0.024, 0.024, 0.024),
    "box": (0.030, 0.020, 0.020),
    "cylinder": (0.022, 0.022, 0.026),
}
ADVANCED_SHAPES = {
    **SHAPES,
    "sphere": (0.024, 0.024, 0.024),
    "cylinder-side": (0.026, 0.022, 0.022),
}


def config(path=CONFIG):
    return json.loads(path.read_text(encoding="utf-8"))


def place(prim, position, scale=None):
    ops = UsdGeom.Xformable(prim)
    ops.ClearXformOpOrder()
    ops.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    if scale is not None:
        ops.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def cube(stage, path, position, size, color, collision=False):
    geom = UsdGeom.Cube.Define(stage, path)
    geom.CreateSizeAttr(1.0)
    geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    place(geom.GetPrim(), position, size)
    if collision:
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    return geom.GetPrim()


def paint(stage, prim, name, color, roughness):
    material = UsdShade.Material.Define(stage, f"/World/Materials/{name}")
    shader = UsdShade.Shader.Define(stage, f"/World/Materials/{name}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    from pxr import Sdf
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def make_base(path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Keep camera edits by choosing a new path: {path}")
    stage = Usd.Stage.CreateNew(str(path))
    world = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(world)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    cube(stage, "/World/Table", (0.13, 0, -0.026), (0.55, 0.54, 0.05),
         (0.42, 0.40, 0.36), collision=True)
    cube(stage, "/World/Backdrop", (-0.152, 0, 0.19), (0.006, 0.54, 0.38), (0.62, 0.62, 0.61))
    dome = UsdLux.DomeLight.Define(stage, "/World/AmbientLight")
    dome.CreateIntensityAttr(450.0)
    light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    light.CreateIntensityAttr(950.0)
    light.CreateAngleAttr(12.0)
    UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(27, -34, 20))
    cam_cfg = cfg["camera"]
    camera = UsdGeom.Camera.Define(stage, cam_cfg["prim"])
    camera.CreateFocalLengthAttr(float(cam_cfg["focal_mm"]))
    camera.CreateHorizontalApertureAttr(24)
    width, height = cam_cfg["resolution_wh"]
    camera.CreateVerticalApertureAttr(24 * height / width)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 10))
    view = Gf.Matrix4d(1).SetLookAt(Gf.Vec3d(*cam_cfg["position_m"]),
                                      Gf.Vec3d(*cam_cfg["look_at_m"]), Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(camera).AddTransformOp().Set(view.GetInverse())
    robot = stage.DefinePrim("/World/MyCobot", "Xform")
    asset = ROOT / cfg["robot_usd"]
    if asset.exists():
        robot.GetReferences().AddReference(str(asset))
    stage.GetRootLayer().Save()


def camera_info(stage, cfg):
    cam = UsdGeom.Camera(stage.GetPrimAtPath(cfg["camera"]["prim"]))
    if not cam:
        raise ValueError("ObservationCamera is missing from the scene")
    pose = UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return {
        "version": cfg["camera"]["version"],
        "prim": cfg["camera"]["prim"],
        "resolution_wh": cfg["camera"]["resolution_wh"],
        "usd_camera_to_world": [[float(x) for x in row] for row in pose],
        "focal_length": cam.GetFocalLengthAttr().Get(),
        "horizontal_aperture": cam.GetHorizontalApertureAttr().Get(),
        "vertical_aperture": cam.GetVerticalApertureAttr().Get(),
    }


def draw_workspace(stage, workspace):
    if "outer_radius_m" in workspace:
        draw_annular_workspace(stage, workspace)
        return
    (xmin,ymin),(xmax,ymax) = bounds(workspace)
    w = workspace["line_width_m"]
    # Draw outside the sampled area so the yellow inner edge is the boundary.
    edges = (
        (xmin-w/2,(ymin+ymax)/2,w,ymax-ymin+2*w),
        (xmax+w/2,(ymin+ymax)/2,w,ymax-ymin+2*w),
        ((xmin+xmax)/2,ymin-w/2,xmax-xmin,w),
        ((xmin+xmax)/2,ymax+w/2,xmax-xmin,w),
    )
    for i,(x,y,dx,dy) in enumerate(edges):
        cube(stage,f"/World/WorkspaceYellow/Edge{i}",(x,y,-.00065),(dx,dy,.0003),(1,.79,.015))


def draw_annular_workspace(stage, workspace):
    inner,outer = workspace["inner_radius_m"],workspace["outer_radius_m"]
    rear,w = workspace["rear_clearance_m"],workspace["line_width_m"]
    def arc(r):
        end = np.arccos(-rear/r)
        return [(r*np.cos(a),r*np.sin(a)) for a in np.linspace(-end,end,121)]
    outer_edge,inner_edge = arc(outer),arc(inner)
    boundary = outer_edge + inner_edge[::-1]
    points = []
    for p,q in zip(boundary, boundary[1:]+boundary[:1]):
        p,q = np.asarray(p),np.asarray(q)
        delta = q-p
        outward = w*np.array([delta[1],-delta[0]])/np.linalg.norm(delta)
        points.extend(Gf.Vec3f(float(x),float(y),-.0005) for x,y in (p,p+outward,q+outward,q))
    geom = UsdGeom.Mesh.Define(stage,"/World/WorkspaceYellow")
    geom.CreatePointsAttr(points)
    geom.CreateFaceVertexCountsAttr([4]*len(boundary))
    geom.CreateFaceVertexIndicesAttr(list(range(len(points))))
    geom.CreateSubdivisionSchemeAttr("none")
    geom.CreateDoubleSidedAttr(True)
    geom.CreateDisplayColorAttr([Gf.Vec3f(1,.79,.015)])


def add_target_ramp(stage, name, center, outward, half_width, width, height, tabletop_z):
    """Build a solid rounded rim with a half-elliptic cross section."""
    normal = np.asarray(outward)
    tangent = np.array([-normal[1], normal[0]])
    angles = np.linspace(0, np.pi, 13)
    profile = [(width * (1 - np.cos(theta)) / 2, height * np.sin(theta)) for theta in angles]
    n = len(profile)
    points = []
    for end in (-1, 1):
        for radial, z in profile:
            offset = half_width + radial
            xy = center + normal * offset + tangent * end * offset
            points.append(Gf.Vec3f(float(xy[0]), float(xy[1]), tabletop_z + float(z)))
    faces = [list(reversed(range(n))), list(range(n, 2*n))]
    faces.extend([i, (i+1) % n, (i+1) % n + n, i+n] for i in range(n))
    mesh = UsdGeom.Mesh.Define(stage, f"/World/Target/{name}")
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(.19, .38, .32)])
    mesh.CreateDoubleSidedAttr(True)
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")


def make_episode_scene(path, base, cfg, shape, seed, appearance_name):
    rng = np.random.default_rng(seed)
    stage = Usd.Stage.CreateNew(str(path))
    base_stage = Usd.Stage.Open(str(base.resolve()))
    stage.GetRootLayer().subLayerPaths = [str(base.resolve())]
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(base_stage))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(base_stage))
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetTimeCodesPerSecond(cfg["task"]["physics_hz"])
    stage.SetFramesPerSecond(cfg["task"]["physics_hz"])
    if not stage.GetPrimAtPath("/World/MyCobot"):
        raise ValueError("Base scene is missing the robot root")
    advanced = cfg.get("advanced_shapes", False)
    size = (ADVANCED_SHAPES if advanced else SHAPES)[shape]
    yaw = 0.
    if advanced and shape in ("box","cylinder-side"):
        yaw_bin = cfg.get("sampling",{}).get("yaw")
        low = -90 if yaw_bin is None else -90+30*yaw_bin
        high = 90 if yaw_bin is None else low+30
        yaw = float(np.random.default_rng(np.random.SeedSequence([seed,1])).uniform(low,high))
    angle = np.deg2rad(yaw)
    planar_rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    object_half = np.abs(planar_rotation) @ (np.array(size[:2])/2)
    center_z = size[2] / 2
    workspace = cfg.get("workspace")
    if workspace is None:
        start = np.array([rng.uniform(0.145, 0.187), rng.uniform(-0.072, -0.048), center_z])
        goal = np.array([rng.uniform(0.145, 0.187), rng.uniform(0.048, 0.072), center_z])
    else:
        target_border = cfg["task"].get("target_rim", {}).get("width_m", .004)/2
        start_xy, goal_xy = sample_placement(workspace, rng, object_half,
                                             cfg["task"]["target_half_width_m"]+target_border,
                                             cfg.get("sampling",{}).get("direction"))
        start = np.r_[start_xy, center_z]
        goal = np.r_[goal_xy, center_z]
        draw_workspace(stage, workspace)
        cam_cfg = cfg["camera"]
        camera = UsdGeom.Xformable(stage.GetPrimAtPath(cam_cfg["prim"]))
        camera.GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*cam_cfg["position_m"]), Gf.Vec3d(*cam_cfg["look_at_m"]), Gf.Vec3d(0,0,1)).GetInverse())
    color = (0.68, 0.36, 0.16)
    if shape in ("cylinder","cylinder-side"):
        geom = UsdGeom.Cylinder.Define(stage, "/World/Object")
        geom.CreateAxisAttr("X" if shape == "cylinder-side" else "Z")
        geom.CreateRadiusAttr(.011)
        geom.CreateHeightAttr(.026)
        obj = geom.GetPrim()
        place(obj, start)
        UsdPhysics.CollisionAPI.Apply(obj)
    elif shape == "sphere":
        geom = UsdGeom.Sphere.Define(stage,"/World/Object")
        geom.CreateRadiusAttr(size[0]/2)
        obj = geom.GetPrim()
        place(obj,start)
        UsdPhysics.CollisionAPI.Apply(obj)
    else:
        obj = cube(stage, "/World/Object", start, size, color, collision=True)
    if yaw:
        transform = UsdGeom.Xformable(obj)
        ops = transform.GetOrderedXformOps()
        rotate = transform.AddRotateZOp()
        rotate.Set(yaw)
        transform.SetXformOpOrder([ops[0],rotate,*ops[1:]])
    UsdPhysics.RigidBodyAPI.Apply(obj)
    mass = UsdPhysics.MassAPI.Apply(obj)
    wood = cfg["task"].get("wood_sphere") if shape == "sphere" else None
    if wood:
        mass.CreateDensityAttr(float(wood["density_kg_m3"]))
        material = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/WoodSphereContact")
        physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physical.CreateStaticFrictionAttr(float(wood["static_friction"]))
        physical.CreateDynamicFrictionAttr(float(wood["dynamic_friction"]))
        physical.CreateRestitutionAttr(float(wood["restitution"]))
        for collider in (obj, stage.GetPrimAtPath("/World/Table")):
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(
                material, UsdShade.Tokens.weakerThanDescendants, materialPurpose="physics"
            )
    else:
        mass.CreateMassAttr(float(cfg["task"]["object_mass_kg"]))
    h = cfg["task"]["target_half_width_m"]
    rim = cfg["task"].get("target_rim")
    if rim:
        table = stage.GetPrimAtPath("/World/Table")
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        tabletop_z = bbox.ComputeWorldBound(table).ComputeAlignedRange().GetMax()[2]
        for i, outward in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
            add_target_ramp(stage, f"Ramp{i}", goal[:2], outward, h - rim["width_m"]/2,
                            rim["width_m"], rim["height_m"], tabletop_z)
    else:
        for i, (dx, dy, w, d) in enumerate([(h, 0, .004, 2*h), (-h, 0, .004, 2*h),
                                            (0, h, 2*h, .004), (0, -h, 2*h, .004)]):
            cube(stage, f"/World/Target/Edge{i}", (goal[0]+dx, goal[1]+dy, .0002),
                 (w, d, .0004), (.19, .38, .32))
    profile = cfg["appearance"]["profiles"][appearance_name]
    light_multiplier = float(rng.uniform(*profile["light_multiplier"]))
    temperature = float(rng.uniform(*profile["temperature_k"]))
    light = UsdLux.DistantLight(stage.GetPrimAtPath("/World/KeyLight"))
    light.GetIntensityAttr().Set(950 * light_multiplier)
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(temperature)
    UsdGeom.Xformable(light).GetOrderedXformOps()[0].Set(
        Gf.Vec3f(27 + float(rng.uniform(-10, 10)) if appearance_name != "nominal" else 27, -34, 20))
    table_color = rng.uniform(*profile["table_color"])
    roughness = float(rng.uniform(*profile["roughness"]))
    paint(stage, stage.GetPrimAtPath("/World/Table"), "Table", table_color, roughness)
    object_roughness = roughness if appearance_name != "nominal" else .65
    paint(stage, obj, "Object", color, object_roughness)
    clutter = []
    for i in range(int(rng.integers(profile["clutter_count"][0], profile["clutter_count"][1] + 1))):
        location = (-.05 + .05*i, float(rng.uniform(.15, .22)), .017)
        cube(stage, f"/World/Background/Prop{i}", location, (.03, .024, .034), (.42, .45, .50))
        clutter.append(location)
    appearance = {"profile": appearance_name, "light_multiplier": light_multiplier,
                  "temperature_k": temperature, "table_color": table_color.tolist(),
                  "roughness": roughness, "clutter_positions_m": clutter}
    stage.GetRootLayer().Save()
    return start, goal, size, appearance


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    cfg = config()
    make_base(args.output.resolve(), cfg)
    stage = Usd.Stage.Open(str(args.output.resolve()))
    print(json.dumps(camera_info(stage, cfg), indent=2))
