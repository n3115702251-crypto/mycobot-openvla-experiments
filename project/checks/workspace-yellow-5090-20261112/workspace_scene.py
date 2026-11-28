from pathlib import Path
import json
from pxr import Gf, Usd, UsdGeom
from mycobot_scene import ROOT, config as base_config, make_episode_scene as base_scene, camera_info, cube

SPEC=json.loads(Path(__file__).with_name('workspace.json').read_text())

def transform():
    return Gf.Matrix4d().SetLookAt(Gf.Vec3d(*SPEC['camera_position_m']),
            Gf.Vec3d(*SPEC['camera_look_at_m']),Gf.Vec3d(0,0,1)).GetInverse()

def config():
    cfg=base_config()
    cam=cfg['camera']
    pose=transform()
    cam.update(position_m=SPEC['camera_position_m'],look_at_m=SPEC['camera_look_at_m'],
               resolution_wh=SPEC['resolution_wh'],version='workbench-front-yellow-v1')
    cam['locked'].update(resolution_wh=SPEC['resolution_wh'],version=cam['version'],
                         usd_camera_to_world=[[float(pose[i][j]) for j in range(4)] for i in range(4)])
    return cfg

def make_episode_scene(path,base,cfg,shape,seed,appearance):
    start,goal,size,metadata=base_scene(path,base,cfg,shape,seed,appearance)
    scene=Usd.Stage.Open(str(path))
    case=SPEC['cases'][str(seed)]
    start[:2]=case['start_xy']
    goal[:2]=case['goal_xy']
    ob=UsdGeom.Xformable(scene.GetPrimAtPath('/World/Object'))
    ob.GetOrderedXformOps()[0].Set(Gf.Vec3d(*map(float,start)))
    half=cfg['task']['target_half_width_m']
    for i,(dx,dy) in enumerate(((half,0),(-half,0),(0,half),(0,-half))):
        edge=UsdGeom.Xformable(scene.GetPrimAtPath(f'/World/Target/Edge{i}'))
        edge.GetOrderedXformOps()[0].Set(Gf.Vec3d(float(goal[0]+dx),float(goal[1]+dy),.0002))
    bounds=SPEC['bounds_mm']
    xmin,xmax=(v/1000 for v in bounds['x'])
    ymin,ymax=(v/1000 for v in bounds['y'])
    w=SPEC['line_width_mm']/1000
    yellow=(1.0,.79,.015)
    for i,(x,y,a,b) in enumerate([
        (xmin,(ymin+ymax)/2,w,ymax-ymin+w),
        (xmax,(ymin+ymax)/2,w,ymax-ymin+w),
        ((xmin+xmax)/2,ymin,xmax-xmin,w),
        ((xmin+xmax)/2,ymax,xmax-xmin,w)]):
        cube(scene,f'/World/WorkspaceYellow/Edge{i}',(x,y,-.00065),(a,b,.0003),yellow)
    cam=UsdGeom.Xformable(scene.GetPrimAtPath(cfg['camera']['prim']))
    cam.GetOrderedXformOps()[0].Set(transform())
    scene.GetRootLayer().Save()
    return start,goal,size,metadata
