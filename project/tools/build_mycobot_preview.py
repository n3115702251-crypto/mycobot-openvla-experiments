import json,sys
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics
from mycobot_scene import ROOT,config,make_episode_scene,camera_info
cfg=config()
base=ROOT/'assets/mycobot/tabletop-mycobot.usda'
stage=Usd.Stage.Open(str(base))
assert stage and not stage.GetCompositionErrors()
robot=stage.GetPrimAtPath('/World/MyCobot')
prims=list(Usd.PrimRange(robot,Usd.TraverseInstanceProxies()))
roots=[str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
meshes=[p for p in prims if p.IsA(UsdGeom.Mesh)]
assert len(roots)==1 and len(meshes)>=12, (roots,len(meshes))
assert any('gripper_controller'==p.GetName() for p in prims),[str(p.GetPath()) for p in prims if 'gripper' in p.GetName().lower()][:20]
bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(robot).ComputeAlignedRange()
size=list(bounds.GetSize())
assert .1<max(size)<.7, size
print('ROBOT_VERIFIED',len(meshes),roots,size,flush=True)
path=ROOT/'assets/mycobot/pick-and-place-preview.usda'
if path.exists(): raise FileExistsError(path)
start,goal,size,appearance=make_episode_scene(path,base,cfg,'cube',83,'nominal')
preview=Usd.Stage.Open(str(path))
assert preview and not preview.GetCompositionErrors()
assert all(preview.GetPrimAtPath(p) for p in ('/World/Table','/World/MyCobot','/World/Object','/World/Target','/World/ObservationCamera'))
print('PREVIEW_STAGE_OK',path,'object',start.tolist(),'goal',goal.tolist(),'camera',camera_info(preview,cfg),flush=True)
cfg_path=ROOT/'configs/mycobot-collection.json'
if cfg['scene']=='assets/mycobot/tabletop.usda' and not cfg['camera']['confirmed']:
    cfg['scene']='assets/mycobot/tabletop-mycobot.usda'
    tmp=cfg_path.with_name(cfg_path.name+'.attach.tmp')
    tmp.write_text(json.dumps(cfg,indent=2)+'\n')
    tmp.replace(cfg_path)
