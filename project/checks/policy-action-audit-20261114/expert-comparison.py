from collections import Counter,defaultdict
from pathlib import Path
import json,math,sys
import numpy as np
from scipy.spatial.transform import Rotation
P=Path.cwd()
sys.path.insert(0,str(P/"tools"))
from mycobot_robot import Arm, make_transform, in_workspace
from mycobot_workspace import transfer_waypoints
from mycobot_history import RobotHistory
root=P/"runs/mycobot-formal-180-rim-20261114"
data=P/"data/mycobot-mixed-180-rim-20261114/episodes"
cfg=json.loads((P/"configs/mycobot-collection-rounded-rim.json").read_text())
arm=Arm(P/cfg["robot_urdf"],cfg["robot_calibration"]["tcp_offset_m"])
def get(step,seed):
 p,=(root/f"validation-{step}-physx-table/episodes").glob(f"*-{seed}-*/episode.json")
 return json.loads(p.read_text())
for seed in (1801001,1803002):
 d=get(7200,seed)
 q=np.array(d["steps"][0]["joints"])
 xyz=np.array(d["start_m"])
 yaw=Rotation.from_quat(d["start_object_quat_xyzw"]).as_euler("xyz")[2]
 reference=Rotation.from_euler("xyz",cfg["robot_calibration"]["tcp_down_rpy_rad"])
 down=Rotation.from_euler("z",(yaw+np.pi/2)%np.pi-np.pi/2)*reference
 try:
  q=arm.solve(make_transform(xyz+[0,0,.045],down),q)
  print("EXACT CASE",seed,"yaw",round(math.degrees(yaw),1),"pregrasp joints",np.round(np.degrees(q),1).tolist())
  q=arm.solve(make_transform(xyz,down),q)
  print("EXACT CASE",seed,"grasp joints",np.round(np.degrees(q),1).tolist(), "pose z",arm.fk(q)[2,3])
 except ValueError as exc: print("exact offline error",seed,exc)
for seed, points in [(1800003, (24,25,29,30,59,60,61)),(1803004,(49,53,54,55,56)),(1803001,(32,34,36,37,40))]:
 d=get(9600,seed)
 w=d["workspace"]
 way=transfer_waypoints(w,np.array(d["start_m"]),np.array(d["goal_m"]),np.array(d["start_object_half_xy_m"]))
 def xy_mm(a):
  return np.round(np.asarray(a[:2])*1000,1).tolist()
 print("ROUTE",seed,xy_mm(d["start_m"]),xy_mm(d["goal_m"]),[xy_mm(p) for p in way])
 for i in points:
  s=d["steps"][i]
  if s["terminal"]:continue
  target=np.array(d["goal_m"][:2])-np.array(s["object_m"][:2])
  req=np.array(s["policy"]["requested_action"][:2])
  score=float(req@target/(np.linalg.norm(req)*np.linalg.norm(target)))
  print("move",i,xy_mm(s["object_m"]),xy_mm(req),round(score,2))
frames=[]; per_shape=defaultdict(list)
for p in data.glob("train-*/episode.json"):
 d=json.loads(p.read_text())
 if d["shape"] not in ("box","cylinder-side","cube","sphere"):continue
 s=d["steps"][:-1]
 close=next(i for i,x in enumerate(s) if x["action"][-1]==0)
 lift=next((i for i in range(close,len(s)) if s[i]["object_m"][2]-d["start_m"][2]>=.025),None)
 if lift is None:continue
 release=next((i for i in range(lift,len(s)) if s[i]["action"][-1]==1),None)
 if release is None:continue
 a=np.array(s[release]["object_m"])-d["goal_m"]
 stay=np.array(s[release]["tcp"][:2])-s[close]["tcp"][:2]
 ref=dict(shape=d["shape"],seed=d["seed"],first_open_gap_mm=round(float(np.linalg.norm(a[:2]))*1000,2),
          first_open_dz_mm=round(float(a[2])*1000,2),travel_mm=round(float(np.linalg.norm(stay))*1000,2),
          reroute=any(x.get("expert_phase")=="transfer_via" for x in s),rim=bool(d.get("target_rim")))
 per_shape[d["shape"]].append(ref)
 for i in range(lift,release+1):
  x=s[i]
  gap=math.dist(x["object_m"][:2],d["goal_m"][:2])
  travel=math.dist(x["tcp"][:2],s[close]["tcp"][:2])
  if .17<=travel<=.19 and in_workspace(np.array(x["tcp"][:3])+x["action"][:3]):
   frames.append((d["shape"],i==release,gap, x["object_m"][2]-d["goal_m"][2], x.get("expert_phase")))
for shape, ds in per_shape.items():
 print("TRAIN RELEASE",shape,len(ds), "xy p50/p95/max", np.round(np.percentile([d["first_open_gap_mm"] for d in ds],[50,95,100]),1).tolist(),
  "z p50/p95/max",np.round(np.percentile([d["first_open_dz_mm"] for d in ds],[50,95,100]),1).tolist(),
  "via",sum(d["reroute"] for d in ds))
for k,v in Counter((shape, release) for shape,release,gap,dz,phase in frames if gap>.06 or release).items(): print("TRAIN TRAVEL 17-19cm, far if closed",k,v)
