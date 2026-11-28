import math,sys,json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
P=Path.cwd()
sys.path.insert(0,str(P/"tools"))
from mycobot_robot import Arm
r=P/"runs/mycobot-formal-180-rim-20261114"
cfg=json.loads((P/"configs/mycobot-collection-rounded-rim.json").read_text())
cal=cfg["robot_calibration"]; arm=Arm(P/cfg["robot_urdf"],cal["tcp_offset_m"])
def load(step,seed):
 p,=(r/f"validation-{step}-physx-table/episodes").glob(f"*-{seed}-*/episode.json")
 return json.loads(p.read_text())
for seed in (1801001,1803002):
 for step in (7200,9600):
  d=load(step,seed)
  theta=Rotation.from_quat(d["start_object_quat_xyzw"]).as_euler("xyz")[2]
  target=Rotation.from_euler("z", (theta+np.pi/2)%np.pi-np.pi/2)*Rotation.from_euler("xyz",cal["tcp_down_rpy_rad"])
  print("wrist",seed,step,"target yaw in expert ref",round(math.degrees(theta),1))
  for i,s in enumerate(d["steps"]):
   pose=arm.fk(s["joints"])
   err=(target*Rotation.from_matrix(pose[:3,:3]).inv()).as_rotvec()
   # The fingers are opposed; the physical grasp axis can be treated modulo 180 degrees.
   dz = ((math.degrees(err[2])+90)%180)-90
   request=s.get("policy",{}).get("requested_action")
   if i%2==0 or s["terminal"]:
    print(i,"err",round(dz,1),"signed world z",round(math.degrees(err[2]),1),
      "pos err mm",round(1000*math.dist(s["tcp"][:2],d["start_m"][:2]),1),
      "tcp z mm",round(s["tcp"][2]*1000,1),
      "requested yaw",round(math.degrees(request[5]),1) if request else None)
data=P/"data/mycobot-mixed-180-rim-20261114/episodes"
newest=r/"validation-4800-physx-table"
for shape in ("box","cylinder-side"):
 longest=[]
 for p in data.glob(f"train-{shape}-*/episode.json"):
  d=json.loads(p.read_text())
  streak=top=0; sign=0
  for s in d["steps"][:-1]:
   if s["action"][6]==0:break
   a=s["action"][5]
   n=0 if abs(a)<math.radians(8) else (1 if a>0 else -1)
   streak=0 if n==0 else (streak+1 if n==sign else 1)
   sign=n; top=max(top,streak)
  longest.append(top)
 print("train max continuous yaw >=8 deg",shape,len(longest),"p50 p95 max",np.percentile(longest,[50,95,100]),"gte 10",sum(x>=10 for x in longest))
