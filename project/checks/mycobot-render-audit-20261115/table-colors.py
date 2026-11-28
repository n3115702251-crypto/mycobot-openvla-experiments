from pathlib import Path
from PIL import Image, ImageDraw
import json, math
R=Path.cwd()/"runs/mycobot-formal-180-rim-20261114/validation-7200-physx-table"
P=Path.cwd()/"checks/mycobot-render-audit-20261115"
seeds={1800000,1801001,1800003,1802003,1804003,1804005}
items=[]
for f in (R/"episodes").glob("*/episode.json"):
 d=json.loads(f.read_text())
 if d["seed"] in seeds:items.append(d)
canvas=Image.new("RGB",(900,454),"#F7F6F2")
draw=ImageDraw.Draw(canvas)
draw.text((24,17),"TABLE MATERIAL COLORS USED IN THE 10 MATCHED SCENES",fill="#241f1a")
for i,d in enumerate(sorted(items,key=lambda x:x["seed"])):
 x=24+292*(i%3);y=47+190*(i//3)
 c=d["appearance"]["table_color"]
 def srgb(v):
  return round(255*(12.92*v if v<=0.0031308 else 1.055*v**(1/2.4)-.055))
 draw.rounded_rectangle((x,y,x+266,y+132),radius=9,fill=tuple(map(srgb,c)))
 draw.text((x,y+141),str(d["seed"])+("  nominal (fixed)" if d["appearance"]["profile"]=="nominal" else "  everyday"),fill="#241f1a")
 draw.text((x,y+159),"Linear RGB  "+"  ".join(f"{v:.3f}" for v in c),fill="#4f4742")
draw.text((24,430),"Material values converted to sRGB. Scene lighting changes their appearance in camera frames.",fill="#4f4742")
canvas.save(P/"matched-table-colors.png")
