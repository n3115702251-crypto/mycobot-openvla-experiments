
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import json

root = Path.cwd()
old_base = root/'data/mycobot-mixed-180-rim-20261114/episodes'
new_base = root/'data/mycobot-mixed-180-rim-validation-v2'
refresh = new_base/'validation-recapture/episodes'
rows = [
    ('Cube',1640000,True), ('Rectangular block',1650000,True), ('Upright cylinder',1660001,True),
    ('Horizontal cylinder',1670000,False), ('Sphere',1680001,False),
]
width, height = 640, 480
margin, gap, header, row_header = 18, 16, 84, 48
sheet = Image.new('RGB',(width*2+margin*2+gap,header+len(rows)*(row_header+height+gap)+4),'#eef2f4')
draw = ImageDraw.Draw(sheet)
normal = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
bold = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22)
draw.text((margin,20),'Original validation image',font=bold,fill='#142237')
draw.text((margin+width+gap,20),'Revised validation image',font=bold,fill='#142237')
draw.text((margin,50),'Frames before the claw closes',font=normal,fill='#43556e')
draw.text((margin+width+gap,50),'Same scene, same camera',font=normal,fill='#43556e')
detail=[]
for row,(label,seed,replaced) in enumerate(rows):
    anchor_y=header+row*(row_header+height+gap)
    for col,parent in enumerate((old_base, refresh if replaced else old_base)):
        x=margin+col*(width+gap)
        f=next(parent.glob(f'validation-*-{seed}-*/episode.json'))
        m=json.loads(f.read_text())
        assert m['success']
        idx=max(0,next(i for i,step in enumerate(m['steps']) if step['action'][6]==0 and not step['terminal'])-1)
        step=m['steps'][idx]
        picture=f.parent/step['image']
        with Image.open(picture) as im:
            assert im.size==(1280,960)
            sheet.paste(im.resize((width,height),Image.Resampling.LANCZOS),(x,anchor_y+row_header))
        suffix=('Old' if col==0 else ('OptiX recapture' if replaced else 'Original retained'))
        draw.text((x,anchor_y+9),f'{label}  |  {seed}  |  {suffix}',font=normal,fill='#192b45')
        detail.append(dict(seed=seed,type=label,ref=suffix,image=str(picture),frame=idx,timestamp=step['timestamp']))
sheet.save(new_base/'validation-examples.png')
(new_base/'validation-example-sources.json').write_text(json.dumps(detail,indent=2)+'\n')
print('VALIDATION_EXAMPLES_READY',sheet.size,len(detail),flush=True)
