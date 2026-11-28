from pathlib import Path
import json,sys,time,zipfile
run = Path(__file__).resolve().parent
pid = int((run/'run.pid').read_text())
ckpt = run/'checkpoints/step-00012000'
needed = ('adapter_config.json','adapter_model.safetensors','mycobot-policy.json','optimizer.pt','random-state.pt')
while 'TRAIN_COMPLETE' not in (run/'run.log').read_text():
    path = Path(f'/proc/{pid}/cmdline')
    if not path.is_file() or str(run/'run.py').encode() not in path.read_bytes().split(b'\0'):
        raise RuntimeError('Training ended without completion. Check training.log.')
    time.sleep(10)
assert all((ckpt/n).is_file() and (ckpt/n).stat().st_size for n in needed)
assert json.loads((run/'checkpoints/validation-00012000.json').read_text())['step'] == 12000
sys.path.insert(0,'/root/autodl-tmp/vla-project/runs/mycobot-formal-clean-13200-20261115/eval-only')
import evaluate_optix as evaluator
evaluator.R = run
cases = json.loads((run/'cases-12000-10.json').read_text())
tag='step-00012000-acceptance-10'
summary=evaluator.evaluate(tag,ckpt,cases,workers=1)
rows=summary['rows']
selected=[]
for success,quota in ((True,1),(False,3)):
    chosen_shapes=set()
    for row in rows:
        if row['success']==success and row['shape'] not in chosen_shapes and len(chosen_shapes)<quota:
            selected.append(row)
            chosen_shapes.add(row['shape'])
if len(selected)<3:
    selected.extend([row for row in rows if row not in selected][:3-len(selected)])
dest=run/tag/'representative-video-frames.zip'
tmp=dest.with_suffix('.partial')
with zipfile.ZipFile(tmp,'w') as archive:
    manifest=[]
    for row in selected:
        f=Path(row['episode'])
        meta=json.loads(f.read_text())
        name=f"{row['seed']}-{row['shape']}-"+('success' if row['success'] else 'failure')
        for i,s in enumerate(meta['steps']):
            archive.write(f.parent/s['image'],f"{name}/{i:06d}.jpg")
        manifest.append(dict(name=name,frames=len(meta['steps']),fps=meta['control_hz'],reason=row['reason']))
    archive.writestr('clips.json',json.dumps(manifest,indent=2))
tmp.replace(dest)
print('VIDEO_FRAMES_READY',dest,flush=True)
