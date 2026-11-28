from pathlib import Path
import json,os
root=Path('/root/autodl-tmp/vla-archive-20261128')
project=Path('/root/autodl-tmp/vla-project').resolve()
plan=root/'cleanup-plan.jsonl'
known=set()
with plan.open() as f:
 for line in f:known.add(json.loads(line)['path'])
extra=[];groups={}
for current,dirs,files in os.walk(project/'checks'):
 dirs[:]=[d for d in dirs if d not in {'.git','__pycache__'}]
 for name in files:
  p=Path(current)/name
  if p.is_symlink() or not p.is_file():continue
  resolved=p.resolve()
  assert resolved.is_relative_to(project)
  rel=resolved.relative_to(project)
  if rel.as_posix() in known:continue
  reason=None
  if rel.parts[:3]==('checks','front-high-multi-start','gpu-probe') and name in {'adapter_model.safetensors','optimizer.pt','tokenizer.model'}:reason='unretained_one_step_probe'
  elif 'cache' in rel.parts:reason='rebuildable_render_cache'
  elif 'rlds' in rel.parts and '.tfrecord' in name:reason='rebuildable_smoke_rlds'
  if not reason:continue
  stat=resolved.stat()
  extra.append({'path':rel.as_posix(),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns,'reason':reason,'archive':None})
  known.add(rel.as_posix())
  g=groups.setdefault(reason,{'files':0,'bytes':0});g['files']+=1;g['bytes']+=stat.st_size
with plan.open('a') as out:
 for item in extra:out.write(json.dumps(item)+'\n')
summary_path=root/'cleanup-plan-summary.json'
summary=json.loads(summary_path.read_text())
for k,v in groups.items():
 s=summary['groups'].setdefault(k,{'files':0,'bytes':0});s['files']+=v['files'];s['bytes']+=v['bytes']
summary['bytes']+=sum(x['size'] for x in extra)
summary_path.write_text(json.dumps(summary,indent=2))
print('CLEANUP_EXTENDED',len(extra),sum(x['size'] for x in extra),groups,flush=True)
