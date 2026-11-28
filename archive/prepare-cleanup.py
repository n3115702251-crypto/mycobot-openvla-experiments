from pathlib import Path
import sqlite3,json,collections
root=Path('/root/autodl-tmp/vla-archive-20261128')
project=Path('/root/autodl-tmp/vla-project').resolve()
db=sqlite3.connect(root/'inventory.sqlite3'); db.row_factory=sqlite3.Row
selected={r['path']:dict(r) for r in db.execute('select path,size,sha256,repo,shard from files')}
plan={}
def add(path,reason,archive=None):
 if path.is_symlink() or not path.is_file():return
 resolved=path.resolve()
 if not resolved.is_relative_to(project):raise RuntimeError('Outside project')
 rel=resolved.relative_to(project).as_posix(); st=resolved.stat()
 plan[rel]={'path':rel,'size':st.st_size,'mtime_ns':st.st_mtime_ns,'reason':reason,'archive':archive}
for rel,row in selected.items():
 p=Path(rel)
 if p.parts[0] in {'data','runs','checks'} and p.suffix.lower() in {'.jpg','.jpeg','.png','.mp4','.zip','.safetensors','.pt','.pth','.bin'}:
  add(project/rel,'verified_archive_original',row)
for p in (project/'data').rglob('*'):
 if p.is_file() and not p.is_symlink() and 'rlds' in p.relative_to(project).parts and p.suffix.lower() not in {'.json','.py','.txt','.md','.yaml','.yml'}:
  add(p,'rebuildable_rlds')
for p in (project/'runs').rglob('*.pt'):
 if p.name in {'optimizer.pt','random-state.pt'} and p.relative_to(project).as_posix() not in selected:
  add(p,'nonselected_training_state')
for p in (project/'materials/installers').iterdir():
 if p.suffix.lower() in {'.zip','.deb','.exe','.tar','.gz'}:add(p,'installed_package_download')
by=collections.defaultdict(lambda:{'files':0,'bytes':0})
with (root/'cleanup-plan.jsonl').open('w') as f:
 for rel,row in sorted(plan.items()):
  f.write(json.dumps(row)+'\n')
  by[row['reason']]['files']+=1;by[row['reason']]['bytes']+=row['size']
summary={'status':'PREPARED_NOT_EXECUTED','requires':'All 65 uploaded shards independently downloaded and verified; all image decoding verified; final manifests published before cleanup','groups':dict(by),'bytes':sum(r['size'] for r in plan.values()),'preserve':['envs','models','assets','materials/source','configs','tools','logs','small run metadata','unarchived source evidence']}
(root/'cleanup-plan-summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
