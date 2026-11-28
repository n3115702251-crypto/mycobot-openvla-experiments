import sqlite3,json,re
from pathlib import Path
root=Path('/root/autodl-tmp/vla-archive-20261128')
db=sqlite3.connect(root/'inventory.sqlite3')
complete={'verified','metadata_verified'}
counts=db.execute('SELECT repo,status,count(*),sum(COALESCE(size,0)) FROM shards GROUP BY repo,status').fetchall()
out={'verified':sum(n for k,s,n,b in counts if s in complete),'total':65,'dataset_verified':sum(n for k,s,n,b in counts if k=='dataset' and s in complete),'dataset_total':43,'model_verified':sum(n for k,s,n,b in counts if k=='model' and s in complete),'model_total':22}
lines=(root/'direct-upload.log').read_text(errors='replace').splitlines()
safe=[s for s in lines if s.startswith('2026-') and 'http' not in s and 'Token' not in s]
out['latest']=safe[-1] if safe else None
for s in reversed(safe):
 m=re.search(r'MULTIPART_FINISHED (\S+) MiB/s ([0-9.]+)',s)
 if m:out['last_transfer']={'shard':m.group(1),'MiB/s':float(m.group(2))};break
out['active_workers']=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  args=(p/'cmdline').read_bytes().split(b'\0')
  if bytes(str(root/'launch-upload.py'),'utf8') not in args and bytes(str(root/'direct-upload.py'),'utf8') not in args:continue
  rss=[s for s in (p/'status').read_text().splitlines() if s.startswith('VmRSS:')]
  out['active_workers'].append({'pid':int(p.name),'rss':rss})
 except (FileNotFoundError,PermissionError):pass
out['upload_complete']=(root/'upload-complete.json').exists()
out['cleanup_done']=(root/'cleanup-result.json').exists()
out['report_and_cleanup_complete']=(root/'finished.json').exists() and json.loads((root/'finished.json').read_text()).get('status')=='COMPLETE'
print(json.dumps(out,ensure_ascii=False))
