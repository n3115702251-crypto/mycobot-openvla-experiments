
import pathlib,time,json,os
root=pathlib.Path('/root/autodl-tmp/vla-project')
previous={}
previous_time=time.monotonic()
try:
 while True:
  now=time.monotonic();dt=max(now-previous_time,0.01)
  try:s=json.loads((root/'materials/metadata/download-status.json').read_text()).get('files',{})
  except Exception:s={}
  lines=['AutoDL resource downloads - live monitor (Ctrl+C closes monitor only)',
         time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),
         '',
         'FILE                                     PROGRESS    MiB/s   SIZE GiB      STATE']
  total_rate=0
  for key,v in s.items():
   if v.get('expected_bytes',0)<10_000_000:continue
   p=root/key
   if not p.exists():p=p.with_name(p.name+'.part')
   n=p.stat().st_size if p.exists() else 0
   old=previous.get(key,n);delta=n-old
   rate=max(0,delta/dt)/1024**2;total_rate+=rate
   expected=v.get('expected_bytes',1)
   state=v.get('status','unknown')
   if delta<0:state='ROLLBACK / retry'
   lines.append(f'{pathlib.Path(key).name[:40]:40} {100*n/expected:6.2f}% {rate:8.2f} {n/1024**3:5.2f}/{expected/1024**3:5.2f}  {state}')
   previous[key]=n
  used=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
  lines.extend(['',f'Net file growth: {total_rate:.2f} MiB/s | Project files: {used/1024**3:.2f} GiB',
                'Speed measures saved file growth, not proxy wire traffic.',
                '', 'RECENT LOG:'])
  log=root/'logs/resource-download.log'
  if log.exists():lines.extend(log.read_text(errors='replace').splitlines()[-8:])
  print('\033[2J\033[H'+'\n'.join(lines),flush=True)
  previous_time=now;time.sleep(2)
except KeyboardInterrupt:
 print('\nMonitor closed. Download worker is unchanged.')
