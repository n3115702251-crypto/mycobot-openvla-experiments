from pathlib import Path
from statistics import median
import json, os, signal, subprocess, time
a=Path(__file__).parent
r=a.parents[3]
isaac=r/'envs/isaac-sim-6.0.0'
env=os.environ | {'PYTHONPATH':str(r/'tools')+(':'+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''),
 'VK_ICD_FILENAMES':str(r/'configs/nvidia-headless-vulkan-icd.json'),
 'OMNI_KIT_ALLOW_ROOT':'1','MYCOBOT_KIT_THREADS':'8','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
results=[]
for size in ('640x480','1280x960','1920x1440'):
 out=a/size
 args=[str(isaac/'python.sh'),str(a/'collector.py'),'--shape','box','--seed','2520207','--split','test',
       '--appearance','everyday','--count','1','--max-attempts','1','--output',str(out)]
 with (a/(size+'.log')).open('x') as log:
  begin=time.monotonic()
  child=subprocess.Popen(args,cwd=isaac,env=env|{'MYCOBOT_CAPTURE_TEST_SIZE':size},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  readings=[]
  while child.poll() is None and time.monotonic()-begin<260:
   p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=6)
   matching={}
   for row in p.stdout.splitlines():
    try:
     pid,memory=map(int,row.split(','))
     if os.getsid(pid)==child.pid: matching[pid]=max(memory,matching.get(pid,0))
    except (ValueError,ProcessLookupError,PermissionError):
     pass
   if matching:
    readings.append((round(time.monotonic()-begin,2),sum(matching.values())))
   time.sleep(.35)
  if child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try: child.wait(timeout=10)
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGKILL)
    child.wait()
 reps=list(out.glob('*/episode.json'))
 ep=json.loads(reps[0].read_text()) if len(reps)==1 else {}
 photos=list(reps[0].parent.glob('*.jpg')) if ep else []
 z={'size':size,'rc':child.returncode,'wall_s':round(time.monotonic()-begin,2),'success':ep.get('success'),
    'render_size':ep.get('camera',{}).get('resolution_wh'),'start_m':ep.get('start_m'),'goal_m':ep.get('goal_m'),
    'appearance':ep.get('appearance'),'frames':len(photos),'sample_count':len(readings),
    'peak_process_mib':max((m for t,m in readings),default=None),'jpeg_median_bytes':median([f.stat().st_size for f in photos]) if photos else None}
 results.append(z)
 (a/(size+'-vram.json')).write_text(json.dumps(readings)+'\n')
 print(json.dumps(z),flush=True)
(a/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
