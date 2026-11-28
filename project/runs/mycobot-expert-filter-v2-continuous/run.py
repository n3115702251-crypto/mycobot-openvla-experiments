from pathlib import Path
import datetime,json,shutil,subprocess,time
here=Path(__file__).resolve().parent
base=here.with_name('mycobot-expert-filter-v2-16800')
stop=here/'STOP'
template=json.loads((here/'run.json').read_text())['command']
def note(*values):
 print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),*values,flush=True)
def complete(directory,step):
 c=directory/f'step-{step:08d}'
 files=('adapter_model.safetensors','optimizer.pt','random-state.pt','mycobot-policy.json')
 v=directory/f'validation-{step:08d}.json'
 return c.is_dir() and all((c/f).is_file() and (c/f).stat().st_size>0 for f in files) and v.is_file() and json.loads(v.read_text())['step']==step
pid=int((base/'run.pid').read_text())
note('WAITING_FOR_16800')
while 'TRAIN_COMPLETE' not in (base/'run.log').read_text():
 if stop.exists():
  note('CONTINUATION_CANCELLED')
  raise SystemExit
 process=Path(f'/proc/{pid}/cmdline')
 if not process.is_file() or str(base/'run.py').encode() not in process.read_bytes():
  raise RuntimeError('Training ended before saving step 16800')
 time.sleep(4)
step=16800
assert complete(base/'checkpoints',step)
start=base/'checkpoints'/f'step-{step:08d}'
while not stop.exists():
 if shutil.disk_usage(here).free<2*1024**3:
  raise RuntimeError('Data disk needs more free space for a complete checkpoint')
 target=step+1200
 cmd=list(template)
 cmd[cmd.index('--start')+1]=str(start)
 cmd[cmd.index('--until')+1]=str(target)
 note('SEGMENT_START',step,target)
 with (here/'training.log').open('ab',buffering=0) as log:
  completed=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 if completed.returncode:
  raise RuntimeError(f'Training stopped with exit code {completed.returncode}; see training.log')
 if not complete(here/'checkpoints',target):
  if not stop.exists():
   raise RuntimeError(f'Incomplete checkpoint at step {target}')
  saved=[int(p.name[5:]) for p in (here/'checkpoints').glob('step-*') if int(p.name[5:])>step and complete(here/'checkpoints',int(p.name[5:]))]
  if not saved:
   raise RuntimeError('No complete checkpoint after stopping')
  step=max(saved)
  start=here/'checkpoints'/f'step-{step:08d}'
  break
 step=target
 start=here/'checkpoints'/f'step-{step:08d}'
 note('SEGMENT_COMPLETE',step,start)
note('STOPPED',step,start)
