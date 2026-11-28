from pathlib import Path
import os,subprocess
root=Path('/root/autodl-tmp/vla-project')
out=Path(__file__).parent
for shape,seed,count in [('sphere',631110,2),('cylinder-side',632110,2)]:
 print('START',shape,seed,flush=True)
 with (out/f'{shape}.log').open('x') as log:
  cmd=[str(root/'tools/collect_mycobot.sh'),'--config',str(root/'configs/mycobot-collection-advanced-yellow.json'),
  '--shape',shape,'--split','train','--seed',str(seed),'--appearance','everyday',
  '--output',str(out/'episodes'),'--count',str(count),'--max-attempts','5']
  try:
   res=subprocess.run(cmd,cwd=root,env=os.environ|{'MYCOBOT_KIT_THREADS':'8'},stdout=log,stderr=subprocess.STDOUT,timeout=240)
   print('EXIT',shape,res.returncode,flush=True)
  except subprocess.TimeoutExpired:
   print('TIMEOUT',shape,flush=True)
