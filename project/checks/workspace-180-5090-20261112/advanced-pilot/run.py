from pathlib import Path
import os,subprocess
root=Path('/root/autodl-tmp/vla-project')
out=Path(__file__).parent
for shape,seed in [('box',630010),('sphere',631010),('cylinder-side',632010),('cube',633010),('cylinder',634010)]:
 print('START',shape,seed,flush=True)
 with (out/f'{shape}.log').open('x') as log:
  cmd=[str(root/'tools/collect_mycobot.sh'),'--config',str(root/'configs/mycobot-collection-advanced-yellow.json'),
  '--shape',shape,'--split','train','--seed',str(seed),'--appearance','nominal',
  '--output',str(out/'episodes'),'--count','1','--max-attempts','3']
  try:
   res=subprocess.run(cmd,cwd=root,env=os.environ|{'MYCOBOT_KIT_THREADS':'8'},stdout=log,stderr=subprocess.STDOUT,timeout=210)
   print('EXIT',shape,res.returncode,flush=True)
  except subprocess.TimeoutExpired:
   print('TIMEOUT',shape,flush=True)
