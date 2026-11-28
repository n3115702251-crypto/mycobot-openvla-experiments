from pathlib import Path
import json, subprocess, os
root=Path('/root/autodl-tmp/vla-project')
out=Path(__file__).parent
for case in json.loads((out/'cases.json').read_text()):
 seed=case['seed']
 with (out/f'{seed}.log').open('x') as log:
  cmd=[str(root/'tools/collect_mycobot.sh'),'--config',str(root/'configs/mycobot-collection-yellow-180.json'),
  '--shape','box','--split','train','--seed',str(seed),'--appearance','nominal',
  '--output',str(out/'episodes'),'--count','1','--max-attempts','1']
  res=subprocess.run(cmd,cwd=root,env=os.environ|{'MYCOBOT_KIT_THREADS':'8'},stdout=log,stderr=subprocess.STDOUT,timeout=210)
 print(seed,res.returncode,flush=True)
