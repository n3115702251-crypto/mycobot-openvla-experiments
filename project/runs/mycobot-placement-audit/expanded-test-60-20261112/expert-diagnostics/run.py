from pathlib import Path
import json, subprocess, sys
p=Path(__file__).parent
r=p.parents[3]
for x in json.loads((p/'cases.json').read_text()):
 print('EXPERT_CASE',x,flush=True)
 shape,seed,profile=x['shape'],str(x['seed']),x['appearance']
 cmd=[str(r/'tools/collect_mycobot.sh'),'--shape',shape,'--seed',seed,'--appearance',profile,'--split','test','--count','1','--max-attempts','1','--output',str(p/'episodes')]
 try: res=subprocess.run(cmd,timeout=250);print('EXPERT_RC',seed,res.returncode,flush=True)
 except subprocess.TimeoutExpired: print('EXPERT_TIMEOUT',seed,flush=True)
