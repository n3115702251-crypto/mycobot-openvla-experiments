from pathlib import Path
import subprocess, time, os
local=Path('/root/autodl-tmp/vla-project/data/mycobot-mixed-180-rim-validation-v2')
parent=Path('/proc/14671/stat')
for _ in range(350):
    try:
        if parent.read_text().rsplit(')',1)[1].split()[0]=='Z':
            break
    except FileNotFoundError:
        break
    time.sleep(4)
else:
    raise TimeoutError('Capture did not finish')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TF_NUM_INTRAOP_THREADS='3',TF_NUM_INTEROP_THREADS='2',OPENBLAS_NUM_THREADS='1')
for f in ('prepare-validation-v2.py','make-validation-examples.py'):
    code=subprocess.run(['/root/autodl-tmp/vla-project/envs/openvla/bin/python','-B','-u',str(local/f)],env=env).returncode
    print(f,code,flush=True)
