import importlib.metadata as md
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
ROOT=pathlib.Path('/root/autodl-tmp/vla-project')
ENV=ROOT/'envs/openvla'
BASE='/root/miniconda3/bin/python'
EXPANDED_BYTES=25707611806
BUDGET_BYTES=60_000_000_000

def projected_disk_usage():
    status=json.loads((ROOT/'materials/metadata/download-status.json').read_text())
    remaining=sum(max(0, x['expected_bytes']-x.get('bytes',0)) for n,x in status['files'].items() if n.endswith('.safetensors'))
    stage=ROOT/'envs/.isaac-sim-6.0.0.extracting'
    if (ROOT/'envs/isaac-sim-6.0.0').exists():
        expansion=0
    elif stage.exists():
        expansion=max(0,EXPANDED_BYTES-sum(p.stat().st_size for p in stage.rglob('*') if p.is_file() and not p.is_symlink()))
    else:
        expansion=EXPANDED_BYTES
    return shutil.disk_usage(ROOT).used+remaining+expansion

if md.version('torch')!='2.8.0+cu128' or md.version('torchvision')!='0.23.0+cu128':
    raise SystemExit('Image PyTorch runtime changed; inspect before installing')
if projected_disk_usage()+2_500_000_000>BUDGET_BYTES:
    raise SystemExit('Projected space is insufficient for training dependencies')
if not (ENV/'bin/python').is_file():
    subprocess.run([BASE,'-m','venv','--system-site-packages',str(ENV)],check=True)
python=str(ENV/'bin/python')
tmp_root=ROOT/'envs/.training-tmp'
tmp_root.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix='pip-',dir=tmp_root) as tmp:
    env=os.environ.copy()
    env.update(TMPDIR=tmp,PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_CACHE_DIR='1')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        env.pop(key,None)
    cmd=[python,'-m','pip','--isolated','install','--no-cache-dir','--index-url',os.environ.get('VLA_PYPI_INDEX','https://pypi.org/simple'),'--only-binary=:all:','--no-binary=promise','--timeout','30','--retries','2','--report',str(ROOT/'configs/training-install-report.json'),'-r',str(ROOT/'configs/training-requirements.txt')]
    print('Installing isolated dependencies with shared image PyTorch',flush=True)
    proc=subprocess.Popen(cmd,env=env)
    while proc.poll() is None:
        time.sleep(10)
        usage=projected_disk_usage()
        print('PROJECTED_USED_BYTES',usage,flush=True)
        if usage>BUDGET_BYTES:
            proc.terminate()
            proc.wait(timeout=30)
            raise SystemExit('Training install stopped at storage limit')
    if proc.returncode:
        raise SystemExit('Dependency install failed; inspect training-install.log')
check="""import importlib.metadata as m
import numpy as np,torch,torchvision,scipy,transformers,peft,timm,tensorflow as tf,tensorflow_datasets as tfds
tf.config.set_visible_devices([], 'GPU')
assert torch.version.cuda=='12.8'
assert torch.from_numpy(np.zeros((3,),dtype=np.float32)).shape==(3,)
print('IMPORTS_OK',torch.__version__,torchvision.__version__,np.__version__,tf.__version__,tfds.__version__)
"""
env=os.environ.copy();env.update(TF_CPP_MIN_LOG_LEVEL='2',CUDA_VISIBLE_DEVICES='')
subprocess.run([python,'-c',check],env=env,check=True)
with (ROOT/'configs/training-environment.lock.txt').open('w') as f:
    subprocess.run([python,'-m','pip','freeze'],stdout=f,check=True)
print('TRAINING_ENV_READY_CPU',flush=True)
