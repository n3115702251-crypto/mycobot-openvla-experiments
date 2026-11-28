from pathlib import Path
import json, os, subprocess, sys, time
from statistics import median

P = Path('/root/autodl-tmp/vla-project')
R = Path(__file__).resolve().parent
DATA = P/'data/mycobot-mixed-180-rim-20261114/rlds/dataset-manifest.json'
PY = P/'envs/openvla/bin/python'
START = P/'runs/mycobot-placement-audit/placement-checkpoints/step-00000160'
ENV = dict(os.environ) | {'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1', 'OMP_NUM_THREADS':'8', 'OPENBLAS_NUM_THREADS':'2', 'PYTHONUNBUFFERED':'1'}

def launch(tag, args):
    path = R/f'{tag}.log'
    with path.open('x') as log:
        cmd = [str(PY), '-B', '-u', str(R/'train.py'), '--dataset', str(DATA),
               '--history-version', 'previous-grip-and-tool-travel-v2', '--lr', '0.00008',
               '--seed', '123', '--start', str(START), *args]
        print('START', tag, flush=True)
        result = subprocess.run(cmd, cwd=P, stdout=log, stderr=subprocess.STDOUT, env=ENV)
    print('END', tag, result.returncode, flush=True)
    return result.returncode, path

def main():
    for _ in range(180):
        if DATA.is_file(): break
        time.sleep(2)
    else: raise TimeoutError('No completed RLDS manifest')
    d=json.loads(DATA.read_text())
    adapter=json.loads((START/'adapter_config.json').read_text())
    assert d['counts']=={'train':1417,'validation':15,'test':150}
    assert (adapter['r'],adapter['lora_alpha'])==(32,16)
    code,_=launch('check-data',['--warm-start','--check-data'])
    if code: raise RuntimeError('Check data failed')
    for batch in (28,24,20,16):
        code,path=launch(f'profile-b{batch}', ['--warm-start','--profile-only','--steps','4','--micro-batch',str(batch)])
        log=path.read_text()
        if code:
            if 'out of memory' in log.lower(): continue
            raise RuntimeError(f'Unexpected profiling error: {path}')
        rows=[json.loads(line) for line in log.splitlines() if line.startswith('{"step":')]
        if len(rows)!=4: raise ValueError(f'Incomplete profile: {path}')
        speed=median(r['samples_per_second'] for r in rows[1:])
        info={'batch':batch,'samples_per_second':speed,'peak_reserved_gib':max(r['peak_reserved_gib'] for r in rows)}
        (R/'profile.json').write_text(json.dumps(info,indent=2)+'\n')
        print('PROFILE',info,flush=True)
        break
    else:
        raise RuntimeError('Out of memory at all planned batch sizes')
    code,_=launch('training',['--warm-start','--steps','320','--micro-batch',str(batch),'--save-every','160','--output',str(R/'checkpoints')])
    if code: raise RuntimeError('Training failed')
    print('TRAINING_COMPLETE',flush=True)

if __name__=='__main__':
    main()
