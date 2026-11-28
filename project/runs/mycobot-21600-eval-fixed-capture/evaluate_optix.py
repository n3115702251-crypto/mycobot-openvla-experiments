import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from math import acos, degrees, dist
import os
from pathlib import Path
import signal
import resource
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

P = Path('/root/autodl-tmp/vla-project')
R = Path(__file__).resolve().parent
PY = P/'envs/openvla/bin/python'
ISAAC = P/'envs/isaac-sim-6.0.0'
CONFIG = R/'scene-config.json'
BASELINE = P/'runs/mycobot-placement-audit/placement-checkpoints/step-00000160'
CAMERA = json.loads(CONFIG.read_text())['camera']['locked']
SHAPES = ('cube','box','cylinder','cylinder-side','sphere')
REGRESSION = ('cube','cylinder')
PRIORITY = ('box','cylinder-side','sphere')
HORIZON = 20
ENV = dict(os.environ) | {
    'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1',
    'MYCOBOT_KIT_THREADS':'4','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
    'VK_ICD_FILENAMES':str(P/'configs/nvidia-headless-vulkan-icd.json'),
    'OMNI_KIT_ALLOW_ROOT':'1',
}

def write_json(path, obj):
    tmp = path.with_suffix('.json.partial')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)

def log(*items):
    print(datetime.now().astimezone().isoformat(timespec='seconds'), *items, flush=True)

def freeze_cases(split):
    start, count = (1800000,6) if split == 'validation' else (2800000,30)
    cases=[]
    for index,shape in enumerate(SHAPES):
        for j in range(count):
            cases.append(dict(split=split,shape=shape,seed=start+index*1000+j,
                 appearance='everyday' if j%2 else 'nominal',
                 sampling=dict(direction=(j+index*2)%8, yaw=j%6 if shape in ['box','cylinder-side'] else None)))
    return cases

def verify_no_leak(cases):
    seeds=set()
    for batch in ['mycobot-advanced-180-20261112','mycobot-rounded-rim-20261113','mycobot-expert-160']:
        for f in (P/'data'/batch/'episodes').glob('*/episode.json'):
            seeds.add(json.loads(f.read_text())['seed'])
    if len({c['seed'] for c in cases})!=len(cases) or seeds & {c['seed'] for c in cases}:
        raise ValueError('Evaluation seed already in the source data or repeated')

def await_policy(child, port, batch_camera):
    opener=build_opener(ProxyHandler({}))
    for _ in range(110):
        if child.poll() is not None: raise RuntimeError(f'Policy exited {child.returncode}')
        try:
            with opener.open(f'http://127.0.0.1:{port}/health',timeout=2) as response:
                health=json.load(response)
            if health['camera']!=batch_camera or not health['ready']:
                raise ValueError('Wrong camera in policy health')
            return
        except URLError:
            time.sleep(1)
    raise TimeoutError('Policy startup timeout')

def launch_group(root, idx, cases, port):
    path=root/f'worker-{idx}'
    path.mkdir(exist_ok=True)
    manifest=path/'cases.json'
    if manifest.is_file() and json.loads(manifest.read_text())!=cases:
        raise ValueError('Attempt to resume with different worker assignments')
    write_json(manifest,cases)
    out=root/'episodes'
    sample=cases[0]
    cmd=[str(ISAAC/'python.sh'),str(Path(__file__).resolve().parent/'collect-optix.py'),'--config',str(CONFIG),
        '--trial-manifest',str(manifest),'--shape',sample['shape'],'--split',sample['split'],
        '--seed',str(sample['seed']),'--appearance',sample['appearance'],'--output',str(out),
        '--policy-port',str(port),'--policy-horizon-seconds',str(HORIZON),
        '--physics-only','--capture-subframes','1','--min-free-gb','6']
    for attempt in range(3):
        missing={c['seed'] for c in cases}
        for f in out.glob('*/episode.json'):
            if not f.parent.name.endswith('.partial'):
                missing.discard(json.loads(f.read_text())['seed'])
        if not missing: return
        with (path/'isaac.log').open('a') as f:
            f.write(f'\nNEW WORKER ATTEMPT {attempt+1} missing={sorted(missing)}\n'); f.flush()
            child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                                   cwd=ISAAC,env=ENV,start_new_session=True)
            try:
                deadline=time.monotonic()+150
                while child.poll() is None:
                    current=(path/'isaac.log').read_text(errors='replace')
                    if 'RENDER_QA_PASSED' in current:
                        break
                    if 'RENDER_QA_FAILED' in current or 'Unable to load denoiser weights' in current:
                        raise subprocess.TimeoutExpired(cmd,0)
                    if time.monotonic()>deadline:
                        os.killpg(child.pid,signal.SIGTERM)
                        try: child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid,signal.SIGKILL)
                            child.wait()
                        raise RuntimeError(f'No valid first frame after 150s: {path/"isaac.log"}')
                    time.sleep(2)
                code=child.wait(timeout=max(850, len(missing)*550))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
                code=-9
        worker_log = (path/'isaac.log').read_text(errors='replace')
        if 'RENDER_QA_FAILED' in worker_log or 'Unable to load denoiser weights' in worker_log:
            raise RuntimeError(f'OptiX failed: {path / "isaac.log"}')
        if code: log('WORKER_RETRY',root.name,idx,code)
        else:
            actual = {json.loads(f.read_text())['seed'] for f in out.glob('*/episode.json')
                      if not f.parent.name.endswith('.partial')}
            if missing <= actual: return
            log('WORKER_INCOMPLETE',root.name,idx,sorted(missing-actual))
    raise RuntimeError(f'Worker retries exhausted: {path}/isaac.log')

def stages(meta):
    found={}
    start,goal=meta['start_m'],meta['goal_m']
    for s in meta['steps']:
        d=s.get('policy')
        if not d: continue
        stamp=round(s['timestamp'],3)
        obj,tcp=d['object_m'],s['tcp'][:3]
        if not s['terminal'] and s['action'][6]==0:
            found.setdefault('close',stamp)
        if obj[2]>=start[2]+.025:
            found.setdefault('lift',stamp)
        if 'lift' not in found: continue
        if d['inside_goal'] and obj[2]>=goal[2]+.020:
            found.setdefault('above_goal',stamp)
        if 'above_goal' in found and d['inside_goal'] and not s['terminal'] and d['requested_action'][2]<-.006:
            found.setdefault('descend',stamp)
        if d['gripper_open'] and d.get('last_open_command', s['action'][6]==1):
            found.setdefault('open_after_lift',stamp)
        if d['gripper_open'] and d['inside_goal']:
            found.setdefault('released_in_goal',stamp)
        if d['resting'] and d['inside_goal']:
            found.setdefault('resting_in_goal',stamp)
    if meta['success']:
        found['settled_success']=meta['steps'][-1]['timestamp']
    return found

def summarize(root,cases):
    intended={c['seed']:c for c in cases}
    rows={}
    for f in (root/'episodes').glob('*/episode.json'):
        if f.parent.name.endswith('.partial'): continue
        m=json.loads(f.read_text())
        seed=m['seed']
        if seed not in intended or seed in rows:
            raise ValueError(f'Unexpected or duplicate result: {f}')
        c=intended[seed]
        if any(c[k]!=m[k] for k in ('split','shape','sampling')) or c['appearance']!=m['appearance']['profile']:
            raise ValueError(f'Evaluation case changed: {f}')
        if m['source']!='policy' or m['camera']!=CAMERA or m['target_rim']!=json.loads(CONFIG.read_text())['task']['target_rim']:
            raise ValueError(f'Wrong evaluation setup: {f}')
        if m['reason']=='invalid_settled_placement':
            raise RuntimeError(f'Invalid scene initialization: {f}')
        t=stages(m)
        failure = None
        if not m['success']:
            failure=next((label for key,label in [
                ('close','did_not_close'),('lift','did_not_lift'),('above_goal','did_not_reach_goal_above'),
                ('descend','did_not_descend'),('released_in_goal','did_not_open_in_goal') ] if key not in t), 'did_not_settle_in_goal')
        rows[seed]={k:m[k] for k in ('seed','shape','success','reason','start_m','goal_m','start_object_quat_xyzw','appearance')}
        rows[seed].update(stages=t,failure_stage=failure,episode=str(f))
    if rows.keys()!=intended.keys(): raise RuntimeError(f'Missing cases: {sorted(intended.keys()-rows.keys())}')
    out={}
    for shape in SHAPES:
        sub=[r for r in rows.values() if r['shape']==shape]
        out[shape]=dict(n=len(sub),success=sum(r['success'] for r in sub),
            stages=dict(Counter(s for r in sub for s in r['stages'])),
            failures=dict(Counter(r['failure_stage'] for r in sub if not r['success'])),
            reasons=dict(Counter(r['reason'] for r in sub if not r['success'])))
    data={'by_shape':out,'rows':[rows[k] for k in sorted(rows)]}
    write_json(root/'summary.json',data)
    return data

def evaluate(tag, checkpoint, cases, workers):
    root=R/tag
    root.mkdir(exist_ok=True)
    (root/'episodes').mkdir(exist_ok=True)
    plan=root/'plan.json'
    args={'checkpoint':str(checkpoint),'cases':cases,'workers':workers,'horizon_s':HORIZON,
          'table_protection':'physx_collision_and_joint_drive_limits','renderer':'PathTracing-64spp-OptiX-full-spatial-1subframe-no-background-props'}
    if plan.is_file() and json.loads(plan.read_text())!=args:
        raise ValueError('Cannot reuse an output directory with a changed protocol')
    write_json(plan,args)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    cmd=[str(PY),'-B','-u',str(R/'policy.py'),'--checkpoint',str(checkpoint),'--port',str(port)]
    if checkpoint==BASELINE: cmd+=['--scene-camera',str(CONFIG)]
    log('EVAL_START',tag,len(cases),workers,port)
    with (root/'policy.log').open('a') as f:
        child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,cwd=P,env=ENV)
        try:
            await_policy(child,port,CAMERA)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                tasks=[ex.submit(launch_group,root,i,cases[i::workers],port) for i in range(workers)]
                for task in tasks: task.result()
        finally:
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
    summary=summarize(root,cases)
    log('EVAL_COMPLETE',tag, {k:(r['success'],r['n']) for k,r in summary['by_shape'].items()})
    return summary

def compare(a,b):
    for old,new in zip(a['rows'],b['rows'],strict=True):
        pos=max(dist(old['start_m'],new['start_m']),dist(old['goal_m'],new['goal_m']))
        dot=abs(sum(x*y for x,y in zip(old['start_object_quat_xyzw'],new['start_object_quat_xyzw'])))
        yaw=degrees(2*acos(min(1,dot)))
        if old['seed']!=new['seed'] or old['appearance']!=new['appearance'] or pos>.0005 or yaw>.5:
            raise ValueError(f'Paired scenes differ at {old["seed"]}: {pos} m, {yaw} degrees')

def successes(summary, shapes):
    return sum(summary['by_shape'][s]['success'] for s in shapes)

def passes(base,model):
    return all(successes(model,(s,))>=successes(base,(s,)) for s in REGRESSION) and successes(model,PRIORITY)>successes(base,PRIORITY)

def continued(batch):
    log('CONTINUE_TRAINING',batch)
    cmd=[str(PY),'-B','-u',str(R/'train.py'),'--dataset',str(P/'data/mycobot-mixed-180-rim-20261114/rlds/dataset-manifest.json'),
        '--history-version','previous-grip-and-tool-travel-v2','--lr','0.00008',
        '--seed','123','--start',str(R/'checkpoints/step-00000320'),
        '--resume','--steps','640','--micro-batch',str(batch),'--save-every','160','--output',str(R/'checkpoints')]
    with (R/'training-continued.log').open('x') as out:
        subprocess.run(cmd,cwd=P,stdout=out,stderr=subprocess.STDOUT,env=ENV|{'OMP_NUM_THREADS':'8'},check=True)

def main(workers):
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    validation,test=freeze_cases('validation'),freeze_cases('test')
    verify_no_leak(validation+test)
    write_json(R/'validation-cases.json',validation)
    write_json(R/'test-cases.json',test)
    for _ in range(180):
        status=(R/'training-supervisor.log').read_text()
        if 'TRAINING_COMPLETE' in status: break
        if 'Traceback' in status: raise RuntimeError('Training supervisor failed')
        time.sleep(10)
    else: raise TimeoutError('Initial training did not finish in 30 minutes')
    results={}
    paths={i:R/f'checkpoints/step-{i:08d}' for i in (160,320,640)}
    for i in (160,320):
        results[i]=evaluate(f'validation-{i}',paths[i],validation,workers)
    compare(results[160],results[320])
    # Rank the new policies using full task completions across all five shapes.
    # Break ties using the three new or harder shapes, then the earlier checkpoint.
    def score(step):
        summary = results[step]
        return successes(summary,SHAPES), successes(summary,PRIORITY), -step
    selected=max(results,key=score) if max(successes(d,SHAPES) for d in results.values()) else None
    write_json(R/'selection.json',{'step':selected,'checkpoint':str(paths[selected]) if selected else None,
        'selection_rule':'closed_loop_success_then_priority_shapes_then_earlier_step',
        'candidates':{i:d['by_shape'] for i,d in results.items()}})
    log('SELECTION',selected)
    if selected is not None:
        evaluate('blind-test',paths[selected],test,workers)
    log('PIPELINE_COMPLETE')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.workers)
