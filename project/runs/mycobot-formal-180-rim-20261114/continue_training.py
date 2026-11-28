import fcntl
import json
import os
import resource
import subprocess
import time
from pathlib import Path

from evaluate import SHAPES, PRIORITY, compare, evaluate, freeze_cases, log, successes, verify_no_leak, write_json

R = Path(__file__).resolve().parent
CHECKPOINTS = R/'checkpoints'
CONFIG = json.loads((R/'run.json').read_text())
STEPS = (1200,2400,3600,4800)

def checkpoint(step):
    return CHECKPOINTS/f'step-{step:08d}'

def complete(step):
    d=checkpoint(step)
    return all((d/f).is_file() for f in ('adapter_model.safetensors','optimizer.pt','random-state.pt','mycobot-policy.json'))

def wait_first():
    pid=int((R/'supervisor.pid').read_text())
    status=R/'supervisor.log'
    while 'SEGMENT_COMPLETE 1200' not in status.read_text():
        if not Path(f'/proc/{pid}/cmdline').exists() or str(R/'start.py').encode() not in Path(f'/proc/{pid}/cmdline').read_bytes():
            raise RuntimeError('First training segment exited, see supervisor.log')
        time.sleep(15)
    if not complete(1200):
        raise ValueError('Training segment ended without a complete checkpoint')

def train(previous, step):
    if complete(step):
        return
    cmd=CONFIG['command'].copy()
    cmd[cmd.index('--start')+1]=str(checkpoint(previous))
    cmd+=['--resume','--until',str(step),'--output',str(CHECKPOINTS)]
    log('TRAIN_SEGMENT', previous+1, step)
    with (R/f'training-{step:08d}.log').open('a') as out:
        subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True)
    if not complete(step):
        raise RuntimeError(f'Training did not finish checkpoint {step}')

def validate(step, cases, prefix):
    tag=f'{prefix}-{step}'
    summary=R/tag/'summary.json'
    if summary.is_file():
        return json.loads(summary.read_text())
    try:
        return evaluate(tag, checkpoint(step), cases, workers=2)
    except (RuntimeError, ValueError, OSError) as exc:
        log('EVAL_INCOMPLETE', tag, repr(exc))
        return None

def score(step, results):
    summary=results[step]
    lifts=sum(summary['by_shape'][shape]['stages'].get('lift',0) for shape in SHAPES)
    return successes(summary, SHAPES), successes(summary, PRIORITY), lifts, -step

def main():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    lock=(R/'continuation.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    validation, test=freeze_cases('validation'), freeze_cases('test')
    verify_no_leak(validation + test)
    review=[c for c in validation if c['seed']%1000 in (0,3,4)]
    assert len(review)==15 and len(validation)==30 and len(test)==150
    write_json(R/'validation-cases.json',validation)
    write_json(R/'review-cases.json',review)
    write_json(R/'test-cases.json',test)
    wait_first()
    previews={}
    previous=None
    for step in STEPS:
        if previous is not None:
            train(previous,step)
        summary=validate(step,review,'review')
        if summary is not None:
            if previews:
                compare(next(iter(previews.values())),summary)
            previews[step]=summary
        previous=step
    if not previews:
        raise RuntimeError('Training completed, but no valid closed-loop evaluation finished')
    best_review=max(previews,key=lambda s:score(s,previews))
    finalists=set(sorted(previews,key=lambda s:score(s,previews),reverse=True)[:2]) | {4800}
    full={}
    for step in sorted(finalists):
        summary=validate(step,validation,'validation')
        if summary is not None:
            if full:
                compare(next(iter(full.values())),summary)
            full[step]=summary
    selected=max(full,key=lambda s:score(s,full)) if full and max(successes(d,SHAPES) for d in full.values()) else None
    write_json(R/'selection.json',{
        'selected_step':selected,
        'best_review_step':best_review,
        'checkpoint':str(checkpoint(selected)) if selected else None,
        'review':{i:d['by_shape'] for i,d in previews.items()},
        'validation':{i:d['by_shape'] for i,d in full.items()},
    })
    log('SELECTION',selected)
    if selected is not None:
        evaluate('blind-test',checkpoint(selected),test,workers=2)
    log('FORMAL_TRAINING_COMPLETE',selected)

if __name__=='__main__':
    main()
