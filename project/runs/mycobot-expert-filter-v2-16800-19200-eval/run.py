
from pathlib import Path
import datetime,hashlib,json,os,signal,struct,subprocess,time
import evaluate_optix as evaluator
run=Path(__file__).resolve().parent
project=run.parents[1]
active=run.with_name('mycobot-expert-filter-v2-continuous')
plan=json.loads((run/'handoff.json').read_text())
parent,child=plan['supervisor_pid'],plan['trainer_pid']
stop=active/'STOP'
ckpts={int(k):Path(v) for k,v in plan['checkpoints'].items()}
def log(*items):
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'), *items,flush=True)
def process_args(pid):
    p=Path(f'/proc/{pid}/cmdline')
    try: return p.read_bytes().split(b'\0')
    except FileNotFoundError: return []
def verify(ck,step):
    weights=ck/'adapter_model.safetensors'
    with weights.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        sections=json.loads(f.read(n))
    assert n+8+max(v['data_offsets'][1] for k,v in sections.items() if k!='__metadata__')==weights.stat().st_size
    for name in ('optimizer.pt','random-state.pt','mycobot-policy.json'):
        assert (ck/name).stat().st_size>0
    validation=ck.parent/f'validation-{step:08d}.json'
    assert json.loads(validation.read_text())['step']==step
    assert 'expert-filter-v2' in json.loads((ck/'mycobot-policy.json').read_text())['dataset_manifest']
def check_optix():
    weights=Path('/usr/share/nvidia/nvoptix.bin')
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='d5eacd24c18bda32f0b40d82c6fb2597c6b8fc72294b16a71c22ce164b9c26a2'
args=process_args(child)
assert str(active/'run.py').encode() in process_args(parent)
assert str(active/'train.py').encode() in args and args[args.index(b'--until')+1]==b'19200'
verify(ckpts[16800],16800)
check_optix()
os.kill(parent,signal.SIGSTOP)
log('TRAINING_LIMIT_SET',19200,child)
try:
    while process_args(child) not in ([],[b'']):
        if stop.exists():
            log('STOP_REQUEST_PENDING')
            break
        time.sleep(4)
    while process_args(child) not in ([],[b'']):
        time.sleep(3)
finally:
    if not stop.exists():
        stop.write_text('End continuous training at requested step 19200 before evaluation.\n')
    os.kill(parent,signal.SIGCONT)
if (run/'STOP_EVAL').exists():
    log('EVALUATION_CANCELLED')
    raise SystemExit
verify(ckpts[19200],19200)
log('TRAINING_LIMIT_COMPLETE',19200,ckpts[19200])
for _ in range(20):
    ids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if not ids:break
    time.sleep(3)
else:raise RuntimeError('GPU still in use after training completed')
cases=json.loads((run/'cases.json').read_text())
assert len(cases)==10 and cases[0]['seed']==1800000
for step in (19200,):
    ck=ckpts[step]
    if (run/'STOP_EVAL').exists():break
    check_optix()
    tag=f'acceptance-{step}-10'
    summary=evaluator.evaluate(tag,ck,cases,workers=1)
    results=run/tag
    worker=(results/'worker-0/isaac.log').read_text(errors='replace')
    assert 'RENDER_QA_PASSED' in worker and 'Unable to load denoiser weights' not in worker
    for row in summary['rows']:
        episode=json.loads(Path(row['episode']).read_text())
        assert not episode['appearance']['clutter_positions_m']
    log('GROUP_VERIFIED',step,sum(x['success'] for x in summary['rows']),len(summary['rows']),results/'summary.json')
else:
    log('REQUESTED_GROUP_VERIFIED')
