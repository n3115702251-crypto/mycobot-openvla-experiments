
from pathlib import Path
import json,os,signal,sys,time
run=Path(__file__).resolve().parent
train_pid=int((run/'run.pid').read_text())
checkpoint=run/'checkpoints/step-00012000'
required=('adapter_config.json','adapter_model.safetensors','optimizer.pt','random-state.pt','mycobot-policy.json')
def argv(pid):
    try:
        return (Path(f'/proc/{pid}/cmdline')).read_bytes().decode().split('\0')
    except FileNotFoundError:
        return []
def controller_alive():
    return str(run/'run.py') in argv(train_pid)
for _ in range(900):
    offline=run/'checkpoints/validation-00012000.json'
    if all((checkpoint/name).stat().st_size>0 for name in required if (checkpoint/name).is_file()) and all((checkpoint/name).is_file() for name in required) and offline.is_file():
        validation=json.loads(offline.read_text())
        assert validation["step"] == 12000
        break
    if not controller_alive():
        raise RuntimeError('Training controller exited before saving 12000')
    time.sleep(2)
else:
    raise TimeoutError('12000 did not finish within 30 minutes')
if controller_alive():
    assert os.getpgid(train_pid)==train_pid and os.getpgid(0)!=train_pid
    os.killpg(train_pid,signal.SIGTERM)
    print("TRAINING_STOPPED_AFTER_12000",flush=True)
    for _ in range(50):
        if not controller_alive():
            try: os.killpg(train_pid,0)
            except ProcessLookupError: break
        time.sleep(.4)
    else:
        try: os.killpg(train_pid,signal.SIGKILL)
        except ProcessLookupError: pass
print("ACCEPTANCE_START",checkpoint,flush=True)
sys.path.insert(0,str(run/'eval-only'))
import evaluate_optix as evaluator
evaluator.R=run
cases=json.loads((run/'cases-12000-10.json').read_text())
evaluator.evaluate('step-00012000-acceptance-10',checkpoint,cases,workers=1)
