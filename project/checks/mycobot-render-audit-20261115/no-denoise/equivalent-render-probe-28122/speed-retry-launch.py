from pathlib import Path
EVAL_PID=10838
SUMMARY=Path('/root/autodl-tmp/vla-project/checks/mycobot-render-audit-20261115/no-denoise/9600-matched-10-clean/summary.json')
CWD='/root/autodl-tmp/vla-project/envs/isaac-sim-6.0.0'
CMD=['/root/autodl-tmp/vla-project/envs/isaac-sim-6.0.0/python.sh', '/root/autodl-tmp/vla-project/checks/mycobot-render-audit-20261115/no-denoise/equivalent-render-probe-28122/speed-study-retry.py', '--config', '/root/autodl-tmp/vla-project/configs/mycobot-collection-rounded-rim.json', '--shape', 'cube', '--split', 'validation', '--seed', '1800000', '--output', '/root/autodl-tmp/vla-project/checks/mycobot-render-audit-20261115/no-denoise/equivalent-render-probe-28122/speed-study-retry', '--appearance', 'nominal', '--direction-bin', '0', '--physics-only', '--capture-subframes', '1', '--max-attempts', '1']
from pathlib import Path
import os, subprocess, time, signal
eval_proc = Path(f'/proc/{EVAL_PID}/stat')
for _ in range(600):
    try:
        if eval_proc.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
            break
    except FileNotFoundError:
        break
    time.sleep(4)
else:
    raise TimeoutError('Evaluation still active, benchmark stayed queued')
if not SUMMARY.is_file():
    raise RuntimeError('No full evaluation report. Skip benchmarking to leave GPU free for retries.')
print("Starting exact RGB transfer comparison using the benchmark runtime.", flush=True)
proc = subprocess.Popen(CMD, env=dict(os.environ), cwd=CWD, stdin=subprocess.DEVNULL, start_new_session=True)
try:
    code = proc.wait(timeout=185)
except subprocess.TimeoutExpired:
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    raise
if code:
    raise SystemExit(code)
