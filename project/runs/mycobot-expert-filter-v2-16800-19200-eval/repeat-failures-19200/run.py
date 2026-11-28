from pathlib import Path
import hashlib,json
from evaluate_optix import evaluate
r=Path(__file__).resolve().parent
weight=Path('/usr/share/nvidia/nvoptix.bin')
assert hashlib.sha256(weight.read_bytes()).hexdigest()=='d5eacd24c18bda32f0b40d82c6fb2597c6b8fc72294b16a71c22ce164b9c26a2'
cfg=json.loads((r/'repeat.json').read_text())
tag='acceptance-19200-repeat-failures-3'
summary=evaluate(tag,Path(cfg['checkpoint']),cfg['cases'],workers=1)
p=r/tag
log=(p/'worker-0/isaac.log').read_text(errors='replace')
assert 'RENDER_QA_PASSED' in log and 'Unable to load denoiser weights' not in log
print('REPEAT_VERIFIED',p/'summary.json',flush=True)
