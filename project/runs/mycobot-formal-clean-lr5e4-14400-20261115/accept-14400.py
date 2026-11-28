from pathlib import Path
import json,subprocess
import evaluate_optix as evaluator
r=Path(__file__).resolve().parent
assert Path('/usr/share/nvidia/nvoptix.bin').stat().st_size>100000
ckpt=r/'checkpoints/step-00014400'
assert 'TRAIN_COMPLETE' in (r/'run.log').read_text()
cases=json.loads((r/'cases-12000-10.json').read_text())
tag='step-00014400-acceptance-10-no-props'
assert len(cases)==10 and cases[0]['seed']==1800000
summary=evaluator.evaluate(tag,ckpt,cases,workers=1)
output=r/tag
log=(output/'worker-0/isaac.log').read_text(errors='replace')
assert 'RENDER_QA_PASSED' in log and 'Unable to load denoiser weights' not in log
for row in summary['rows']:
    ep=json.loads(Path(row['episode']).read_text())
    assert ep['appearance']['clutter_positions_m']==[]
print('ACCEPTANCE_VERIFIED',output/'summary.json',flush=True)
