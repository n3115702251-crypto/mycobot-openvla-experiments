from pathlib import Path
import json
from evaluate_optix import evaluate
run=Path(__file__).resolve().parent
assert Path('/usr/share/nvidia/nvoptix.bin').stat().st_size==0
cases=json.loads((run/'cases.json').read_text())
evaluate('acceptance-3', run.parent/'checkpoints/step-00014400', cases, workers=1)
print('BEFORE_OPTIX_REPAIR_COMPLETE',flush=True)
