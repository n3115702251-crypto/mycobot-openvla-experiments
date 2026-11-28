from pathlib import Path
import json,sys
from evaluate import evaluate, log
here=Path(__file__).resolve().parent.parent
workspace=here.parents[2]
root=workspace/"runs/mycobot-formal-180-rim-20261114"
step=int(sys.argv[1])
cases=json.loads((here/"matched-10-cases.json").read_text())
evaluate(f"{step}-matched-10-clean",root/f"checkpoints/step-{step:08d}",cases,workers=1)
