from pathlib import Path
import json,sys
r=Path(sys.argv[1]); sys.path.insert(0,str(r))
from evaluate import evaluate
p=Path(sys.argv[2])
plan=json.loads((p/"validation-7200-physx-table/plan.json").read_text())
test=[x for x in plan["cases"] if x["seed"] in {1801001,1803004}]
assert len(test)==2
evaluate("7200-verify-motion",Path(plan["checkpoint"]),test,workers=1)
