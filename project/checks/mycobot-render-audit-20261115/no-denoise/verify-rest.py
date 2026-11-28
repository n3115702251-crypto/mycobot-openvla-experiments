from pathlib import Path
import json,sys
r=Path(sys.argv[1]); sys.path.insert(0,str(r))
from evaluate import evaluate
p=Path(sys.argv[2])
plan=json.loads((p/"validation-7200-physx-table/plan.json").read_text())
test=[x for x in plan["cases"] if x["seed"] in {1800000,1800003,1801002,1802003,1802004,1803000,1804003,1804005}]
assert len(test)==8
evaluate("7200-verify-motion-rest",Path(plan["checkpoint"]),test,workers=2)
