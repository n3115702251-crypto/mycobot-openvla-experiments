from pathlib import Path
import sys, json
root=Path(sys.argv[1]); old=Path(sys.argv[2])
sys.path.insert(0,str(root))
from evaluate import evaluate
plan=json.loads((old/"validation-7200-physx-table/plan.json").read_text())
exclude=1803002
seeds={1800000,1800003,1801001,1801002,1802003,1802004,1803000,1803004,1804003,1804005}
cases=[c for c in plan["cases"] if c["seed"] in seeds and c["seed"] != exclude]
assert len(cases)==10
evaluate("7200-clean-paired10",Path(plan["checkpoint"]),cases,workers=2)
