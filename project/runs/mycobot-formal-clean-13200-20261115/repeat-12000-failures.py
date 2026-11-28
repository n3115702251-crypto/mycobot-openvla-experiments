from pathlib import Path
import json,sys
run=Path(__file__).resolve().parent
sys.path.insert(0,str(run/"eval-only"))
import evaluate_optix as evaluator
evaluator.R=run
cases=json.loads((run/"cases-12000-failure-repeat.json").read_text())
prior=json.loads((run/"step-00012000-acceptance-10/plan.json").read_text())
assert len(cases)==5 and all(c in prior["cases"] for c in cases)
assert prior["checkpoint"]==str(run/"checkpoints/step-00012000")
evaluator.evaluate("step-00012000-failure-repeat-5",Path(prior["checkpoint"]),cases,workers=1)
