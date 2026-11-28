
from pathlib import Path
import argparse
import json
from evaluate_optix import evaluate
here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Evaluate an OpenVLA checkpoint on the fixed 20 scenes without training")
parser.add_argument("--checkpoint", type=Path, required=True)
args = parser.parse_args()
checkpoint = args.checkpoint.resolve()
for name in ("adapter_config.json","adapter_model.safetensors","mycobot-policy.json"):
    if not (checkpoint/name).is_file():
        parser.error(f"Missing {name} in {checkpoint}")
cases = json.loads((here/"cases-20.json").read_text())
if len(cases) != 20:
    parser.error("Expected the fixed 20-scene evaluation manifest")
evaluate(f"{checkpoint.name}-closed-loop-20", checkpoint, cases, workers=1)
