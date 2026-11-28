from pathlib import Path
import json
from evaluate_optix import evaluate
parent = Path(__file__).resolve().parent.parent
cases = json.loads((parent / 'matched-10-cases.json').read_text())
chosen = {1801002, 1804003}
matched_cases = [case for case in cases if case['seed'] in chosen]
assert len(matched_cases) == len(chosen)
checkpoint = parent.parents[2] / 'runs/mycobot-formal-180-rim-20261114/checkpoints/step-00009600'
assert checkpoint.is_dir()
evaluate('9600-optix-timing-2-cases', checkpoint, matched_cases, workers=1)
