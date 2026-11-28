#!/usr/bin/env bash
set -euo pipefail
root=/root/autodl-tmp/vla-project
source "$root/tools/isaac_runtime.sh"
isaac="$root/envs/isaac-sim-6.0.0"
robot="$root/materials/source/mycobot_ros2/mycobot_description"
asset="$root/assets/mycobot"
[[ -e /dev/nvidiactl ]] || { echo 'Run the local importer after the RTX GPU has been attached.' >&2; exit 1; }
if [[ ! -e "$asset/mycobot-aligned.usda" ]]; then
mkdir -p "$asset/imported-aligned"
if [[ ! -f "$asset/imported-aligned/mycobot_280_pi_adaptive_gripper/mycobot_280_pi_adaptive_gripper.usda" ]]; then
/root/miniconda3/bin/python "$root/tools/prepare_mycobot_dae.py"
cd "$isaac"
./python.sh "$root/tools/import_mycobot_urdf.py" \
  --urdf "$asset/dae-repair/mycobot_280_pi_adaptive_gripper.urdf" \
  --usd-path "$asset/imported-aligned" --ros-package "mycobot_description:$robot" \
  --fix-base --joint-target-type position --no-allow-self-collision --no-run-asset-transformer \
  --no-run-multi-physics-conversion 2>&1 | tee "$root/logs/mycobot-import.log"
fi
"$root/envs/openvla/bin/python" - "$asset" <<'PY'
from pathlib import Path
from pxr import Usd
import sys
asset=Path(sys.argv[1])
matches=[p for p in (asset/'imported-aligned').rglob('mycobot_280_pi_adaptive_gripper.usd*') if p.suffix in {'.usd','.usda','.usdc'}]
if len(matches)!=1:
    raise RuntimeError(f'Expected a single root robot USD, got {matches}')
imported=Usd.Stage.Open(str(matches[0]))
if not imported.GetDefaultPrim():
    raise RuntimeError('Imported robot lacks a default prim')
stage=Usd.Stage.CreateNew(str(asset/'mycobot-aligned.usda'))
root=stage.DefinePrim('/MyCobot','Xform')
root.GetReferences().AddReference(str(matches[0].relative_to(asset)))
stage.SetDefaultPrim(root)
stage.GetRootLayer().Save()
print('MYCOBOT_IMPORTED',matches[0])
PY
fi
"$root/envs/openvla/bin/python" - "$root" <<'PY'
import json
import os
from pathlib import Path
import sys
from pxr import Usd, UsdPhysics
project=Path(sys.argv[1])
cfg=json.loads((project/'configs/mycobot-collection.json').read_text())
table=Path(os.environ.get('MYCOBOT_SCENE', str(project/cfg['scene'])))
stage=Usd.Stage.Open(str(table))
root=stage.GetPrimAtPath('/World/MyCobot')
if not any(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in Usd.PrimRange(root)):
    relative=os.path.relpath(project/cfg['robot_usd'],table.parent)
    root.GetReferences().AddReference(relative)
    if not any(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in Usd.PrimRange(root)):
        raise RuntimeError('The imported robot does not contain an articulation root')
    stage.GetRootLayer().Save()
print('MYCOBOT_ATTACHED',table)
PY
