commands=[('box', ['/root/autodl-tmp/vla-project/envs/isaac-sim-6.0.0/python.sh', '/root/autodl-tmp/vla-project/checks/mycobot-render-audit-20261115/no-denoise/equivalent-render-probe-28122/collect-optix.py', '--config', '/root/autodl-tmp/vla-project/configs/mycobot-collection-advanced-yellow.json', '--shape', 'box', '--split', 'validation', '--seed', '1650000', '--appearance', 'everyday', '--output', '/root/autodl-tmp/vla-project/data/mycobot-mixed-180-rim-validation-v2/validation-recapture/episodes', '--replay-manifest', '/root/autodl-tmp/vla-project/data/mycobot-mixed-180-rim-validation-v2/validation-recapture/box-scenes.json', '--physics-only', '--capture-subframes', '1', '--min-free-gb', '5']), ('cube', ['/root/autodl-tmp/vla-project/envs/isaac-sim-6.0.0/python.sh', '/root/autodl-tmp/vla-project/checks/mycobot-render-audit-20261115/no-denoise/equivalent-render-probe-28122/collect-optix.py', '--config', '/root/autodl-tmp/vla-project/configs/mycobot-collection-advanced-yellow.json', '--shape', 'cube', '--split', 'validation', '--seed', '1640000', '--appearance', 'everyday', '--output', '/root/autodl-tmp/vla-project/data/mycobot-mixed-180-rim-validation-v2/validation-recapture/episodes', '--replay-manifest', '/root/autodl-tmp/vla-project/data/mycobot-mixed-180-rim-validation-v2/validation-recapture/cube-scenes.json', '--physics-only', '--capture-subframes', '1', '--min-free-gb', '5']), ('cylinder', ['/root/autodl-tmp/vla-project/envs/isaac-sim-6.0.0/python.sh', '/root/autodl-tmp/vla-project/checks/mycobot-render-audit-20261115/no-denoise/equivalent-render-probe-28122/collect-optix.py', '--config', '/root/autodl-tmp/vla-project/configs/mycobot-collection-advanced-yellow.json', '--shape', 'cylinder', '--split', 'validation', '--seed', '1660001', '--appearance', 'everyday', '--output', '/root/autodl-tmp/vla-project/data/mycobot-mixed-180-rim-validation-v2/validation-recapture/episodes', '--replay-manifest', '/root/autodl-tmp/vla-project/data/mycobot-mixed-180-rim-validation-v2/validation-recapture/cylinder-scenes.json', '--physics-only', '--capture-subframes', '1', '--min-free-gb', '5'])]
work='/root/autodl-tmp/vla-project/data/mycobot-mixed-180-rim-validation-v2/validation-recapture'
kit='/root/autodl-tmp/vla-project/envs/isaac-sim-6.0.0'
import os, signal, subprocess
from pathlib import Path
for shape,cmd in commands:
    print("START",shape,flush=True)
    with (Path(work)/f"{shape}.log").open("a") as handle:
        child=subprocess.Popen(cmd,cwd=kit,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        try: code=child.wait(timeout=630)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL)
            child.wait()
            code=-9
    print("EXIT",shape,code,flush=True)
