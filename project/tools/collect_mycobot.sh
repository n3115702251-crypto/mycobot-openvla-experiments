#!/usr/bin/env bash
set -euo pipefail
root=/root/autodl-tmp/vla-project
source "$root/tools/isaac_runtime.sh"
[[ -e /dev/nvidiactl ]] || { echo 'Attach the RTX GPU before running the Isaac Sim collector.' >&2; exit 1; }
isaac="$root/envs/isaac-sim-6.0.0"
cd "$isaac"
exec ./python.sh "$root/tools/mycobot_collect.py" "$@"
