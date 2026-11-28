#!/usr/bin/env bash
set -euo pipefail
root=/root/autodl-tmp/vla-project
source "$root/tools/isaac_runtime.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$root/envs/isaac-sim-6.0.0"
# The two WebRTC peers run inside this container. Windows uses SSH and TurboVNC.
stream_address="${ISAAC_STREAM_ADDRESS:-}"
if [[ -z "$stream_address" ]]; then
    read -r stream_address _ <<< "$(hostname -I)"
fi
[[ "$stream_address" == *.* ]] || { echo 'Set ISAAC_STREAM_ADDRESS to the container IPv4 address.' >&2; exit 1; }
printf 'Isaac Sim client server address: %s\n' "$stream_address"
exec ./isaac-sim.streaming.sh --/exts/omni.kit.livestream.app/primaryStream/publicIp="$stream_address" "$@"
