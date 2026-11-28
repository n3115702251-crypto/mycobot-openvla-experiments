#!/usr/bin/env bash
set -euo pipefail
root=/root/autodl-tmp/vla-project
viewer=isaac-viewer
home_dir=/home/isaac-viewer
vnc=/opt/TurboVNC/bin/vncserver
if ! id "$viewer" >/dev/null 2>&1; then
    useradd --create-home --home-dir "$home_dir" --shell /bin/bash "$viewer"
fi
[[ "$(getent passwd "$viewer" | cut -d: -f6)" == "$home_dir" ]]
install -d -m 700 -o "$viewer" -g "$viewer" "$home_dir/.vnc"
if [[ ! -e "$home_dir/.vnc/isaac-xstartup" ]]; then
    install -m 700 -o "$viewer" -g "$viewer" /dev/stdin "$home_dir/.vnc/isaac-xstartup" <<'STARTUP'
#!/bin/sh
unset SESSION_MANAGER DBUS_SESSION_BUS_ADDRESS
/usr/bin/openbox &
exec /usr/bin/xterm -geometry 100x25+10+10 -title "Isaac Sim remote desktop"
STARTUP
fi
as_viewer() {
    runuser -u "$viewer" -- env HOME="$home_dir" "$@"
}
if ! as_viewer env DISPLAY=:10 /usr/bin/xdpyinfo >/dev/null 2>&1; then
    as_viewer "$vnc" :10 -localhost -securitytypes None -geometry 1600x900 -depth 24 \
        -xstartup "$home_dir/.vnc/isaac-xstartup"
fi
as_viewer env DISPLAY=:10 /usr/bin/xdpyinfo | awk '/dimensions:/{print}'
"/root/miniconda3/bin/python" - <<'PY'
import socket
from pathlib import Path
with socket.create_connection(("127.0.0.1", 5910), timeout=3) as conn:
    banner = conn.recv(12)
    if not banner.startswith(b"RFB "):
        raise RuntimeError(f"Unexpected desktop response: {banner!r}")
for name in ("tcp", "tcp6"):
    for row in Path("/proc/net/" + name).read_text().splitlines()[1:]:
        fields = row.split()
        if fields[3] == "0A" and fields[1].endswith(":1716"):
            if fields[1] not in {"0100007F:1716", "00000000000000000000000001000000:1716"}:
                raise RuntimeError(f"Desktop listener is not loopback-only: {fields[1]}")
print("DESKTOP_LOOPBACK_OK", banner.decode().strip())
PY
case "${1:-desktop}" in
    desktop) ;;
    client)
        exec runuser -u "$viewer" -- env HOME="$home_dir" DISPLAY=:10 \
            /usr/bin/isaacsim-webrtc-streaming-client
        ;;
    client-loopback-test)
        cd "$home_dir"
        exec runuser -u "$viewer" -- setpriv --no-new-privs env HOME="$home_dir" DISPLAY=:10 \
            /opt/isaac-webrtc-client/isaacsim-webrtc-streaming-client --no-sandbox
        ;;
    *) echo "Usage: $0 [desktop|client|client-loopback-test]" >&2; exit 2 ;;
esac
