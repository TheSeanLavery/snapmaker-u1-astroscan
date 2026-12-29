#!/bin/sh
# 1-command remote installer from Mac/Linux/WSL onto an existing paxx12 Snapmaker U1
# Usage: ./paxx12_overlay/deploy_ssh.sh <U1_IP_OR_HOSTNAME> [root]
set -eu

if [ $# -lt 1 ]; then
    echo "Usage: $0 <U1_IP_OR_HOSTNAME> [ssh_user=root]" >&2
    exit 1
fi

HOST="$1"
USER="${2:-root}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REMOTE_STAGE="/userdata/.astroscan_install_stage"

echo "[deploy] Staging AstroScan overlay + daemon + Zero-PC WebGPU/WASM UI to ${USER}@${HOST}..."
ssh -o ConnectTimeout=8 "${USER}@${HOST}" "rm -rf '$REMOTE_STAGE' && mkdir -p '$REMOTE_STAGE'"
tar -C "$REPO_ROOT" -cf - u1_daemon paxx12_overlay astroscan/web | ssh "${USER}@${HOST}" "tar -C '$REMOTE_STAGE' -xf -"

echo "[deploy] Running paxx12_overlay/install.sh on ${HOST}..."
ssh "${USER}@${HOST}" "sh '$REMOTE_STAGE/paxx12_overlay/install.sh' && rm -rf '$REMOTE_STAGE'"

echo "[deploy] Verifying live health endpoint http://${HOST}:8290/health ..."
for _i in 1 2 3 4 5 6; do
    if curl -fsS "http://${HOST}:8290/health"; then
        echo ""
        break
    fi
    sleep 0.5
done
echo "[deploy] Open Zero-PC AstroScan Studio at: http://${HOST}/astroscan/ (or http://${HOST}:8290/)"
