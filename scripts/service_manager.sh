#!/usr/bin/env bash
# ==============================================================================
# Helper to install, enable, start, stop, or check the systemd background service
# ==============================================================================

set -euo pipefail

SERVICE_NAME="local-llm.service"
USER_SYSTEMD_DIR="${HOME}/.config/systemd/user"
# Resolve this repo's location from the script itself (portable across machines).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_SRC="${REPO_ROOT}/configs/${SERVICE_NAME}"

if [ ! -f "${SERVICE_SRC}" ]; then
    echo "[!] Service template not found at ${SERVICE_SRC}."
    exit 1
fi

mkdir -p "${USER_SYSTEMD_DIR}"

case "${1:-status}" in
    install)
        echo "[*] Installing user systemd service..."
        cp "${SERVICE_SRC}" "${USER_SYSTEMD_DIR}/${SERVICE_NAME}"
        systemctl --user daemon-reload
        systemctl --user enable "${SERVICE_NAME}"
        echo "[✓] Service installed and enabled on boot."
        echo "Run '$0 start' to start it now."
        ;;
    start)
        echo "[*] Starting ${SERVICE_NAME}..."
        systemctl --user start "${SERVICE_NAME}"
        systemctl --user status "${SERVICE_NAME}" --no-pager
        ;;
    stop)
        echo "[*] Stopping ${SERVICE_NAME} (frees VRAM for training)..."
        systemctl --user stop "${SERVICE_NAME}"
        echo "[✓] Stopped. VRAM freed."
        ;;
    restart)
        echo "[*] Restarting ${SERVICE_NAME}..."
        systemctl --user restart "${SERVICE_NAME}"
        ;;
    status)
        systemctl --user status "${SERVICE_NAME}" --no-pager || true
        ;;
    logs)
        journalctl --user -u "${SERVICE_NAME}" -f
        ;;
    *)
        echo "Usage: $0 {install|start|stop|restart|status|logs}"
        exit 1
        ;;
esac
