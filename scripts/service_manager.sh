#!/usr/bin/env bash
# ==============================================================================
# Helper to render, install, enable, start, stop, or check the systemd
# background service.
#
# The unit (configs/local-llm.service) is a TEMPLATE: it execs
# scripts/start_server.sh with Environment=LLM_* lines, so the service uses
# the same config/registry/flag logic as an interactive launch. `install`
# renders the placeholders from this repo's location + your config.env /
# configs/*.yaml (overridable via LLM_MODEL/LLM_VRAM/LLM_CTX/LLM_KV env).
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

# Render the template: substitute __REPO_ROOT__ and the four LLM_* defaults
# that make start_server.sh fully non-interactive under systemd.
render_unit() {
    local model vram ctx kv
    model="${LLM_MODEL:-}"
    if [ -z "${model}" ]; then
        if [ -t 0 ]; then
            read -rp "Model to serve (name/alias substring or GGUF path): " model
        fi
        if [ -z "${model}" ]; then
            echo "[!] LLM_MODEL is required (env or prompt) — the unit cannot" >&2
            echo "    be non-interactive without it." >&2
            return 1
        fi
    fi
    vram="${LLM_VRAM:-$(python3 "${REPO_ROOT}/scripts/yconf.py" get vram.default_target_gb)}"
    ctx="${LLM_CTX:-$(python3 "${REPO_ROOT}/scripts/yconf.py" get defaults.ctx_tokens)}"
    kv="${LLM_KV:-$(python3 "${REPO_ROOT}/scripts/yconf.py" get defaults.speed_mode)}"
    sed -e "s|__REPO_ROOT__|${REPO_ROOT}|g" \
        -e "s|__LLM_MODEL__|${model}|g" \
        -e "s|__LLM_VRAM__|${vram}|g" \
        -e "s|__LLM_CTX__|${ctx}|g" \
        -e "s|__LLM_KV__|${kv}|g" \
        "${SERVICE_SRC}"
}

mkdir -p "${USER_SYSTEMD_DIR}"

case "${1:-status}" in
    render)
        render_unit
        ;;
    install)
        echo "[*] Installing user systemd service..."
        render_unit > "${USER_SYSTEMD_DIR}/${SERVICE_NAME}"
        systemctl --user daemon-reload
        systemctl --user enable "${SERVICE_NAME}"
        echo "[✓] Service installed and enabled on boot."
        echo "    Unit: ${USER_SYSTEMD_DIR}/${SERVICE_NAME}"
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
    uninstall)
        echo "[*] Removing ${SERVICE_NAME}..."
        systemctl --user disable --now "${SERVICE_NAME}" 2>/dev/null || true
        rm -f "${USER_SYSTEMD_DIR}/${SERVICE_NAME}"
        systemctl --user daemon-reload
        echo "[✓] Removed."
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
        echo "Usage: $0 {render|install|start|stop|restart|status|logs|uninstall}"
        exit 1
        ;;
esac
