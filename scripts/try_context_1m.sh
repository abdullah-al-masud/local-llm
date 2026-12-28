#!/usr/bin/env bash
# scripts/try_context_1m.sh
# Attempt a 1M-token context window for Qwen4-35B-A3B (native GGUF cap: 1048576).
#
# WARNING: llama-server binds port 8080, so the currently running server MUST be
# stopped first (this script kills it, waits for VRAM to free, then launches).
#
# Usage:
#   ./scripts/try_context_1m.sh          # kill current server, launch 1M attempt
#   ./scripts/try_context_1m.sh --dry    # only print the exact command, no changes
#
# Monitor from another terminal:
#   watch -n 5 nvidia-smi
#   tail -f /tmp/llama-server-mtp.log
#   watch -n 2 'curl -s http://127.0.0.1:8080/metrics | grep -E "kv|vram|buffer"'

set -euo pipefail
cd "$(dirname "$0")/.."

CTX="${LLM_CTX:-1048576}"
LOG_DIR="${LOCAL_LLM_LOG_DIR:-/tmp}"
# start_server.sh writes the llama-server log to ${LOG_DIR}/llama-server-*.log
# (mtp mode -> llama-server-mtp.log); this script no longer captures a
# separate launcher log because it now runs in the foreground.
LOG="$LOG_DIR/llama-server-mtp.log"

echo "=== 1M context attempt for Qwen4-35B-A3B ==="
echo "n_ctx target : $CTX tokens"
echo "server log   : $LOG"
echo

if [[ "${1:-}" == "--dry" ]]; then
  echo "(dry run) Would execute:"
  echo "  LLM_CTX=$CTX LLM_VRAM=24 LOCAL_LLM_LOG_DIR=$LOG_DIR LLM_MONITOR=0 \\"
  echo "    ./scripts/start_server.sh"
  echo "  (after stopping the current llama-server so port 8080 + VRAM are free)"
  exit 0
fi

# 1) Stop the running server gracefully (TERM first; kill -9 after 30 s).
if pgrep -x llama-server >/dev/null; then
  echo "[*] Stopping current llama-server..."
  pkill -TERM -x llama-server || true
  for i in $(seq 1 30); do
    pgrep -x llama-server >/dev/null || break
    sleep 1
  done
  if pgrep -x llama-server >/dev/null; then
    echo "[!] Still running after 30s, sending KILL"
    pkill -KILL -x llama-server || true
    sleep 2
  fi
fi

# 2) Wait for VRAM to drop below 1 GiB used (up to 60 s).
echo -n "[*] Waiting for VRAM to free..."
for i in $(seq 1 60); do
  used_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  [[ "${used_mib:-99999}" -lt 1024 ]] && break
  sleep 1
done
echo " done (${used_mib:-?} MiB used)."

# 3) Launch with 1M context. Logs go to /tmp (never touches ~/llama-server-mtp.log).
echo "[*] Launching llama-server with n_ctx=$CTX ..."
rm -f "$LOG"
LLM_CTX="$CTX" LLM_VRAM=24 LOCAL_LLM_LOG_DIR="$LOG_DIR" LLM_MONITOR=0 \
  setsid nohup ./scripts/start_server.sh </dev/null >"$LOG_DIR/ctx-1m-launch.log" 2>&1 &

echo "[*] Done. Now monitor:"
echo "      watch -n 5 nvidia-smi"
echo "      tail -f $LOG"
echo
echo "    Expected outcomes:"
echo "      - If it loads: KV buffer size line in $LOG shows ~6-9 GiB, server stays up."
echo "      - If it OOMs: server exits and the log shows 'failed to allocate'."
echo "        Fall back: re-run with LLM_CTX=524288, then 393216."
