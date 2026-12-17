#!/usr/bin/env bash
# 閫氱敤 Ubuntu / Linux 娓叉煋寮曟搸妯″紡鍒囨崲宸ュ叿锛圕omfyUI <-> tela-serve锛?# 鏀寔鍦ㄧ嫭鍗犳ā寮忎笌鍏卞瓨妯″紡涔嬮棿瀹夊叏鍒囨崲锛屽苟鍦ㄩ噴鏀炬樉瀛樺墠绛夊緟 /health 灏辩华銆?set -euo pipefail

COMFY_UNIT="${COMFY_UNIT:-comfyui.service}"
TELA_UNIT="${TELA_UNIT:-tela-serve.service}"
COMFY_URL="${COMFY_URL:-http://127.0.0.1:8188}"
TELA_URL="${TELA_URL:-http://127.0.0.1:8080}"

usage() {
  cat <<'EOF'
Usage: switch_engine.sh <comfyui|tela|both|free|status>

Modes:
  comfyui  Unload & stop tela-serve, start ComfyUI only (exclusive GPU/RAM)
  tela     Unload & stop ComfyUI, start tela-serve only (exclusive GPU/RAM)
  both     Run both ComfyUI (with tela thin nodes) and tela-serve
  free     Release VRAM on whichever engine(s) are running via POST /free
  status   Show systemd service status, HTTP health, and nvidia-smi memory usage

Environment overrides:
  COMFY_UNIT  systemd user unit for ComfyUI (default: comfyui.service)
  TELA_UNIT   systemd user unit for tela-serve (default: tela-serve.service)
  COMFY_URL   ComfyUI HTTP URL (default: http://127.0.0.1:8188)
  TELA_URL    tela-serve HTTP URL (default: http://127.0.0.1:8080)
EOF
}

free_tela() {
  if curl -fsS --max-time 5 -X POST "$TELA_URL/free" >/dev/null 2>&1; then
    echo "[switch] tela VRAM freed ($TELA_URL/free)"
  fi
}

free_comfy() {
  if curl -fsS --max-time 5 -X POST "$COMFY_URL/free" \
      -H "Content-Type: application/json" \
      -d '{"unload_models":true,"free_memory":true}' >/dev/null 2>&1; then
    echo "[switch] ComfyUI VRAM freed ($COMFY_URL/free)"
  fi
}

wait_http() {
  local name="$1" url="$2" tries="${3:-30}"
  for _ in $(seq 1 "$tries"); do
    if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      echo "[switch] $name ready ($url)"
      return 0
    fi
    sleep 1
  done
  echo "[switch] WARNING: $name did not respond at $url within ${tries}s" >&2
  return 1
}

wait_tela_ready() {
  local tries="${1:-30}"
  for _ in $(seq 1 "$tries"); do
    local health
    health="$(curl -fsS --max-time 2 "$TELA_URL/health" 2>/dev/null || true)"
    if printf '%s' "$health" | grep -q '"ready":true'; then
      echo "[switch] tela-serve ready ($TELA_URL/health)"
      return 0
    fi
    sleep 1
  done
  echo "[switch] WARNING: tela-serve did not become ready at $TELA_URL within ${tries}s" >&2
  return 1
}

show_status() {
  echo "=== systemd --user services ==="
  local extra_units=()
  for candidate in gpu-arbiter.service llama-router.service gpu-gateway.service; do
    if systemctl --user list-unit-files "$candidate" 2>/dev/null | grep -q "^${candidate}"; then
      extra_units+=("$candidate")
    fi
  done
  for unit in "$COMFY_UNIT" "$TELA_UNIT" "${extra_units[@]}"; do
    local state
    state="$(systemctl --user is-active "$unit" 2>/dev/null || true)"
    printf "  %-24s %s\n" "$unit" "${state:-unknown}"
  done

  echo "=== HTTP endpoints ==="
  if curl -fsS --max-time 2 "$COMFY_URL/system_stats" >/dev/null 2>&1; then
    echo "  ComfyUI ($COMFY_URL): UP"
  else
    echo "  ComfyUI ($COMFY_URL): DOWN"
  fi
  if curl -fsS --max-time 2 "$TELA_URL/health" >/dev/null 2>&1; then
    echo "  tela    ($TELA_URL): UP"
  else
    echo "  tela    ($TELA_URL): DOWN"
  fi

  echo "=== GPU memory ==="
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true
}

cmd="${1:-status}"
case "$cmd" in
  comfyui)
    free_tela
    systemctl --user stop "$TELA_UNIT" 2>/dev/null || true
    systemctl --user start "$COMFY_UNIT"
    wait_http "ComfyUI" "$COMFY_URL/system_stats" 30 || true
    show_status
    ;;
  tela)
    free_comfy
    systemctl --user stop "$COMFY_UNIT" 2>/dev/null || true
    systemctl --user start "$TELA_UNIT"
    wait_tela_ready 30 || true
    show_status
    ;;
  both)
    systemctl --user start "$TELA_UNIT"
    systemctl --user start "$COMFY_UNIT"
    wait_tela_ready 30 || true
    # 鍚姩灏辩华鍚庡仠鏀?tela 鏄惧瓨锛堟寜闇€ ~0.5s 鎭㈠锛夛紝纭繚鍘熺敓 ComfyUI 鎷ユ湁瀹屾暣鏄惧瓨棰勭畻
    free_tela
    wait_http "ComfyUI" "$COMFY_URL/system_stats" 30 || true
    show_status
    ;;
  free)
    free_tela
    free_comfy
    show_status
    ;;
  status)
    show_status
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
