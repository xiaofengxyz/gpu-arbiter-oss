#!/usr/bin/env bash
# 閫氱敤 Ubuntu / Linux tela-serve 鍚姩鑴氭湰锛?GB+ 娑堣垂绾?GPU 鎺ㄨ崘榛樿閰嶇疆锛?# - 榛樿浠呯粦瀹?127.0.0.1:8080 骞跺惎鐢?TELA_OFFLINE=1锛岄伩鍏嶆毚闇插叕缃戜笌杩愯鏃跺鑱斻€?# - 鏀寔閫氳繃鐜鍙橀噺鎴?~/.config/gpu-arbiter/tela.env 瑕嗙洊璺緞涓庢樉瀛?鍐呭瓨棰勭畻銆?set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

# 鑻ュ瓨鍦ㄥ彲閫夌幆澧冮厤缃枃浠跺垯鍏堣鍔犺浇锛堝懡浠よ鏄惧紡浼犲叆鐨勭幆澧冨彉閲忎粛鍏锋渶楂樹紭鍏堢骇锛?ENV_FILE="${TELA_ENV_FILE:-$HOME/.config/gpu-arbiter/tela.env}"
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

# 鏍规嵁瀹夸富鏈虹墿鐞嗗唴瀛樿嚜鍔ㄦ帹瀵煎悎鐞嗙殑榛樿 RAM 棰勭畻锛?6GB 鏈哄瀷 10gb锛?2GB+ 鏈哄瀷 24gb锛?detect_default_ram_budget() {
  if [ -r /proc/meminfo ]; then
    local mem_kb mem_gb
    mem_kb="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
    mem_gb="$(( mem_kb / 1024 / 1024 ))"
    if [ "$mem_gb" -le 20 ]; then
      echo "10gb"
      return
    fi
  fi
  echo "24gb"
}

TELA_BIN="${TELA_BIN:-$(command -v tela || echo "$HOME/.local/bin/tela")}"
LISTEN="${TELA_LISTEN:-127.0.0.1:8080}"
MODELS_DIR="${TELA_MODELS:-$HOME/ComfyUI/models}"
SPILL_DIR="${TELA_SPILL_DIR:-$HOME/tela-spill}"
WORK_DIR="${TELA_WORK_DIR:-$HOME/tela-work}"
CHECKPOINT="${TELA_CHECKPOINT:-minimax_h3_ref2va_pruned_int8_convrot.safetensors}"
DIT_QUANT="${TELA_DIT_QUANT:-int8}"
# Blackwell (sm_120) 鎺ㄨ崘 text=auto锛堣嚜鍔ㄥ懡涓?nvfp4_awq锛夛紱Ada (sm_89) 鎺ㄨ崘 text=int8
TEXT_QUANT="${TELA_TEXT_QUANT:-auto}"
VAE_ENC_QUANT="${TELA_VAE_ENC_QUANT:-fp16}"
VAE_DEC_QUANT="${TELA_VAE_DEC_QUANT:-int8:bf16}"
SAMPLER="${TELA_SAMPLER:-res_multistep}"
STEPS="${TELA_STEPS:-14}"
VRAM_BUDGET="${TELA_VRAM_BUDGET:-6000mb}"
RAM_BUDGET="${TELA_RAM_BUDGET:-$(detect_default_ram_budget)}"

if [ ! -x "$TELA_BIN" ]; then
  echo "[tela-serve] ERROR: tela binary not found or not executable: $TELA_BIN" >&2
  echo "[tela-serve] Set TELA_BIN or install tela into \$HOME/.local/bin/tela" >&2
  exit 1
fi

mkdir -p "$SPILL_DIR" "$WORK_DIR" "$MODELS_DIR/loras" "$MODELS_DIR/refmods"

export TELA_MODELS="$MODELS_DIR"
export TELA_SPILL_DIR="$SPILL_DIR"
export TELA_OFFLINE="${TELA_OFFLINE:-1}"

exec "$TELA_BIN" serve \
  --listen "$LISTEN" \
  --models "$MODELS_DIR" \
  --checkpoint "$CHECKPOINT" \
  --quant "dit=$DIT_QUANT" \
  --quant "text=$TEXT_QUANT" \
  --quant "vae-video-enc=$VAE_ENC_QUANT" \
  --quant "vae-video-dec=$VAE_DEC_QUANT" \
  --sampler "$SAMPLER" \
  --steps "$STEPS" \
  --vram-budget "$VRAM_BUDGET" \
  --ram-budget "$RAM_BUDGET" \
  --spill-dir "$SPILL_DIR" \
  --work-dir "$WORK_DIR" \
  --spark off \
  --step-cache off \
  "$@"
