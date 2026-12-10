#!/usr/bin/env bash
# Isolated five-fold UniConvNet-T run; folds execute in separate serial processes.
set -euo pipefail
cd /media/ub/shidang_plu/MT/py_project/yujian/double_wsi/CAMELYON16_WSI_DATA/E2E_MetaSR_GCSAM
ROOT="$PWD"
PY=/home/ub/anaconda3/envs/uniconvnet_t/bin/python
ENTRY="$ROOT/E2E_MultiScale_OptIn/multiscale_sharpen_less_uniconvnet_train.py"
VERIFY="$ROOT/E2E_MultiScale_OptIn/verify_uniconvnet_t.py"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
test -f "$ROOT/pretrained_weights/uniconvnet_t_1k_224_ema.pth"
"$PY" -u -B "$ENTRY" --check-only
"$PY" -u -B "$VERIFY" --device cuda:0 --precision bf16 --regions 2
RUN="s123_sharpen_less_uniconvnet_t_official_fastram_v1_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT/logs" "$ROOT/runs"
LOG="$ROOT/logs/$RUN.log"
touch "$LOG"
screen -dmS "$RUN" bash -c '
    set -euo pipefail
    exec >>"$2" 2>&1
    trap '\''printf "\n[exit] status=%s\n" "$?"'\'' EXIT
    "$1" -u -B "$3" --device cuda:0 --output "$4"
' _ "$PY" "$LOG" "$ENTRY" "$ROOT/runs/$RUN"
printf 'Screen: %s\nLog: %s\nOutput: %s\n' "$RUN" "$LOG" "$ROOT/runs/$RUN"
