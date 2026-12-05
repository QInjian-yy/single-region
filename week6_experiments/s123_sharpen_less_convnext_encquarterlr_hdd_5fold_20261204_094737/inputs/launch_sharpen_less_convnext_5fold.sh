#!/usr/bin/env bash
# New files / new Screen / new results only. Existing code and caches are untouched.
set -euo pipefail
cd /media/ub/shidang_plu/MT/py_project/yujian/double_wsi/CAMELYON16_WSI_DATA/E2E_MetaSR_GCSAM
ROOT="$PWD"
PY=/home/ub/anaconda3/envs/clam_latest/bin/python
ENTRY="$ROOT/E2E_MultiScale_OptIn/multiscale_sharpen_less_convnext_train.py"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export TORCH_HOME="$ROOT/pretrained_weights/torch"
if [[ "${1:-}" == "--check-only" ]]; then
    "$PY" -u -B "$ENTRY" --check-only
    exit 0
fi
if screen -ls 2>/dev/null | grep -F 's123_sharpen_less_convnext_tiny_hdd_5fold_' >/dev/null; then
    echo 'ConvNeXt-Tiny five-fold job already running; refusing duplicate.' >&2
    exit 1
fi
test -f "$ENTRY"
test -f "$ROOT/E2E_MultiScale_OptIn/multiscale_sharpen_less_convnext_model.py"
RUN="s123_sharpen_less_convnext_tiny_hdd_5fold_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT/logs" "$ROOT/runs"
LOG="$ROOT/logs/$RUN.log"
touch "$LOG"
screen -dmS "$RUN" bash -c '
    exec >>"$4" 2>&1
    trap '\''printf "\n[exit] status=%s\n" "$?"'\'' EXIT
    "$1" -u -B "$2" --device cuda:0 --output "$3"
' _ "$PY" "$ENTRY" "$ROOT/runs/$RUN" "$LOG"
printf 'Screen %s\n日志 %s\n结果 %s\n' "$RUN" "$LOG" "$ROOT/runs/$RUN"
tail -n 20 -F -- "$LOG"
