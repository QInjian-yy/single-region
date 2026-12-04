#!/usr/bin/env bash
# Run one combined coverage/ignore + hard-negative ranking experiment.
# Usage: bash E2E_MultiScale_OptIn/launch_selector_cov05_rank_5fold.sh [XML_OR_ZIP ...]
set -euo pipefail
ROOT=/media/ub/shidang_plu/MT/py_project/yujian/double_wsi/CAMELYON16_WSI_DATA/E2E_MetaSR_GCSAM
cd "$ROOT"
PY=/home/ub/anaconda3/envs/clam_latest/bin/python
MODULE=E2E_MultiScale_OptIn.lr_lesion_selector_cov05_rank
PROTO="$ROOT/data_protocols/camil_5fold_seed123_sourcestrat"
OLD="$ROOT/runs/s123_scaleproj_lrselect_folds1to4_20261126_150313"
REF0="$ROOT/runs/lr_lesion_selector_fold0_20261125_202258/selector.pt"
[[ -x "$PY" && -d "$PROTO" && -f E2E_MultiScale_OptIn/lr_lesion_selector_cov05_rank.py ]] || { echo 'Missing Python, protocol, or new selector .py'; exit 1; }
[[ -f "$REF0" ]] || { echo "Missing $REF0"; exit 1; }
for F in 1 2 3 4; do
    [[ -f "$OLD/selector_fold_$F/selector.pt" ]] || { echo "Missing reference fold $F"; exit 1; }
done
# Historical annotation location; explicit positional arguments override it.
if (( $# == 0 )); then
    set -- "$ROOT/../testing/lesion_annotations.zip"
fi
ANN=()
for A in "$@"; do
    [[ -e "$A" ]] || { echo "Annotation path does not exist: $A"; echo 'Pass original XML/ZIP path(s) as arguments.'; exit 1; }
    ANN+=("$(realpath "$A")")
done
if screen -ls 2>/dev/null | grep -q '\.s123_selector_cov05_rank_hdd_5fold_'; then
    echo 'An experiment with this recipe already has a Screen session. Not starting a duplicate.'
    exit 1
fi
# Preflight original annotation hashes (all folds); prevents accidental label-source changes.
"$PY" -B - "$REF0" "$OLD" "${ANN[@]}" <<'PY'
import hashlib, sys
from pathlib import Path
import torch
from E2E_MultiScale_OptIn.lr_lesion_selector_cov05_rank import annotation_payloads
refs=[Path(sys.argv[1])]+[Path(sys.argv[2])/f'selector_fold_{i}'/'selector.pt' for i in range(1,5)]
expected={}
for f,p in enumerate(refs):
    c=torch.load(p,map_location='cpu',weights_only=True)
    assert c['fold']==f, f'Wrong checkpoint fold: {p}'
    for k,v in c['xml_sha256'].items():
        if k in expected and expected[k]!=v: raise ValueError(f'Conflicting reference XML {k}')
        expected[k]=v
seen=set()
for k,payload in annotation_payloads([Path(p) for p in sys.argv[3:]],{k.lower():k for k in expected}):
    if hashlib.sha256(payload).hexdigest()!=expected[k]: raise ValueError(f'XML hash mismatch: {k}')
    seen.add(k)
missing=set(expected)-seen
if missing: raise ValueError(f'Missing {len(missing)} original XML(s): {sorted(missing)[:12]}; supply all original annotation paths')
print(f'[preflight] Verified {len(seen)} unique original XML hashes across all folds',flush=True)
PY
RUN="s123_selector_cov05_rank_hdd_5fold_$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/runs/$RUN"
LOG="$ROOT/logs/$RUN.log"
mkdir -p "$ROOT/logs" "$ROOT/runs"
mkdir "$OUT"
# Pass paths through positional arguments, not shell string interpolation.
screen -dmS "$RUN" bash -c '
set -Eeuo pipefail
PY=$1; MODULE=$2; PROTO=$3; OLD=$4; REF0=$5; OUT=$6; LOG=$7; shift 7
exec >>"$LOG" 2>&1
trap '\''rc=$?; echo "[exit] status=$rc"; exit "$rc"'\'' EXIT
printf "[start] %s\n" "$(date -Is)"
printf "[annotation] %s\n" "$@"
for F in 0 1 2 3 4; do
    REF="$OLD/selector_fold_$F/selector.pt"
    if [[ $F == 0 ]]; then REF=$REF0; fi
    echo "===== Fold $F train selector ====="
    "$PY" -u -B -m "$MODULE" train \
        --protocol-dir "$PROTO" --fold "$F" --annotations "$@" \
        --reference "$REF" --batch-size 16 --device cuda:0 \
        --epochs 20 --patience 4 --coverage-threshold 0.05 \
        --rank-weight 0.1 --margin 0.5 --rank-k 4 \
        --output "$OUT/selector_fold_$F"
done
"$PY" -u -B - "$OUT" <<'\''PY'\''
import json, sys
from pathlib import Path
from statistics import mean, stdev
p=Path(sys.argv[1]); folds=[json.loads((p/f"selector_fold_{f}"/"summary.json").read_text()) for f in range(5)]
summary={"folds":folds}
for metric in ("hit_at_4_any","hit_at_4_05","hit_at_4_10","lesion_mean_coverage_at_4"):
    print(f"===== {metric} =====")
    stats={}
    for version in ("original","improved"):
        values=[r[version][metric] for r in folds if r[version][metric] is not None]
        stats[version]={"mean":mean(values) if values else None,"std":stdev(values) if len(values)>1 else None,"valid_folds":len(values)}
        print(f"{version}: {stats[version]}")
    summary[metric]=stats
    if stats["original"]["mean"] is not None and stats["improved"]["mean"] is not None:
        print(f"delta={(stats['\''improved'\'']['\''mean'\'']-stats['\''original'\'']['\''mean'\''])*100:+.2f} pp")
(p/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print("[five folds] selector training complete; HR caches unchanged")
PY
' _ "$PY" "$MODULE" "$PROTO" "$OLD" "$REF0" "$OUT" "$LOG" "${ANN[@]}"
echo "Screen: $RUN"
echo "Log: $LOG"
echo "Results: $OUT"
echo 'Ctrl+C exits tail only; training continues in Screen.'
tail -n 20 -F "$LOG"
