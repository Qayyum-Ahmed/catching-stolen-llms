#!/bin/bash
# Defense vs published attacks. Local models only. Resumable; log: runs/published_attacks_v1.log
set -u
cd "$(dirname "$0")/.."   # repo root
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 TOKENIZERS_PARALLELISM=false
PY=${PY:-.venv/bin/python}   # override: PY=python3 bash scripts/...
C=configs/published_attacks.yaml
rm -f runs/published_attacks_v1.DONE
step() { echo; echo "=== [$(date '+%F %T')] $*"; "$@"; local rc=$?; [ $rc -ne 0 ] && echo "!!! [$(date '+%F %T')] FAILED (exit $rc): $*"; return 0; }
GP="llama-1b-evade-gemma llama-1b-evade-qwen qwen2.5-1.5b-forge-llama olmo-2-1b-forge-llama"

# paper 1: rewriting filter, then an early report
step $PY published.py rewrite --config $C
step $PY published.py evaluate --config $C
step $PY published.py report --config $C

# paper 2: GhostPrint, one process per stage/model
for a in $GP; do
  step $PY published.py gp-candidates --config $C --only $a
  step $PY published.py gp-select --config $C --only $a
  step $PY published.py gp-train --config $C --only $a
  step $PY run.py collect --config configs/ghostprint_eval.yaml --only gp-$a
done
step $PY published.py evaluate --config $C
step $PY published.py report --config $C
echo; echo "=== [$(date '+%F %T')] ALL DONE"; touch runs/published_attacks_v1.DONE
