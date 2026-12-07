#!/bin/bash
# Next steps: rewriting-aware defense + adaptive GhostPrint. Local models only. Resumable.
# Log: runs/next_v1.log ; done marker: runs/next_v1.DONE
set -u
cd "$(dirname "$0")/.."   # repo root
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 TOKENIZERS_PARALLELISM=false
PY=${PY:-.venv/bin/python}   # override: PY=python3 bash scripts/...
C=configs/published_v2.yaml
rm -f runs/next_v1.DONE
step() { echo; echo "=== [$(date '+%F %T')] $*"; "$@"; local rc=$?; [ $rc -ne 0 ] && echo "!!! [$(date '+%F %T')] FAILED (exit $rc): $*"; return 0; }
GP="llama-1b-evade-gemma llama-1b-evade-qwen qwen2.5-1.5b-forge-llama olmo-2-1b-forge-llama"

# (1) rewriting-aware defense: rewrite train-pool sessions (2 filter folds), train 8 networks, early report
step $PY published.py rewrite-train --config $C
step $PY rwdefense.py train
step $PY rwdefense.py evaluate
step $PY rwdefense.py report

# (2) adaptive GhostPrint: surrogate = our defended network (round-1 candidates reused)
for a in $GP; do
  step $PY published.py gp-candidates --config $C --only $a
  step $PY published.py gp-select --config $C --only $a
  step $PY published.py gp-train --config $C --only $a
  step $PY run.py collect --config configs/ghostprint_adaptive_eval.yaml --only agp-$a
done
step $PY rwdefense.py evaluate
step $PY rwdefense.py report
echo; echo "=== [$(date '+%F %T')] ALL DONE"; touch runs/next_v1.DONE
