#!/bin/bash
# 3-round adaptive GhostPrint on 2 attacks + 150-session evaluation. Local models only. Resumable.
# Log: runs/adaptive3_v1.log ; done marker: runs/adaptive3_v1.DONE
set -u
cd "$(dirname "$0")/.."   # repo root
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 TOKENIZERS_PARALLELISM=false
PY=${PY:-.venv/bin/python}   # override: PY=python3 bash scripts/...
C=configs/published_v3.yaml
E=configs/adaptive3_eval.yaml
rm -f runs/adaptive3_v1.DONE
step() { echo; echo "=== [$(date '+%F %T')] $*"; "$@"; local rc=$?; [ $rc -ne 0 ] && echo "!!! [$(date '+%F %T')] FAILED (exit $rc): $*"; return 0; }

for a in llama-1b-evade-gemma olmo-2-1b-forge-llama; do
  ln -sfn agp-$a models/agp3-$a-r1       # round 1 = the 1-round adaptive model from run_rewriting_defense_and_adaptive_gp.sh
  for r in 2 3; do                       # round 1 = published_v2's agp-$a (symlinked as agp3-$a-r1)
    step $PY published.py gp-candidates --config $C --only $a --round $r
    step $PY published.py gp-select --config $C --only $a --round $r
    step $PY published.py gp-train --config $C --only $a --round $r
  done
  step $PY run.py collect --config $E --only agp3-$a $a agp-$a
  step $PY adaptive3.py evaluate          # partial report after each attack
done
echo; echo "=== [$(date '+%F %T')] ALL DONE"; touch runs/adaptive3_v1.DONE
