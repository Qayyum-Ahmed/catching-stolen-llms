#!/bin/bash
# Overnight: build the attack set (6 new attacked models), collect their sessions, retrain LLMmap
# with adversarial training, evaluate. No LLM-judge / API calls anywhere: local models only.
# Every step is resumable; re-running this script continues where it stopped.
# Log: runs/defense_v1.overnight.log   Done marker: runs/defense_v1.DONE
set -u
cd "$(dirname "$0")/.."   # repo root
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 TOKENIZERS_PARALLELISM=false
PY=${PY:-.venv/bin/python}   # override: PY=python3 bash scripts/...
rm -f runs/defense_v1.DONE
step() { echo; echo "=== [$(date '+%F %T')] $*"; "$@"; local rc=$?; [ $rc -ne 0 ] && echo "!!! [$(date '+%F %T')] FAILED (exit $rc): $*"; return 0; }

NEW_ATTACKS="qwen2.5-0.5b-forge-llama llama-1b-chatqa-evade-gemma gemma-3-1b-forge-llama olmo-2-1b-forge-llama llama-1b-evade-qwen llama-1b-grpo-evade-qwen"
CLEAN="llama-3.2-1b-instruct gemma-3-1b-it qwen2.5-1.5b-instruct qwen2.5-0.5b-instruct smollm2-1.7b-instruct olmo-2-1b-instruct"
OLD_ATTACKS="llama-1b-evade-gemma llama-1b-abliterated-evade-gemma qwen2.5-1.5b-forge-llama smollm2-1.7b-forge-llama"

# 1. Qwen2.5-1.5B answers the probes (teacher for the two new Qwen-imitating evaders)
step $PY attack.py data --config configs/attacks_v2.yaml --only qwen2.5-1.5b-instruct

# 2. LoRA attacks, one process each (fresh memory per model)
for a in $NEW_ATTACKS; do step $PY attack.py train --config configs/attacks_v2.yaml --only $a; done

# 3. evaluation sessions (LLMmap test pool, 50 setups) for the new models
for m in qwen2.5-0.5b-instruct $NEW_ATTACKS; do step $PY run.py collect --config configs/llama32_1b_attacks_v2.yaml --only $m; done

# 4. train-pool sessions (30 setups) for retraining + reference fingerprints
for m in $CLEAN $OLD_ATTACKS $NEW_ATTACKS; do step $PY run.py collect --config configs/defense_trainpool.yaml --only $m; done

# 5. defense: embed, retrain variants, evaluate, report
step $PY defense.py all --config configs/defense_v1.yaml

# 6. the usual population analysis on the extended attack run (LLMmap baseline view, t-SNE etc.)
step $PY run.py featurize --config configs/llama32_1b_attacks_v2.yaml
step $PY run.py analyze --config configs/llama32_1b_attacks_v2.yaml
step $PY run.py visualize --config configs/llama32_1b_attacks_v2.yaml

echo; echo "=== [$(date '+%F %T')] ALL DONE"
touch runs/defense_v1.DONE
