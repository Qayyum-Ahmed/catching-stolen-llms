#!/bin/bash
# Fetches the two external dependencies at the exact versions we used, and checks them.
#   external/LLMmap     LLMmap (Pasquini et al., USENIX Security 2025): probe queries, prompt
#                       configurations, pretrained fingerprint network, 52-LLM dataset. Unmodified.
#   external/wildbench  WildBench v2 test set + official WB-Score judge template (utility only).
set -euo pipefail
cd "$(dirname "$0")"

LLMMAP_COMMIT=f661d550e3409d1bdf7e00b34bcec15296c5215e
WB_DATA_REV=26c49eb39d7d5ce2099b0bbafed5a88dcce954ec     # huggingface.co/datasets/allenai/WildBench
WB_CODE_COMMIT=d6b8dcaf377d173d031980f97c16e1a82618c03d   # github.com/allenai/WildBench

mkdir -p external/wildbench
if [ ! -d external/LLMmap/.git ]; then
  git clone https://github.com/pasquini-dario/LLMmap external/LLMmap
fi
git -C external/LLMmap checkout -q "$LLMMAP_COMMIT"

fetch() {  # url, out, sha256
  [ -f "$2" ] || curl -fL --retry 3 -o "$2" "$1"
  echo "$3  $2" | shasum -a 256 -c -
}
fetch "https://huggingface.co/datasets/allenai/WildBench/resolve/$WB_DATA_REV/v2/test-00000-of-00001.parquet" \
      external/wildbench/test-v2.parquet e1fbdc5d46deca34e77f92991c23b0476860e26adf2bf28379a3bb3bf00d3ed6
fetch "https://raw.githubusercontent.com/allenai/WildBench/$WB_CODE_COMMIT/evaluation/eval_template.score.v2.md" \
      external/wildbench/eval_template.score.v2.md c5984ae77b009f8dad0e8e37093348345f4e8d3099ce812bd7799ef7b73f005f
echo "setup done"
