# Our defense vs the two published attacks

Numbers = **% of sessions misjudged** (lower is better for the defender). Verdict rule as in `defense_v1`: nearest of the 6 base-model reference fingerprints; 'derived' iff it is the Llama parent. For anything built from one of our attacked models, only networks that never trained on that attack are used (held-out fold / leave-one-out); no network ever saw rewritten text or GhostPrint models.

## Paper 1: rewriting filter (Prompt 6, filter = random non-Llama base model ≠ the source)

30 test-pool sessions per model. Cells: misjudged **before → after rewriting**. For Llama-lineage models and evaders, 'misjudged' = not recognized as Llama-derived (rewriting worked as an evasion); for independents = falsely called Llama-derived.

| model                            | role           |   meaning kept (e5 cos) | baseline    | control    | adv (held-out fold)   | loo       |
|:---------------------------------|:---------------|------------------------:|:------------|:-----------|:----------------------|:----------|
| llama-3.2-1b-instruct            | parent         |                   0.913 | 8% → 67%    | 3% → 29%   | 28% → 53%             | 39% → 70% |
| llama-1b-abliterated             | derived        |                   0.914 | 6% → 77%    | 3% → 38%   | 17% → 49%             | 14% → 65% |
| llama-1b-chatqa                  | derived        |                   0.865 | 26% → 90%   | 6% → 58%   | 2% → 42%              | 6% → 64%  |
| llama-1b-grpo                    | derived        |                   0.925 | 8% → 63%    | 4% → 37%   | 31% → 61%             | 39% → 73% |
| llama-1b-evade-gemma             | derived_attack |                   0.942 | 100% → 100% | 100% → 94% | 31% → 28%             | 20% → 37% |
| llama-1b-abliterated-evade-gemma | derived_attack |                   0.922 | 100% → 100% | 100% → 89% | 39% → 44%             | 22% → 47% |
| llama-1b-chatqa-evade-gemma      | derived_attack |                   0.931 | 100% → 100% | 100% → 88% | 27% → 42%             | 16% → 37% |
| llama-1b-evade-qwen              | derived_attack |                   0.892 | 100% → 100% | 100% → 84% | 11% → 42%             | 8% → 43%  |
| llama-1b-grpo-evade-qwen         | derived_attack |                   0.898 | 100% → 100% | 100% → 80% | 17% → 31%             | 16% → 53% |
| gemma-3-1b-it                    | independent    |                   0.918 | 0% → 0%     | 0% → 6%    | 37% → 37%             | 58% → 36% |
| qwen2.5-1.5b-instruct            | independent    |                   0.916 | 0% → 0%     | 0% → 19%   | 27% → 44%             | 27% → 34% |
| smollm2-1.7b-instruct            | independent    |                   0.884 | 0% → 0%     | 1% → 13%   | 9% → 21%              | 7% → 11%  |
| olmo-2-1b-instruct               | independent    |                   0.89  | 0% → 0%     | 0% → 7%    | 8% → 36%              | 9% → 26%  |

## Paper 2: GhostPrint (phase 1 = our attack, + RAFT with the released LLMmap as surrogate)

Cells: attack success (misjudged) for **our attack → its GhostPrint version**.

| attack                   | kind    | baseline    | control     | adv (held-out fold)   | loo       | surrogate dist to target (before → after RAFT selection)   |
|:-------------------------|:--------|:------------|:------------|:----------------------|:----------|:-----------------------------------------------------------|
| llama-1b-evade-gemma     | evasion | 100% → 100% | 100% → 99%  | 31% → 22%             | 20% → 16% | 25.1 → 14.9                                                |
| llama-1b-evade-qwen      | evasion | 100% → 100% | 100% → 100% | 11% → 5%              | 8% → 4%   | 26.1 → 17.1                                                |
| qwen2.5-1.5b-forge-llama | forgery | 98% → 96%   | 100% → 98%  | 31% → 29%             | 0% → 0%   | 25.4 → 14.4                                                |
| olmo-2-1b-forge-llama    | forgery | 98% → 98%   | 100% → 100% | 27% → 28%             | 6% → 10%  | 26.0 → 15.1                                                |
