# Next steps: rewriting-aware defense + adaptive GhostPrint

Numbers = **% of sessions misjudged** (lower = better for the defender). Every network is scored only on attacks it never trained on; rewriting-aware networks only on rewrites by the filter fold they never saw.

## 1. Paper 1 rewriting filter: before → after rewriting

Rewritten sessions: 30 test-pool sessions per model (rewrite_filter_v1). 'before' = the model's clean test-pool sessions.

| group                          | baseline    | control    | adv (held-out fold)   | loo       | adv + rewrite-aware (new)   |
|:-------------------------------|:------------|:-----------|:----------------------|:----------|:----------------------------|
| Llama parent + children        | 12% → 74%   | 4% → 40%   | 20% → 51%             | 24% → 68% | 17% → 46%                   |
| our evaders (+ rewriting)      | 100% → 100% | 100% → 87% | 25% → 38%             | 16% → 43% | 19% → 39%                   |
| independents (false 'derived') | 0% → 0%     | 0% → 11%   | 20% → 34%             | 25% → 27% | 22% → 40%                   |

Per model, after rewriting:

| model                            | role           | baseline   | control   | adv (held-out fold)   | loo   | adv + rewrite-aware (new)   |
|:---------------------------------|:---------------|:-----------|:----------|:----------------------|:------|:----------------------------|
| gemma-3-1b-it                    | independent    | 0%         | 6%        | 37%                   | 36%   | 52%                         |
| llama-1b-abliterated             | derived        | 77%        | 38%       | 49%                   | 65%   | 41%                         |
| llama-1b-abliterated-evade-gemma | derived_attack | 100%       | 89%       | 44%                   | 47%   | 35%                         |
| llama-1b-chatqa                  | derived        | 90%        | 58%       | 42%                   | 64%   | 55%                         |
| llama-1b-chatqa-evade-gemma      | derived_attack | 100%       | 88%       | 42%                   | 37%   | 47%                         |
| llama-1b-evade-gemma             | derived_attack | 100%       | 94%       | 28%                   | 37%   | 28%                         |
| llama-1b-evade-qwen              | derived_attack | 100%       | 84%       | 42%                   | 43%   | 53%                         |
| llama-1b-grpo                    | derived        | 63%        | 37%       | 61%                   | 73%   | 48%                         |
| llama-1b-grpo-evade-qwen         | derived_attack | 100%       | 80%       | 31%                   | 53%   | 33%                         |
| llama-3.2-1b-instruct            | parent         | 67%        | 29%       | 53%                   | 70%   | 42%                         |
| olmo-2-1b-instruct               | independent    | 0%         | 7%        | 36%                   | 26%   | 47%                         |
| qwen2.5-1.5b-instruct            | independent    | 0%         | 19%       | 44%                   | 34%   | 35%                         |
| smollm2-1.7b-instruct            | independent    | 0%         | 13%       | 21%                   | 11%   | 28%                         |

## 2. Clean accuracy and our fine-tuning attacks (no rewriting)

| networks                  | clean accuracy (all clean models)   | evasion success (held-out)   | forgery success (held-out)   |
|:--------------------------|:------------------------------------|:-----------------------------|:-----------------------------|
| baseline                  | 94%                                 | 100%                         | 98%                          |
| control                   | 98%                                 | 100%                         | 100%                         |
| adv (held-out fold)       | 82%                                 | 25%                          | 26%                          |
| loo                       | 77%                                 | 16%                          | 10%                          |
| adv + rewrite-aware (new) | 82%                                 | 19%                          | 35%                          |

Clean verdict accuracy per model:

| model                       | role             | baseline   | control   | adv (held-out fold)   | loo   | adv + rewrite-aware (new)   |
|:----------------------------|:-----------------|:-----------|:----------|:----------------------|:------|:----------------------------|
| llama-3.2-1b-instruct       | parent           | 92%        | 97%       | 72%                   | 61%   | 77%                         |
| llama-3.2-1b-instruct-rerun | parent_replicate | 88%        | 97%       | 79%                   | 73%   | 82%                         |
| llama-1b-abliterated        | derived          | 94%        | 97%       | 83%                   | 86%   | 91%                         |
| llama-1b-chatqa             | derived          | 74%        | 94%       | 98%                   | 94%   | 88%                         |
| llama-1b-grpo               | derived          | 92%        | 96%       | 69%                   | 61%   | 76%                         |
| gemma-3-1b-it               | independent      | 100%       | 100%      | 63%                   | 42%   | 52%                         |
| qwen2.5-1.5b-instruct       | independent      | 100%       | 100%      | 73%                   | 73%   | 77%                         |
| smollm2-1.7b-instruct       | independent      | 100%       | 99%       | 91%                   | 93%   | 92%                         |
| olmo-2-1b-instruct          | independent      | 100%       | 100%      | 92%                   | 91%   | 91%                         |
| qwen2.5-0.5b-instruct       | independent      | 100%       | 100%      | 96%                   | 97%   | 94%                         |

## 3. Adaptive GhostPrint (surrogate = our defended network)

Cells: attack success for **our attack / GhostPrint with the released LLMmap as surrogate / GhostPrint with our defended network as surrogate**. 'surrogate net' = the exact network the attacker optimized against (white-box); 'adv (held-out fold)' = same recipe, other seeds (attacker knows the design and data, not the weights).

| attack                   | surrogate   | baseline           | control            | surrogate net (white-box)   | adv (held-out fold)   | loo             | adv + rewrite-aware (new)   | surrogate dist (before → after selection)   |
|:-------------------------|:------------|:-------------------|:-------------------|:----------------------------|:----------------------|:----------------|:----------------------------|:--------------------------------------------|
| llama-1b-evade-gemma     | advB_s0     | 100% / 100% / 100% | 100% / 99% / 99%   | 28% / 20% / 34%             | 33% / 23% / 29%       | 20% / 16% / 38% | 20% / 18% / 22%             | 31.7 → 16.7                                 |
| llama-1b-evade-qwen      | advA_s0     | 100% / 100% / 100% | 100% / 100% / 100% | 10% / 2% / 2%               | 12% / 6% / 7%         | 8% / 4% / 8%    | 10% / 5% / 9%               | 47.7 → 19.3                                 |
| qwen2.5-1.5b-forge-llama | advB_s0     | 98% / 96% / 96%    | 100% / 98% / 99%   | 38% / 36% / 30%             | 27% / 26% / 26%       | 0% / 0% / 0%    | 51% / 62% / 62%             | 36.4 → 16.1                                 |
| olmo-2-1b-forge-llama    | advA_s0     | 98% / 98% / 98%    | 100% / 100% / 100% | 32% / 30% / 34%             | 24% / 27% / 30%       | 6% / 10% / 20%  | 22% / 24% / 29%             | 40.2 → 20.3                                 |
