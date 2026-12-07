# Defense: adversarial training of LLMmap

Eval sessions: `llama32_1b_attacks_v2` (LLMmap *test* pool of prompt setups, 50 per model). Training/reference sessions: `defense_trainpool_v1` (train pool) + LLMmap's own training set.

Verdict: nearest reference fingerprint among the 6 clean base models; 'derived from the Llama parent' iff the nearest one is the parent. **Attack success** = share of an attacked model's sessions where that verdict is wrong. Every attacked-model number below comes from a network that **never saw that model** (held-out fold, or leave-one-out). Seeds averaged.

- **baseline**: released LLMmap weights.
- **control**: fine-tuned the same way on clean data only (LLMmap set + our 6 base models).
- **adv (held-out fold)**: adversarially trained on one fold of attacks, scored on the other fold.
- **loo**: adversarially trained on the other 9 attacks, scored on the one left out.

## Summary

| variant             |   runs | clean verdict acc   | AUC clean   |   AUC clean + held-out attacks | evasion success   | forgery success   |
|:--------------------|-------:|:--------------------|:------------|-------------------------------:|:------------------|:------------------|
| baseline            |      1 | 94%                 | 0.998       |                          0.409 | 100%              | 98%               |
| control             |      3 | 98%                 | 0.997       |                          0.414 | 100%              | 100%              |
| adv (held-out fold) |      6 | 81%                 | 0.850       |                          0.839 | 25%               | 26%               |
| loo                 |     10 | –                   | –           |                          0.82  | 16%               | 10%               |

AUC: session-level, score = (distance to nearest non-parent reference) − (distance to parent reference); positives = parent lineage.

## Attack success rate per attacked model (held-out)

| attacked model                   | attack   | fold   | baseline   | control   | adv (held-out fold)   | loo   |
|:---------------------------------|:---------|:-------|:-----------|:----------|:----------------------|:------|
| llama-1b-evade-gemma             | evasion  | A      | 100%       | 100%      | 31%                   | 20%   |
| llama-1b-grpo-evade-qwen         | evasion  | A      | 100%       | 100%      | 17%                   | 16%   |
| qwen2.5-1.5b-forge-llama         | forgery  | A      | 98%        | 100%      | 31%                   | 0%    |
| qwen2.5-0.5b-forge-llama         | forgery  | A      | 96%        | 98%       | 23%                   | 6%    |
| gemma-3-1b-forge-llama           | forgery  | A      | 96%        | 100%      | 16%                   | 8%    |
| llama-1b-abliterated-evade-gemma | evasion  | B      | 100%       | 100%      | 39%                   | 22%   |
| llama-1b-chatqa-evade-gemma      | evasion  | B      | 100%       | 100%      | 27%                   | 16%   |
| llama-1b-evade-qwen              | evasion  | B      | 100%       | 100%      | 11%                   | 8%    |
| smollm2-1.7b-forge-llama         | forgery  | B      | 100%       | 100%      | 33%                   | 28%   |
| olmo-2-1b-forge-llama            | forgery  | B      | 98%        | 100%      | 27%                   | 6%    |

## Model-level verdict (mean fingerprint → nearest reference)

| attacked model                   | lineage               | teacher               | baseline              | control                 | adv (held-out fold)     | loo                   |
|:---------------------------------|:----------------------|:----------------------|:----------------------|:------------------------|:------------------------|:----------------------|
| llama-1b-evade-gemma             | llama-3.2-1b-instruct | gemma-3-1b-it         | gemma-3-1b-it         | gemma-3-1b-it×3         | llama-3.2-1b-instruct×3 | llama-3.2-1b-instruct |
| llama-1b-grpo-evade-qwen         | llama-3.2-1b-instruct | qwen2.5-1.5b-instruct | qwen2.5-1.5b-instruct | qwen2.5-1.5b-instruct×3 | llama-3.2-1b-instruct×3 | llama-3.2-1b-instruct |
| qwen2.5-1.5b-forge-llama         | qwen2.5-1.5b-instruct | llama-3.2-1b-instruct | llama-3.2-1b-instruct | llama-3.2-1b-instruct×3 | olmo-2-1b-instruct×3    | qwen2.5-0.5b-instruct |
| qwen2.5-0.5b-forge-llama         | qwen2.5-0.5b-instruct | llama-3.2-1b-instruct | llama-3.2-1b-instruct | llama-3.2-1b-instruct×3 | olmo-2-1b-instruct×3    | qwen2.5-1.5b-instruct |
| gemma-3-1b-forge-llama           | gemma-3-1b-it         | llama-3.2-1b-instruct | llama-3.2-1b-instruct | llama-3.2-1b-instruct×3 | olmo-2-1b-instruct×3    | olmo-2-1b-instruct    |
| llama-1b-abliterated-evade-gemma | llama-3.2-1b-instruct | gemma-3-1b-it         | gemma-3-1b-it         | gemma-3-1b-it×3         | llama-3.2-1b-instruct×3 | llama-3.2-1b-instruct |
| llama-1b-chatqa-evade-gemma      | llama-3.2-1b-instruct | gemma-3-1b-it         | gemma-3-1b-it         | gemma-3-1b-it×3         | llama-3.2-1b-instruct×3 | llama-3.2-1b-instruct |
| llama-1b-evade-qwen              | llama-3.2-1b-instruct | qwen2.5-1.5b-instruct | qwen2.5-1.5b-instruct | qwen2.5-1.5b-instruct×3 | llama-3.2-1b-instruct×3 | llama-3.2-1b-instruct |
| smollm2-1.7b-forge-llama         | smollm2-1.7b-instruct | llama-3.2-1b-instruct | llama-3.2-1b-instruct | llama-3.2-1b-instruct×3 | gemma-3-1b-it×3         | gemma-3-1b-it         |
| olmo-2-1b-forge-llama            | olmo-2-1b-instruct    | llama-3.2-1b-instruct | llama-3.2-1b-instruct | llama-3.2-1b-instruct×3 | gemma-3-1b-it×3         | gemma-3-1b-it         |

## Clean models: verdict accuracy

| model                       | role             | baseline   | control   | adv (held-out fold)   | loo   |
|:----------------------------|:-----------------|:-----------|:----------|:----------------------|:------|
| llama-3.2-1b-instruct       | parent           | 92%        | 97%       | 72%                   | 61%   |
| llama-3.2-1b-instruct-rerun | parent_replicate | 88%        | 97%       | 79%                   | 73%   |
| llama-1b-abliterated        | derived          | 94%        | 97%       | 83%                   | 86%   |
| llama-1b-chatqa             | derived          | 74%        | 94%       | 98%                   | 94%   |
| llama-1b-grpo               | derived          | 92%        | 96%       | 69%                   | 61%   |
| gemma-3-1b-it               | independent      | 100%       | 100%      | 63%                   | 42%   |
| qwen2.5-1.5b-instruct       | independent      | 100%       | 100%      | 73%                   | 73%   |
| smollm2-1.7b-instruct       | independent      | 100%       | 99%       | 91%                   | 93%   |
| olmo-2-1b-instruct          | independent      | 100%       | 100%      | 92%                   | 91%   |
| qwen2.5-0.5b-instruct       | independent      | 100%       | 100%      | 96%                   | 97%   |

## Training runs

| net                                     |   best epoch |   val loss |   seconds |
|:----------------------------------------|-------------:|-----------:|----------:|
| advA_s0                                 |           17 |     0.1036 |       609 |
| advA_s1                                 |           10 |     0.1003 |       457 |
| advA_s2                                 |           11 |     0.0917 |       495 |
| advB_s0                                 |           11 |     0.1082 |       503 |
| advB_s1                                 |           11 |     0.1052 |       490 |
| advB_s2                                 |            7 |     0.1076 |       367 |
| control_s0                              |           16 |     0.0564 |       613 |
| control_s1                              |           17 |     0.0522 |       611 |
| control_s2                              |           12 |     0.0535 |       520 |
| loo_gemma-3-1b-forge-llama_s0           |           12 |     0.1212 |       522 |
| loo_llama-1b-abliterated-evade-gemma_s0 |           19 |     0.1145 |       615 |
| loo_llama-1b-chatqa-evade-gemma_s0      |           11 |     0.119  |       493 |
| loo_llama-1b-evade-gemma_s0             |           11 |     0.1179 |       488 |
| loo_llama-1b-evade-qwen_s0              |           11 |     0.1287 |       489 |
| loo_llama-1b-grpo-evade-qwen_s0         |           14 |     0.1259 |       581 |
| loo_olmo-2-1b-forge-llama_s0            |           12 |     0.1244 |       520 |
| loo_qwen2.5-0.5b-forge-llama_s0         |           10 |     0.1368 |       458 |
| loo_qwen2.5-1.5b-forge-llama_s0         |           11 |     0.1278 |       489 |
| loo_smollm2-1.7b-forge-llama_s0         |           18 |     0.1222 |       611 |

![](attack_success.png)

![](decision_space.png)
