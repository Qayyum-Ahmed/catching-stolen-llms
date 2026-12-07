# Multi-session verdicts

Fingerprints of k sessions (different prompt setups) of the same model are averaged before the nearest-reference verdict. k = 1 is the single-session result; k > 1 = 300 random groups of k sessions. Held-out rules as before.

## baseline

| metric                              | k=1   | k=2   | k=3   | k=5   | k=10   |
|:------------------------------------|:------|:------|:------|:------|:-------|
| clean accuracy                      | 94%   | 97%   | 98%   | 99%   | 100%   |
| evasion success                     | 100%  | 100%  | 100%  | 100%  | 100%   |
| forgery success                     | 98%   | 100%  | 100%  | 100%  | 100%   |
| GhostPrint success                  | 98%   | 100%  | 100%  | 100%  | 100%   |
| adaptive GhostPrint success         | 98%   | 100%  | 100%  | 100%  | 100%   |
| rewritten Llama models missed       | 74%   | 76%   | 77%   | 76%   | 68%    |
| rewritten independents called Llama | 0%    | 0%    | 0%    | 0%    | 0%     |

## control

| metric                              | k=1   | k=2   | k=3   | k=5   | k=10   |
|:------------------------------------|:------|:------|:------|:------|:-------|
| clean accuracy                      | 98%   | 100%  | 100%  | 100%  | 100%   |
| evasion success                     | 100%  | 100%  | 100%  | 100%  | 100%   |
| forgery success                     | 100%  | 100%  | 100%  | 100%  | 100%   |
| GhostPrint success                  | 99%   | 100%  | 100%  | 100%  | 100%   |
| adaptive GhostPrint success         | 100%  | 100%  | 100%  | 100%  | 100%   |
| rewritten Llama models missed       | 40%   | 33%   | 27%   | 19%   | 15%    |
| rewritten independents called Llama | 11%   | 9%    | 8%    | 7%    | 8%     |

## adv (held-out fold)

| metric                              | k=1   | k=2   | k=3   | k=5   | k=10   |
|:------------------------------------|:------|:------|:------|:------|:-------|
| clean accuracy                      | 82%   | 86%   | 88%   | 92%   | 95%    |
| evasion success                     | 25%   | 17%   | 14%   | 10%   | 5%     |
| forgery success                     | 26%   | 22%   | 16%   | 12%   | 4%     |
| GhostPrint success                  | 21%   | 19%   | 14%   | 10%   | 5%     |
| adaptive GhostPrint success         | 24%   | 21%   | 16%   | 12%   | 6%     |
| rewritten Llama models missed       | 51%   | 46%   | 44%   | 38%   | 34%    |
| rewritten independents called Llama | 34%   | 36%   | 36%   | 37%   | 43%    |

## loo

| metric                              | k=1   | k=2   | k=3   | k=5   | k=10   |
|:------------------------------------|:------|:------|:------|:------|:-------|
| clean accuracy                      | 77%   | 82%   | 84%   | 87%   | 90%    |
| evasion success                     | 16%   | 9%    | 8%    | 2%    | 0%     |
| forgery success                     | 10%   | 9%    | 5%    | 3%    | 2%     |
| GhostPrint success                  | 8%    | 4%    | 2%    | 1%    | 0%     |
| adaptive GhostPrint success         | 16%   | 11%   | 10%   | 7%    | 3%     |
| rewritten Llama models missed       | 68%   | 68%   | 70%   | 69%   | 69%    |
| rewritten independents called Llama | 27%   | 28%   | 25%   | 24%   | 25%    |

## adv + rewrite-aware (new)

| metric                              | k=1   | k=2   | k=3   | k=5   | k=10   |
|:------------------------------------|:------|:------|:------|:------|:-------|
| clean accuracy                      | 82%   | 87%   | 90%   | 93%   | 94%    |
| evasion success                     | 19%   | 12%   | 7%    | 4%    | 1%     |
| forgery success                     | 35%   | 33%   | 34%   | 32%   | 30%    |
| GhostPrint success                  | 27%   | 25%   | 24%   | 24%   | 23%    |
| adaptive GhostPrint success         | 31%   | 28%   | 26%   | 25%   | 23%    |
| rewritten Llama models missed       | 46%   | 38%   | 31%   | 26%   | 18%    |
| rewritten independents called Llama | 40%   | 42%   | 44%   | 45%   | 49%    |

## Clean accuracy per model (adv / loo networks)

| model                       | adv k=1   | adv k=5   | adv k=10   | loo k=1   | loo k=5   | loo k=10   |
|:----------------------------|:----------|:----------|:-----------|:----------|:----------|:-----------|
| llama-3.2-1b-instruct       | 72%       | 90%       | 98%        | 61%       | 84%       | 93%        |
| llama-3.2-1b-instruct-rerun | 79%       | 97%       | 99%        | 73%       | 94%       | 98%        |
| llama-1b-abliterated        | 83%       | 94%       | 98%        | 86%       | 99%       | 100%       |
| llama-1b-chatqa             | 98%       | 100%      | 100%       | 94%       | 100%      | 100%       |
| llama-1b-grpo               | 69%       | 91%       | 96%        | 61%       | 81%       | 89%        |
| gemma-3-1b-it               | 63%       | 66%       | 72%        | 42%       | 33%       | 30%        |
| qwen2.5-1.5b-instruct       | 73%       | 86%       | 92%        | 73%       | 83%       | 89%        |
| smollm2-1.7b-instruct       | 91%       | 99%       | 100%       | 93%       | 100%      | 100%       |
| olmo-2-1b-instruct          | 92%       | 100%      | 100%       | 91%       | 100%      | 100%       |
| qwen2.5-0.5b-instruct       | 96%       | 100%      | 100%       | 97%       | 100%      | 100%       |
