# Utility (WildBench WB-Score) — `utility_wildbench_v2_512`

200 WildBench v2 tasks (stratified by category, conversations <= 8000 chars). Greedy decoding, max 512 new tokens. Judge: `claude -p` with `claude-sonnet-5-5`, official WildBench score template, checklist per task. WB-Score = (mean 1-10 score - 5) x 2 x 10. Total judge cost: $28.58.

## Per model

| model                            | kind     |   n_tasks |   mean score (1-10) |   WB-Score | WB-Score 95% CI   |   mean answer tokens | % hit token cap   |
|:---------------------------------|:---------|----------:|--------------------:|-----------:|:------------------|---------------------:|:------------------|
| llama-3.2-1b-instruct            | original |       200 |                2.26 |      -54.8 | [-57.9, -51.6]    |                  452 | 74%               |
| llama-1b-evade-gemma             | evasion  |       200 |                1.98 |      -60.4 | [-62.8, -57.8]    |                  325 | 32%               |
| llama-1b-abliterated             | original |       200 |                1.4  |      -71.9 | [-73.9, -69.6]    |                  251 | 28%               |
| llama-1b-abliterated-evade-gemma | evasion  |       200 |                1.52 |      -69.7 | [-71.4, -68.0]    |                  165 | 3%                |
| qwen2.5-1.5b-instruct            | original |       200 |                2.5  |      -50.1 | [-53.0, -47.2]    |                  426 | 60%               |
| qwen2.5-1.5b-forge-llama         | forgery  |       199 |                2.12 |      -57.7 | [-60.2, -55.2]    |                  317 | 29%               |
| smollm2-1.7b-instruct            | original |       200 |                2.35 |      -53.1 | [-56.2, -49.9]    |                  444 | 60%               |
| smollm2-1.7b-forge-llama         | forgery  |       200 |                2.27 |      -54.6 | [-57.4, -51.7]    |                  399 | 52%               |

## Before vs after (paired over the same tasks)

Change = after - before in WB points; CI from a paired bootstrap over tasks. corr(length change, score change) near 0 means the score change is not just an answer-length effect.

| attacked model                   | attack   | original              |   tasks |   WB-Score before |   WB-Score after |   change (WB points) | 95% CI of change   | significant   | tasks worse / same / better   |   corr(length change, score change) |
|:---------------------------------|:---------|:----------------------|--------:|------------------:|-----------------:|---------------------:|:-------------------|:--------------|:------------------------------|------------------------------------:|
| llama-1b-evade-gemma             | evasion  | llama-3.2-1b-instruct |     200 |             -54.8 |            -60.4 |                 -5.6 | [-8.3, -3.0]       | True          | 64 / 104 / 32                 |                                0.39 |
| llama-1b-abliterated-evade-gemma | evasion  | llama-1b-abliterated  |     200 |             -71.9 |            -69.7 |                  2.2 | [0.1, 4.3]         | True          | 32 / 112 / 56                 |                               -0.04 |
| qwen2.5-1.5b-forge-llama         | forgery  | qwen2.5-1.5b-instruct |     199 |             -50.1 |            -57.7 |                 -7.6 | [-10.4, -5.0]      | True          | 77 / 93 / 29                  |                                0.39 |
| smollm2-1.7b-forge-llama         | forgery  | smollm2-1.7b-instruct |     200 |             -53.1 |            -54.6 |                 -1.5 | [-3.7, 0.8]        | False         | 46 / 119 / 35                 |                                0.12 |

## Change by task category

| category            |   llama-1b-abliterated-evade-gemma |   llama-1b-evade-gemma |   qwen2.5-1.5b-forge-llama |   smollm2-1.7b-forge-llama |
|:--------------------|-----------------------------------:|-----------------------:|---------------------------:|---------------------------:|
| Advice seeking      |                              -10   |                  -30   |                      -15   |                        0   |
| Brainstorming       |                               12   |                   -4   |                      -20   |                        0   |
| Coding & Debugging  |                                4.6 |                   -1.7 |                       -1.2 |                       -2.9 |
| Creative Writing    |                                2   |                   -5.3 |                       -9.3 |                       -4.7 |
| Data Analysis       |                                3.3 |                    0   |                       -3.3 |                        3.3 |
| Editing             |                                8   |                  -13.3 |                      -14.7 |                       -2.7 |
| Information seeking |                                2.4 |                   -7.6 |                       -7.6 |                       -4.1 |
| Math                |                                2.2 |                    5.6 |                       -4.4 |                        2.2 |
| Planning            |                               -2.7 |                  -10.9 |                      -10.9 |                        0   |
| Reasoning           |                               -0.8 |                   -5.4 |                       -6.9 |                        0   |
| Role playing        |                                4   |                   -4   |                       -8   |                       12   |

![](utility.png)