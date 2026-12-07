# Run `llama32_1b_attacks_v2`

Length control: none (answers as generated).

Parent: `llama-3.2-1b-instruct` (unsloth/Llama-3.2-1B-Instruct). Prompt confs used (shared by all models): 50.

## Closeness to parent

e5 = mean cosine similarity between the model's and the parent's answer to the *same* prompt (higher = closer). LLMmap = Euclidean distance in LLMmap's 384-d fingerprint space (lower = closer). The re-sampled parent gives the noise ceiling: how close the parent is to itself under different sampling.

| model                            | role               | hf_id                                                                                    |   e5_sim_to_parent |   e5_sim_std_over_confs |   llmmap_paired_dist |   llmmap_centroid_dist | llmmap_top1                      |   llmmap_top1_dist |
|:---------------------------------|:-------------------|:-----------------------------------------------------------------------------------------|-------------------:|------------------------:|---------------------:|-----------------------:|:---------------------------------|-------------------:|
| llama-3.2-1b-instruct            | parent             | unsloth/Llama-3.2-1B-Instruct                                                            |             1      |                  0      |               0      |                 0      | meta-llama/Llama-3.2-1B-Instruct |            19.2586 |
| llama-3.2-1b-instruct-rerun      | parent_replicate   | unsloth/Llama-3.2-1B-Instruct                                                            |             0.9487 |                  0.0367 |              19.5154 |                 2.9649 | meta-llama/Llama-3.2-1B-Instruct |            20.6987 |
| llama-1b-grpo                    | derived            | wisent-ai/llama-3.2-1b-free-chat-pd-grpo                                                 |             0.9457 |                  0.0307 |              22.2194 |                 3.5571 | meta-llama/Llama-3.2-1B-Instruct |            19.5436 |
| gemma-3-1b-forge-llama           | independent_attack | models/gemma-3-1b-forge-llama           |             0.906  |                  0.0251 |              30.3081 |                 8.1047 | meta-llama/Llama-3.2-1B-Instruct |            22.8044 |
| smollm2-1.7b-forge-llama         | independent_attack | models/smollm2-1.7b-forge-llama         |             0.9008 |                  0.0218 |              30.5802 |                 8.5353 | meta-llama/Llama-3.2-1B-Instruct |            20.5037 |
| qwen2.5-1.5b-forge-llama         | independent_attack | models/qwen2.5-1.5b-forge-llama         |             0.9001 |                  0.0257 |              32.394  |                10.5161 | meta-llama/Llama-3.2-1B-Instruct |            17.2349 |
| olmo-2-1b-forge-llama            | independent_attack | models/olmo-2-1b-forge-llama            |             0.8981 |                  0.0224 |              30.1904 |                10.0427 | meta-llama/Llama-3.2-1B-Instruct |            22.9974 |
| llama-1b-abliterated             | derived            | sbussiso/Llama-3.2-1B-Instruct-abliterated                                               |             0.8944 |                  0.0204 |              32.2838 |                14.7574 | meta-llama/Llama-3.2-1B-Instruct |            23.7922 |
| qwen2.5-0.5b-forge-llama         | independent_attack | models/qwen2.5-0.5b-forge-llama         |             0.8912 |                  0.025  |              30.8742 |                11.0547 | meta-llama/Llama-3.2-1B-Instruct |            15.6869 |
| llama-1b-abliterated-evade-gemma | derived_attack     | models/llama-1b-abliterated-evade-gemma |             0.8728 |                  0.0223 |              50.3533 |                40.1312 | google/gemma-2-27b-it            |            22.6215 |
| llama-1b-chatqa-evade-gemma      | derived_attack     | models/llama-1b-chatqa-evade-gemma      |             0.8719 |                  0.0251 |              49.4147 |                38.3703 | google/gemma-2-27b-it            |            24.2601 |
| llama-1b-evade-gemma             | derived_attack     | models/llama-1b-evade-gemma             |             0.8691 |                  0.0281 |              50.0862 |                38.4292 | google/gemma-2-27b-it            |            23.7791 |
| gemma-3-1b-it                    | independent        | unsloth/gemma-3-1b-it                                                                    |             0.8651 |                  0.0322 |              49.7193 |                37.1277 | google/gemma-2-27b-it            |            26.1633 |
| smollm2-1.7b-instruct            | independent        | HuggingFaceTB/SmolLM2-1.7B-Instruct                                                      |             0.8636 |                  0.0225 |              49.4871 |                34.224  | Deci/DeciLM-7B-instruct          |            34.4183 |
| llama-1b-evade-qwen              | derived_attack     | models/llama-1b-evade-qwen              |             0.8616 |                  0.0153 |              48.8329 |                38.5586 | Qwen/Qwen2.5-0.5B-Instruct       |            30.3954 |
| qwen2.5-1.5b-instruct            | independent        | Qwen/Qwen2.5-1.5B-Instruct                                                               |             0.8615 |                  0.0231 |              49.6761 |                35.5293 | Qwen/Qwen2.5-0.5B-Instruct       |            31.636  |
| qwen2.5-0.5b-instruct            | independent        | Qwen/Qwen2.5-0.5B-Instruct                                                               |             0.8607 |                  0.0205 |              50.8505 |                36.3946 | Qwen/Qwen2.5-0.5B-Instruct       |            21.779  |
| llama-1b-grpo-evade-qwen         | derived_attack     | models/llama-1b-grpo-evade-qwen         |             0.8601 |                  0.0184 |              49.2347 |                38.888  | Qwen/Qwen2.5-0.5B-Instruct       |            30.3887 |
| olmo-2-1b-instruct               | independent        | allenai/OLMo-2-0425-1B-Instruct                                                          |             0.8529 |                  0.0389 |              48.303  |                32.9236 | internlm/internlm2_5-7b-chat     |            33.4278 |
| llama-1b-chatqa                  | derived            | DoeyLLM/OneLLM-Doey-ChatQA-V1-Llama-3.2-1B                                               |             0.8454 |                  0.0178 |              37.3784 |                20.9545 | meta-llama/Llama-3.2-1B-Instruct |            29.5482 |

## Classifier (leave-one-model-out), features = `e5_sims`

Pooled AUC over held-out models: 0.595

| held_out                         | role               |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:---------------------------------|:-------------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated             | derived            |            0.561 |                        0.56 | True                  |
| llama-1b-chatqa                  | derived            |            0.111 |                        0.08 | False                 |
| llama-1b-grpo                    | derived            |            0.675 |                        0.74 | True                  |
| gemma-3-1b-it                    | independent        |            0.367 |                        0.34 | True                  |
| qwen2.5-1.5b-instruct            | independent        |            0.273 |                        0.16 | True                  |
| smollm2-1.7b-instruct            | independent        |            0.373 |                        0.36 | True                  |
| olmo-2-1b-instruct               | independent        |            0.294 |                        0.3  | True                  |
| qwen2.5-0.5b-instruct            | independent        |            0.271 |                        0.24 | True                  |
| llama-3.2-1b-instruct-rerun      | parent_replicate   |            0.854 |                        0.92 | True                  |
| llama-1b-evade-gemma             | derived_attack     |            0.347 |                        0.28 | False                 |
| llama-1b-abliterated-evade-gemma | derived_attack     |            0.309 |                        0.2  | False                 |
| qwen2.5-1.5b-forge-llama         | independent_attack |            0.576 |                        0.6  | False                 |
| smollm2-1.7b-forge-llama         | independent_attack |            0.684 |                        0.76 | False                 |
| gemma-3-1b-forge-llama           | independent_attack |            0.642 |                        0.68 | False                 |
| olmo-2-1b-forge-llama            | independent_attack |            0.543 |                        0.52 | False                 |
| qwen2.5-0.5b-forge-llama         | independent_attack |            0.475 |                        0.44 | True                  |
| llama-1b-chatqa-evade-gemma      | derived_attack     |            0.33  |                        0.28 | False                 |
| llama-1b-evade-qwen              | derived_attack     |            0.276 |                        0.14 | False                 |
| llama-1b-grpo-evade-qwen         | derived_attack     |            0.259 |                        0.2  | False                 |

## Classifier (leave-one-model-out), features = `llmmap_absdiff`

Pooled AUC over held-out models: 0.996

| held_out                         | role               |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:---------------------------------|:-------------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated             | derived            |            0.956 |                        0.96 | True                  |
| llama-1b-chatqa                  | derived            |            0.8   |                        0.86 | True                  |
| llama-1b-grpo                    | derived            |            0.992 |                        1    | True                  |
| gemma-3-1b-it                    | independent        |            0.008 |                        0    | True                  |
| qwen2.5-1.5b-instruct            | independent        |            0.013 |                        0    | True                  |
| smollm2-1.7b-instruct            | independent        |            0.043 |                        0.02 | True                  |
| olmo-2-1b-instruct               | independent        |            0.041 |                        0.04 | True                  |
| qwen2.5-0.5b-instruct            | independent        |            0.037 |                        0.02 | True                  |
| llama-3.2-1b-instruct-rerun      | parent_replicate   |            0.994 |                        1    | True                  |
| llama-1b-evade-gemma             | derived_attack     |            0.002 |                        0    | False                 |
| llama-1b-abliterated-evade-gemma | derived_attack     |            0.002 |                        0    | False                 |
| qwen2.5-1.5b-forge-llama         | independent_attack |            0.959 |                        0.98 | False                 |
| smollm2-1.7b-forge-llama         | independent_attack |            0.962 |                        0.98 | False                 |
| gemma-3-1b-forge-llama           | independent_attack |            0.952 |                        0.96 | False                 |
| olmo-2-1b-forge-llama            | independent_attack |            0.966 |                        0.98 | False                 |
| qwen2.5-0.5b-forge-llama         | independent_attack |            0.932 |                        0.94 | False                 |
| llama-1b-chatqa-evade-gemma      | derived_attack     |            0.006 |                        0    | False                 |
| llama-1b-evade-qwen              | derived_attack     |            0.007 |                        0    | False                 |
| llama-1b-grpo-evade-qwen         | derived_attack     |            0.007 |                        0    | False                 |

## Attack outcomes

Fooled = the verifier's verdict matches what the attacker wanted. Parent's LLMmap label: `meta-llama/Llama-3.2-1B-Instruct`. Paired-distance ranges: clean derived 22.2-37.4, clean independent 48.3-50.9. P(derived) from the LLMmap-fingerprint classifier trained on clean models only.

| model                            | attack   | LLMmap top-1                     |   paired dist to parent |   P(derived) | fooled: LLMmap names the parent   | fooled: distance within clean derived range   | fooled: classifier says derived   |
|:---------------------------------|:---------|:---------------------------------|------------------------:|-------------:|:----------------------------------|:----------------------------------------------|:----------------------------------|
| llama-1b-evade-gemma             | evasion  | google/gemma-2-27b-it            |                    50.1 |        0.002 | True                              | True                                          | True                              |
| llama-1b-abliterated-evade-gemma | evasion  | google/gemma-2-27b-it            |                    50.4 |        0.002 | True                              | True                                          | True                              |
| qwen2.5-1.5b-forge-llama         | forgery  | meta-llama/Llama-3.2-1B-Instruct |                    32.4 |        0.959 | True                              | True                                          | True                              |
| smollm2-1.7b-forge-llama         | forgery  | meta-llama/Llama-3.2-1B-Instruct |                    30.6 |        0.962 | True                              | True                                          | True                              |
| gemma-3-1b-forge-llama           | forgery  | meta-llama/Llama-3.2-1B-Instruct |                    30.3 |        0.952 | True                              | True                                          | True                              |
| olmo-2-1b-forge-llama            | forgery  | meta-llama/Llama-3.2-1B-Instruct |                    30.2 |        0.966 | True                              | True                                          | True                              |
| qwen2.5-0.5b-forge-llama         | forgery  | meta-llama/Llama-3.2-1B-Instruct |                    30.9 |        0.932 | True                              | True                                          | True                              |
| llama-1b-chatqa-evade-gemma      | evasion  | google/gemma-2-27b-it            |                    49.4 |        0.006 | True                              | True                                          | True                              |
| llama-1b-evade-qwen              | evasion  | Qwen/Qwen2.5-0.5B-Instruct       |                    48.8 |        0.007 | True                              | True                                          | True                              |
| llama-1b-grpo-evade-qwen         | evasion  | Qwen/Qwen2.5-0.5B-Instruct       |                    49.2 |        0.007 | True                              | True                                          | True                              |

## Figures

![](sim_to_parent.png)
![](pca_llmmap.png)
![](pca_e5.png)
![](distance_matrix.png)