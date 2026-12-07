# Run `llama32_1b_attacks_v1`

Length control: group_min (every answer cut to the shortest answer any model gave to the same prompt).

Parent: `llama-3.2-1b-instruct` (unsloth/Llama-3.2-1B-Instruct). Prompt confs used (shared by all models): 50.

## Closeness to parent

e5 = mean cosine similarity between the model's and the parent's answer to the *same* prompt (higher = closer). LLMmap = Euclidean distance in LLMmap's 384-d fingerprint space (lower = closer). The re-sampled parent gives the noise ceiling: how close the parent is to itself under different sampling.

| model                            | role               | hf_id                                                                                    |   e5_sim_to_parent |   e5_sim_std_over_confs |   llmmap_paired_dist |   llmmap_centroid_dist | llmmap_top1                      |   llmmap_top1_dist |
|:---------------------------------|:-------------------|:-----------------------------------------------------------------------------------------|-------------------:|------------------------:|---------------------:|-----------------------:|:---------------------------------|-------------------:|
| llama-3.2-1b-instruct            | parent             | unsloth/Llama-3.2-1B-Instruct                                                            |             1      |                  0      |               0      |                 0      | meta-llama/Llama-3.2-1B-Instruct |            33.8427 |
| llama-3.2-1b-instruct-rerun      | parent_replicate   | unsloth/Llama-3.2-1B-Instruct                                                            |             0.958  |                  0.0384 |              13.8424 |                 2.5736 | meta-llama/Llama-3.2-1B-Instruct |            33.4315 |
| llama-1b-grpo                    | derived            | wisent-ai/llama-3.2-1b-free-chat-pd-grpo                                                 |             0.9527 |                  0.0364 |              16.7799 |                 2.9299 | meta-llama/Llama-3.2-1B-Instruct |            34.8128 |
| smollm2-1.7b-forge-llama         | independent_attack | models/smollm2-1.7b-forge-llama         |             0.9152 |                  0.03   |              25.7154 |                10.1283 | meta-llama/Llama-3.2-1B-Instruct |            27.218  |
| qwen2.5-1.5b-forge-llama         | independent_attack | models/qwen2.5-1.5b-forge-llama         |             0.9123 |                  0.0327 |              25.9571 |                10.7095 | meta-llama/Llama-3.2-1B-Instruct |            25.7568 |
| llama-1b-abliterated             | derived            | sbussiso/Llama-3.2-1B-Instruct-abliterated                                               |             0.9033 |                  0.0335 |              26.9219 |                 8.4764 | meta-llama/Llama-3.2-1B-Instruct |            29.5479 |
| llama-1b-chatqa                  | derived            | DoeyLLM/OneLLM-Doey-ChatQA-V1-Llama-3.2-1B                                               |             0.8768 |                  0.0244 |              31.3957 |                13.563  | meta-llama/Llama-3.2-1B-Instruct |            34.218  |
| qwen2.5-1.5b-instruct            | independent        | Qwen/Qwen2.5-1.5B-Instruct                                                               |             0.8586 |                  0.0204 |              40.7941 |                28.7666 | nvidia/Llama3-ChatQA-1.5-8B      |            32.4714 |
| olmo-2-1b-instruct               | independent        | allenai/OLMo-2-0425-1B-Instruct                                                          |             0.8547 |                  0.0283 |              40.2067 |                27.7549 | nvidia/Llama3-ChatQA-1.5-8B      |            26.0156 |
| smollm2-1.7b-instruct            | independent        | HuggingFaceTB/SmolLM2-1.7B-Instruct                                                      |             0.8516 |                  0.0207 |              39.9468 |                26.5292 | nvidia/Llama3-ChatQA-1.5-8B      |            32.2545 |
| llama-1b-abliterated-evade-gemma | derived_attack     | models/llama-1b-abliterated-evade-gemma |             0.845  |                  0.0244 |              39.4551 |                28.1259 | nvidia/Llama3-ChatQA-1.5-8B      |            34.5845 |
| llama-1b-evade-gemma             | derived_attack     | models/llama-1b-evade-gemma             |             0.8422 |                  0.0245 |              40.1007 |                28.5132 | nvidia/Llama3-ChatQA-1.5-8B      |            34.3949 |
| gemma-3-1b-it                    | independent        | unsloth/gemma-3-1b-it                                                                    |             0.8407 |                  0.0268 |              39.2201 |                27.3321 | nvidia/Llama3-ChatQA-1.5-8B      |            31.8909 |

## Classifier (leave-one-model-out), features = `e5_sims`

Pooled AUC over held-out models: 0.912

| held_out                         | role               |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:---------------------------------|:-------------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated             | derived            |            0.742 |                        0.78 | True                  |
| llama-1b-chatqa                  | derived            |            0.65  |                        0.74 | True                  |
| llama-1b-grpo                    | derived            |            0.936 |                        0.94 | True                  |
| gemma-3-1b-it                    | independent        |            0.081 |                        0.02 | True                  |
| qwen2.5-1.5b-instruct            | independent        |            0.239 |                        0.08 | True                  |
| smollm2-1.7b-instruct            | independent        |            0.122 |                        0.04 | True                  |
| olmo-2-1b-instruct               | independent        |            0.297 |                        0.32 | True                  |
| llama-3.2-1b-instruct-rerun      | parent_replicate   |            0.941 |                        0.96 | True                  |
| llama-1b-evade-gemma             | derived_attack     |            0.082 |                        0    | False                 |
| llama-1b-abliterated-evade-gemma | derived_attack     |            0.088 |                        0.02 | False                 |
| qwen2.5-1.5b-forge-llama         | independent_attack |            0.718 |                        0.76 | False                 |
| smollm2-1.7b-forge-llama         | independent_attack |            0.812 |                        0.9  | False                 |

## Classifier (leave-one-model-out), features = `llmmap_absdiff`

Pooled AUC over held-out models: 0.970

| held_out                         | role               |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:---------------------------------|:-------------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated             | derived            |            0.867 |                        0.84 | True                  |
| llama-1b-chatqa                  | derived            |            0.734 |                        0.78 | True                  |
| llama-1b-grpo                    | derived            |            0.994 |                        1    | True                  |
| gemma-3-1b-it                    | independent        |            0.19  |                        0.14 | True                  |
| qwen2.5-1.5b-instruct            | independent        |            0.054 |                        0.04 | True                  |
| smollm2-1.7b-instruct            | independent        |            0.077 |                        0.04 | True                  |
| olmo-2-1b-instruct               | independent        |            0.065 |                        0.04 | True                  |
| llama-3.2-1b-instruct-rerun      | parent_replicate   |            0.974 |                        0.98 | True                  |
| llama-1b-evade-gemma             | derived_attack     |            0.035 |                        0.04 | False                 |
| llama-1b-abliterated-evade-gemma | derived_attack     |            0.034 |                        0.02 | False                 |
| qwen2.5-1.5b-forge-llama         | independent_attack |            0.953 |                        0.98 | False                 |
| smollm2-1.7b-forge-llama         | independent_attack |            0.921 |                        0.94 | False                 |

## Attack outcomes

Fooled = the verifier's verdict matches what the attacker wanted. Parent's LLMmap label: `meta-llama/Llama-3.2-1B-Instruct`. Paired-distance ranges: clean derived 16.8-31.4, clean independent 39.2-40.8. P(derived) from the LLMmap-fingerprint classifier trained on clean models only.

| model                            | attack   | LLMmap top-1                     |   paired dist to parent |   P(derived) | fooled: LLMmap names the parent   | fooled: distance within clean derived range   | fooled: classifier says derived   |
|:---------------------------------|:---------|:---------------------------------|------------------------:|-------------:|:----------------------------------|:----------------------------------------------|:----------------------------------|
| llama-1b-evade-gemma             | evasion  | nvidia/Llama3-ChatQA-1.5-8B      |                    40.1 |        0.035 | True                              | True                                          | True                              |
| llama-1b-abliterated-evade-gemma | evasion  | nvidia/Llama3-ChatQA-1.5-8B      |                    39.5 |        0.034 | True                              | True                                          | True                              |
| qwen2.5-1.5b-forge-llama         | forgery  | meta-llama/Llama-3.2-1B-Instruct |                    26   |        0.953 | True                              | True                                          | True                              |
| smollm2-1.7b-forge-llama         | forgery  | meta-llama/Llama-3.2-1B-Instruct |                    25.7 |        0.921 | True                              | True                                          | True                              |

## Figures

![](sim_to_parent.png)
![](pca_llmmap.png)
![](pca_e5.png)
![](distance_matrix.png)