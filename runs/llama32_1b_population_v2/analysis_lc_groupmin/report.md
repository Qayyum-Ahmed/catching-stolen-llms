# Run `llama32_1b_population_v2`

Length control: group_min (every answer cut to the shortest answer any model gave to the same prompt).

Parent: `llama-3.2-1b-instruct` (unsloth/Llama-3.2-1B-Instruct). Prompt confs used (shared by all models): 50.

## Closeness to parent

e5 = mean cosine similarity between the model's and the parent's answer to the *same* prompt (higher = closer). LLMmap = Euclidean distance in LLMmap's 384-d fingerprint space (lower = closer). The re-sampled parent gives the noise ceiling: how close the parent is to itself under different sampling.

| model                       | role             | hf_id                                      |   e5_sim_to_parent |   e5_sim_std_over_confs |   llmmap_paired_dist |   llmmap_centroid_dist | llmmap_top1                      |   llmmap_top1_dist |
|:----------------------------|:-----------------|:-------------------------------------------|-------------------:|------------------------:|---------------------:|-----------------------:|:---------------------------------|-------------------:|
| llama-3.2-1b-instruct       | parent           | unsloth/Llama-3.2-1B-Instruct              |             1      |                  0      |               0      |                 0      | meta-llama/Llama-3.2-1B-Instruct |            32.5594 |
| llama-3.2-1b-instruct-rerun | parent_replicate | unsloth/Llama-3.2-1B-Instruct              |             0.9563 |                  0.0361 |              14.8968 |                 2.8594 | meta-llama/Llama-3.2-1B-Instruct |            31.8097 |
| llama-1b-grpo               | derived          | wisent-ai/llama-3.2-1b-free-chat-pd-grpo   |             0.9509 |                  0.0347 |              17.6695 |                 2.7345 | meta-llama/Llama-3.2-1B-Instruct |            32.79   |
| llama-1b-abliterated        | derived          | sbussiso/Llama-3.2-1B-Instruct-abliterated |             0.9009 |                  0.0308 |              28.277  |                 9.3065 | meta-llama/Llama-3.2-1B-Instruct |            27.9896 |
| llama-1b-chatqa             | derived          | DoeyLLM/OneLLM-Doey-ChatQA-V1-Llama-3.2-1B |             0.8741 |                  0.0236 |              32.7213 |                14.6768 | meta-llama/Llama-3.2-1B-Instruct |            32.555  |
| qwen2.5-1.5b-instruct       | independent      | Qwen/Qwen2.5-1.5B-Instruct                 |             0.8572 |                  0.0185 |              42.2357 |                29.7832 | microsoft/Phi-3-mini-4k-instruct |            33.6301 |
| olmo-2-1b-instruct          | independent      | allenai/OLMo-2-0425-1B-Instruct            |             0.8523 |                  0.0282 |              42.0483 |                28.7043 | nvidia/Llama3-ChatQA-1.5-8B      |            28.4938 |
| smollm2-1.7b-instruct       | independent      | HuggingFaceTB/SmolLM2-1.7B-Instruct        |             0.8522 |                  0.0199 |              40.9624 |                27.8088 | nvidia/Llama3-ChatQA-1.5-8B      |            32.7104 |
| gemma-3-1b-it               | independent      | unsloth/gemma-3-1b-it                      |             0.8416 |                  0.0259 |              41.1096 |                29.2581 | nvidia/Llama3-ChatQA-1.5-8B      |            33.6441 |

## Classifier (leave-one-model-out), features = `e5_sims`

Pooled AUC over held-out models: 0.912

| held_out                    | role             |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:----------------------------|:-----------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated        | derived          |            0.712 |                        0.72 | True                  |
| llama-1b-chatqa             | derived          |            0.667 |                        0.72 | True                  |
| llama-1b-grpo               | derived          |            0.955 |                        0.96 | True                  |
| gemma-3-1b-it               | independent      |            0.086 |                        0.02 | True                  |
| qwen2.5-1.5b-instruct       | independent      |            0.212 |                        0.06 | True                  |
| smollm2-1.7b-instruct       | independent      |            0.141 |                        0.02 | True                  |
| olmo-2-1b-instruct          | independent      |            0.288 |                        0.26 | True                  |
| llama-3.2-1b-instruct-rerun | parent_replicate |            0.954 |                        1    | True                  |

## Classifier (leave-one-model-out), features = `llmmap_absdiff`

Pooled AUC over held-out models: 0.973

| held_out                    | role             |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:----------------------------|:-----------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated        | derived          |            0.889 |                        0.92 | True                  |
| llama-1b-chatqa             | derived          |            0.728 |                        0.74 | True                  |
| llama-1b-grpo               | derived          |            0.995 |                        1    | True                  |
| gemma-3-1b-it               | independent      |            0.112 |                        0.06 | True                  |
| qwen2.5-1.5b-instruct       | independent      |            0.043 |                        0.04 | True                  |
| smollm2-1.7b-instruct       | independent      |            0.1   |                        0.08 | True                  |
| olmo-2-1b-instruct          | independent      |            0.062 |                        0.04 | True                  |
| llama-3.2-1b-instruct-rerun | parent_replicate |            0.975 |                        0.98 | True                  |

## Figures

![](sim_to_parent.png)
![](pca_llmmap.png)
![](pca_e5.png)
![](distance_matrix.png)