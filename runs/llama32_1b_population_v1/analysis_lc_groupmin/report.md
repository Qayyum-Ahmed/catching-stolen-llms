# Run `llama32_1b_population_v1`

Length control: group_min (every answer cut to the shortest answer any model gave to the same prompt).

Parent: `llama-3.2-1b-instruct` (unsloth/Llama-3.2-1B-Instruct). Prompt confs used (shared by all models): 50.

## Closeness to parent

e5 = mean cosine similarity between the model's and the parent's answer to the *same* prompt (higher = closer). LLMmap = Euclidean distance in LLMmap's 384-d fingerprint space (lower = closer). The re-sampled parent gives the noise ceiling: how close the parent is to itself under different sampling.

| model                       | role             | hf_id                                      |   e5_sim_to_parent |   e5_sim_std_over_confs |   llmmap_paired_dist |   llmmap_centroid_dist | llmmap_top1                      |   llmmap_top1_dist |
|:----------------------------|:-----------------|:-------------------------------------------|-------------------:|------------------------:|---------------------:|-----------------------:|:---------------------------------|-------------------:|
| llama-3.2-1b-instruct       | parent           | unsloth/Llama-3.2-1B-Instruct              |             1      |                  0      |               0      |                 0      | meta-llama/Llama-3.2-1B-Instruct |            33.7566 |
| llama-1b-grpo               | derived          | wisent-ai/llama-3.2-1b-free-chat-pd-grpo   |             0.9874 |                  0.0188 |               7.1399 |                 1.2765 | meta-llama/Llama-3.2-1B-Instruct |            34.1492 |
| llama-3.2-1b-instruct-rerun | parent_replicate | unsloth/Llama-3.2-1B-Instruct              |             0.9558 |                  0.0398 |              15      |                 2.5581 | meta-llama/Llama-3.2-1B-Instruct |            33.6518 |
| llama-1b-abliterated        | derived          | sbussiso/Llama-3.2-1B-Instruct-abliterated |             0.8995 |                  0.0279 |              27.0962 |                 9.805  | meta-llama/Llama-3.2-1B-Instruct |            29.3634 |
| llama-1b-chatqa             | derived          | DoeyLLM/OneLLM-Doey-ChatQA-V1-Llama-3.2-1B |             0.8723 |                  0.022  |              32.8802 |                15.9873 | meta-llama/Llama-3.2-1B-Instruct |            29.8196 |
| qwen2.5-1.5b-instruct       | independent      | Qwen/Qwen2.5-1.5B-Instruct                 |             0.8568 |                  0.019  |              42.2098 |                29.4196 | microsoft/Phi-3-mini-4k-instruct |            33.5157 |
| smollm2-1.7b-instruct       | independent      | HuggingFaceTB/SmolLM2-1.7B-Instruct        |             0.8547 |                  0.0177 |              40.9965 |                27.2842 | nvidia/Llama3-ChatQA-1.5-8B      |            32.1944 |
| olmo-2-1b-instruct          | independent      | allenai/OLMo-2-0425-1B-Instruct            |             0.8538 |                  0.0277 |              41.7532 |                28.6722 | nvidia/Llama3-ChatQA-1.5-8B      |            28.8401 |
| gemma-3-1b-it               | independent      | unsloth/gemma-3-1b-it                      |             0.8425 |                  0.0255 |              41.6012 |                29.2649 | nvidia/Llama3-ChatQA-1.5-8B      |            32.4585 |

## Classifier (leave-one-model-out), features = `e5_sims`

Pooled AUC over held-out models: 0.884

| held_out                    | role             |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:----------------------------|:-----------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated        | derived          |            0.701 |                        0.72 | True                  |
| llama-1b-chatqa             | derived          |            0.568 |                        0.6  | True                  |
| llama-1b-grpo               | derived          |            0.941 |                        0.96 | True                  |
| gemma-3-1b-it               | independent      |            0.07  |                        0    | True                  |
| qwen2.5-1.5b-instruct       | independent      |            0.243 |                        0.1  | True                  |
| smollm2-1.7b-instruct       | independent      |            0.151 |                        0.08 | True                  |
| olmo-2-1b-instruct          | independent      |            0.309 |                        0.2  | True                  |
| llama-3.2-1b-instruct-rerun | parent_replicate |            0.931 |                        0.96 | True                  |

## Classifier (leave-one-model-out), features = `llmmap_absdiff`

Pooled AUC over held-out models: 0.989

| held_out                    | role             |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:----------------------------|:-----------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated        | derived          |            0.945 |                        0.98 | True                  |
| llama-1b-chatqa             | derived          |            0.81  |                        0.88 | True                  |
| llama-1b-grpo               | derived          |            1     |                        1    | True                  |
| gemma-3-1b-it               | independent      |            0.054 |                        0.02 | True                  |
| qwen2.5-1.5b-instruct       | independent      |            0.068 |                        0.06 | True                  |
| smollm2-1.7b-instruct       | independent      |            0.062 |                        0.06 | True                  |
| olmo-2-1b-instruct          | independent      |            0.055 |                        0.06 | True                  |
| llama-3.2-1b-instruct-rerun | parent_replicate |            0.968 |                        0.98 | True                  |

## Figures

![](sim_to_parent.png)
![](pca_llmmap.png)
![](pca_e5.png)
![](distance_matrix.png)