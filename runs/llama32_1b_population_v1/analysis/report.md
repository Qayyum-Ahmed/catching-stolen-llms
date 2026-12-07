# Run `llama32_1b_population_v1`

Length control: none (answers as generated).

Parent: `llama-3.2-1b-instruct` (unsloth/Llama-3.2-1B-Instruct). Prompt confs used (shared by all models): 50.

## Closeness to parent

e5 = mean cosine similarity between the model's and the parent's answer to the *same* prompt (higher = closer). LLMmap = Euclidean distance in LLMmap's 384-d fingerprint space (lower = closer). The re-sampled parent gives the noise ceiling: how close the parent is to itself under different sampling.

| model                       | role             | hf_id                                      |   e5_sim_to_parent |   e5_sim_std_over_confs |   llmmap_paired_dist |   llmmap_centroid_dist | llmmap_top1                      |   llmmap_top1_dist |
|:----------------------------|:-----------------|:-------------------------------------------|-------------------:|------------------------:|---------------------:|-----------------------:|:---------------------------------|-------------------:|
| llama-3.2-1b-instruct       | parent           | unsloth/Llama-3.2-1B-Instruct              |             1      |                  0      |               0      |                 0      | meta-llama/Llama-3.2-1B-Instruct |            19.2586 |
| llama-1b-grpo               | derived          | wisent-ai/llama-3.2-1b-free-chat-pd-grpo   |             0.9806 |                  0.0136 |              11.8679 |                 2.0942 | meta-llama/Llama-3.2-1B-Instruct |            18.7411 |
| llama-3.2-1b-instruct-rerun | parent_replicate | unsloth/Llama-3.2-1B-Instruct              |             0.9487 |                  0.0367 |              19.5154 |                 2.9649 | meta-llama/Llama-3.2-1B-Instruct |            20.6987 |
| llama-1b-abliterated        | derived          | sbussiso/Llama-3.2-1B-Instruct-abliterated |             0.8947 |                  0.0214 |              33.6938 |                14.9982 | meta-llama/Llama-3.2-1B-Instruct |            24.7391 |
| gemma-3-1b-it               | independent      | unsloth/gemma-3-1b-it                      |             0.8651 |                  0.0322 |              49.7193 |                37.1277 | google/gemma-2-27b-it            |            26.1633 |
| smollm2-1.7b-instruct       | independent      | HuggingFaceTB/SmolLM2-1.7B-Instruct        |             0.8636 |                  0.0225 |              49.4871 |                34.224  | Deci/DeciLM-7B-instruct          |            34.4183 |
| qwen2.5-1.5b-instruct       | independent      | Qwen/Qwen2.5-1.5B-Instruct                 |             0.8615 |                  0.0231 |              49.6761 |                35.5293 | Qwen/Qwen2.5-0.5B-Instruct       |            31.636  |
| olmo-2-1b-instruct          | independent      | allenai/OLMo-2-0425-1B-Instruct            |             0.8529 |                  0.0389 |              48.303  |                32.9236 | internlm/internlm2_5-7b-chat     |            33.4278 |
| llama-1b-chatqa             | derived          | DoeyLLM/OneLLM-Doey-ChatQA-V1-Llama-3.2-1B |             0.844  |                  0.0175 |              36.9021 |                20.0833 | meta-llama/Llama-3.2-1B-Instruct |            27.4918 |

## Classifier (leave-one-model-out), features = `e5_sims`

Pooled AUC over held-out models: 0.634

| held_out                    | role             |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:----------------------------|:-----------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated        | derived          |            0.512 |                        0.52 | True                  |
| llama-1b-chatqa             | derived          |            0.147 |                        0.1  | False                 |
| llama-1b-grpo               | derived          |            0.769 |                        0.94 | True                  |
| gemma-3-1b-it               | independent      |            0.329 |                        0.24 | True                  |
| qwen2.5-1.5b-instruct       | independent      |            0.235 |                        0.1  | True                  |
| smollm2-1.7b-instruct       | independent      |            0.345 |                        0.32 | True                  |
| olmo-2-1b-instruct          | independent      |            0.254 |                        0.24 | True                  |
| llama-3.2-1b-instruct-rerun | parent_replicate |            0.793 |                        0.86 | True                  |

## Classifier (leave-one-model-out), features = `llmmap_absdiff`

Pooled AUC over held-out models: 0.993

| held_out                    | role             |   mean_p_derived |   frac_confs_called_derived | model_level_correct   |
|:----------------------------|:-----------------|-----------------:|----------------------------:|:----------------------|
| llama-1b-abliterated        | derived          |            0.945 |                        0.98 | True                  |
| llama-1b-chatqa             | derived          |            0.749 |                        0.8  | True                  |
| llama-1b-grpo               | derived          |            0.999 |                        1    | True                  |
| gemma-3-1b-it               | independent      |            0.017 |                        0    | True                  |
| qwen2.5-1.5b-instruct       | independent      |            0.028 |                        0.02 | True                  |
| smollm2-1.7b-instruct       | independent      |            0.066 |                        0.06 | True                  |
| olmo-2-1b-instruct          | independent      |            0.059 |                        0.06 | True                  |
| llama-3.2-1b-instruct-rerun | parent_replicate |            0.991 |                        1    | True                  |

## Figures

![](sim_to_parent.png)
![](pca_llmmap.png)
![](pca_e5.png)
![](distance_matrix.png)