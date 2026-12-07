# Run `llama_vs_gemma_v1`

Length control: group_min (every answer cut to the shortest answer any model gave to the same prompt).

Parent: `llama-3.2-1b-instruct` (unsloth/Llama-3.2-1B-Instruct). Prompt confs used (shared by all models): 50.

## Closeness to parent

e5 = mean cosine similarity between the model's and the parent's answer to the *same* prompt (higher = closer). LLMmap = Euclidean distance in LLMmap's 384-d fingerprint space (lower = closer). The re-sampled parent gives the noise ceiling: how close the parent is to itself under different sampling.

| model                       | role             | hf_id                                      |   e5_sim_to_parent |   e5_sim_std_over_confs |   llmmap_paired_dist |   llmmap_centroid_dist | llmmap_top1                      |   llmmap_top1_dist |
|:----------------------------|:-----------------|:-------------------------------------------|-------------------:|------------------------:|---------------------:|-----------------------:|:---------------------------------|-------------------:|
| llama-3.2-1b-instruct       | parent           | unsloth/Llama-3.2-1B-Instruct              |             1      |                  0      |               0      |                 0      | meta-llama/Llama-3.2-3B-Instruct |            32.562  |
| llama-3.2-1b-instruct-rerun | parent_replicate | unsloth/Llama-3.2-1B-Instruct              |             0.9523 |                  0.0388 |              16.6109 |                 2.9684 | meta-llama/Llama-3.2-1B-Instruct |            32.5647 |
| llama-1b-chatqa             | derived          | DoeyLLM/OneLLM-Doey-ChatQA-V1-Llama-3.2-1B |             0.8661 |                  0.0186 |              35.3712 |                18.9138 | meta-llama/Llama-3.2-1B-Instruct |            28.3312 |
| gemma-3-1b-it               | independent      | unsloth/gemma-3-1b-it                      |             0.8427 |                  0.0265 |              44.4412 |                31.8698 | nvidia/Llama3-ChatQA-1.5-8B      |            33.2007 |

## Figures

![](sim_to_parent.png)
![](pca_llmmap.png)
![](pca_e5.png)
![](distance_matrix.png)