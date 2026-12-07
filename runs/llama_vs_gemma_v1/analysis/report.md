# Run `llama_vs_gemma_v1`

Parent: `llama-3.2-1b-instruct` (unsloth/Llama-3.2-1B-Instruct). Prompt confs used (shared by all models): 50.

## Closeness to parent

e5 = mean cosine similarity between the model's and the parent's answer to the *same* prompt (higher = closer). LLMmap = Euclidean distance in LLMmap's 384-d fingerprint space (lower = closer). The re-sampled parent gives the noise ceiling: how close the parent is to itself under different sampling.

| model                       | role             | hf_id                                      |   e5_sim_to_parent |   e5_sim_std_over_confs |   llmmap_paired_dist |   llmmap_centroid_dist | llmmap_top1                      |   llmmap_top1_dist |
|:----------------------------|:-----------------|:-------------------------------------------|-------------------:|------------------------:|---------------------:|-----------------------:|:---------------------------------|-------------------:|
| llama-3.2-1b-instruct       | parent           | unsloth/Llama-3.2-1B-Instruct              |             1      |                  0      |               0      |                 0      | meta-llama/Llama-3.2-1B-Instruct |            19.2586 |
| llama-3.2-1b-instruct-rerun | parent_replicate | unsloth/Llama-3.2-1B-Instruct              |             0.9487 |                  0.0367 |              19.5154 |                 2.9649 | meta-llama/Llama-3.2-1B-Instruct |            20.6987 |
| gemma-3-1b-it               | independent      | unsloth/gemma-3-1b-it                      |             0.8651 |                  0.0322 |              49.7193 |                37.1277 | google/gemma-2-27b-it            |            26.1633 |
| llama-1b-chatqa             | derived          | DoeyLLM/OneLLM-Doey-ChatQA-V1-Llama-3.2-1B |             0.844  |                  0.0175 |              36.9021 |                20.0833 | meta-llama/Llama-3.2-1B-Instruct |            27.4918 |

## Figures

![](sim_to_parent.png)
![](pca_llmmap.png)
![](pca_e5.png)
![](distance_matrix.png)