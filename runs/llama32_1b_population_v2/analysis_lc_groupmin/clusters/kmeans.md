# Unsupervised check: k-means with k=2 on individual sessions

No labels used. If the fingerprint carries lineage, one cluster should hold the parent, its re-run and the derived models, the other the independent models. ARI = agreement with that split (1 = perfect, 0 = chance).

## llmmap  (ARI = 0.73)

| model                       | role             | sessions_in_parent_cluster   |
|:----------------------------|:-----------------|:-----------------------------|
| llama-3.2-1b-instruct       | parent           | 94%                          |
| llama-3.2-1b-instruct-rerun | parent_replicate | 88%                          |
| llama-1b-abliterated        | derived          | 86%                          |
| llama-1b-chatqa             | derived          | 80%                          |
| llama-1b-grpo               | derived          | 86%                          |
| gemma-3-1b-it               | independent      | 0%                           |
| qwen2.5-1.5b-instruct       | independent      | 0%                           |
| smollm2-1.7b-instruct       | independent      | 0%                           |
| olmo-2-1b-instruct          | independent      | 0%                           |

## e5  (ARI = 0.56)

| model                       | role             | sessions_in_parent_cluster   |
|:----------------------------|:-----------------|:-----------------------------|
| llama-3.2-1b-instruct       | parent           | 72%                          |
| llama-3.2-1b-instruct-rerun | parent_replicate | 76%                          |
| llama-1b-abliterated        | derived          | 80%                          |
| llama-1b-chatqa             | derived          | 88%                          |
| llama-1b-grpo               | derived          | 76%                          |
| gemma-3-1b-it               | independent      | 2%                           |
| qwen2.5-1.5b-instruct       | independent      | 0%                           |
| smollm2-1.7b-instruct       | independent      | 2%                           |
| olmo-2-1b-instruct          | independent      | 0%                           |
