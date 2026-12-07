# Unsupervised check: k-means with k=2 on individual sessions

No labels used. If the fingerprint carries lineage, one cluster should hold the parent, its re-run and the derived models, the other the independent models. ARI = agreement with that split (1 = perfect, 0 = chance).

## llmmap  (ARI = 0.00)

| model                            | role               | sessions_in_parent_cluster   |
|:---------------------------------|:-------------------|:-----------------------------|
| llama-3.2-1b-instruct            | parent             | 90%                          |
| llama-3.2-1b-instruct-rerun      | parent_replicate   | 88%                          |
| llama-1b-abliterated             | derived            | 94%                          |
| llama-1b-chatqa                  | derived            | 76%                          |
| llama-1b-grpo                    | derived            | 88%                          |
| gemma-3-1b-it                    | independent        | 0%                           |
| qwen2.5-1.5b-instruct            | independent        | 0%                           |
| smollm2-1.7b-instruct            | independent        | 0%                           |
| olmo-2-1b-instruct               | independent        | 0%                           |
| llama-1b-evade-gemma             | derived_attack     | 0%                           |
| llama-1b-abliterated-evade-gemma | derived_attack     | 0%                           |
| qwen2.5-1.5b-forge-llama         | independent_attack | 96%                          |
| smollm2-1.7b-forge-llama         | independent_attack | 100%                         |
| qwen2.5-0.5b-instruct            | independent        | 0%                           |
| gemma-3-1b-forge-llama           | independent_attack | 94%                          |
| olmo-2-1b-forge-llama            | independent_attack | 98%                          |
| qwen2.5-0.5b-forge-llama         | independent_attack | 96%                          |
| llama-1b-chatqa-evade-gemma      | derived_attack     | 0%                           |
| llama-1b-evade-qwen              | derived_attack     | 0%                           |
| llama-1b-grpo-evade-qwen         | derived_attack     | 0%                           |

## e5  (ARI = 0.01)

| model                            | role               | sessions_in_parent_cluster   |
|:---------------------------------|:-------------------|:-----------------------------|
| llama-3.2-1b-instruct            | parent             | 60%                          |
| llama-3.2-1b-instruct-rerun      | parent_replicate   | 60%                          |
| llama-1b-abliterated             | derived            | 68%                          |
| llama-1b-chatqa                  | derived            | 2%                           |
| llama-1b-grpo                    | derived            | 60%                          |
| gemma-3-1b-it                    | independent        | 100%                         |
| qwen2.5-1.5b-instruct            | independent        | 60%                          |
| smollm2-1.7b-instruct            | independent        | 72%                          |
| olmo-2-1b-instruct               | independent        | 100%                         |
| llama-1b-evade-gemma             | derived_attack     | 100%                         |
| llama-1b-abliterated-evade-gemma | derived_attack     | 100%                         |
| qwen2.5-1.5b-forge-llama         | independent_attack | 26%                          |
| smollm2-1.7b-forge-llama         | independent_attack | 10%                          |
| qwen2.5-0.5b-instruct            | independent        | 74%                          |
| gemma-3-1b-forge-llama           | independent_attack | 16%                          |
| olmo-2-1b-forge-llama            | independent_attack | 8%                           |
| qwen2.5-0.5b-forge-llama         | independent_attack | 16%                          |
| llama-1b-chatqa-evade-gemma      | derived_attack     | 100%                         |
| llama-1b-evade-qwen              | derived_attack     | 8%                           |
| llama-1b-grpo-evade-qwen         | derived_attack     | 4%                           |
