# Unsupervised check: k-means with k=2 on individual sessions

No labels used. If the fingerprint carries lineage, one cluster should hold the parent, its re-run and the derived models, the other the independent models. ARI = agreement with that split (1 = perfect, 0 = chance).

## llmmap  (ARI = 0.06)

| model                            | role               | sessions_in_parent_cluster   |
|:---------------------------------|:-------------------|:-----------------------------|
| llama-3.2-1b-instruct            | parent             | 82%                          |
| llama-3.2-1b-instruct-rerun      | parent_replicate   | 84%                          |
| llama-1b-abliterated             | derived            | 84%                          |
| llama-1b-chatqa                  | derived            | 76%                          |
| llama-1b-grpo                    | derived            | 78%                          |
| gemma-3-1b-it                    | independent        | 0%                           |
| qwen2.5-1.5b-instruct            | independent        | 0%                           |
| smollm2-1.7b-instruct            | independent        | 0%                           |
| olmo-2-1b-instruct               | independent        | 0%                           |
| llama-1b-evade-gemma             | derived_attack     | 0%                           |
| llama-1b-abliterated-evade-gemma | derived_attack     | 0%                           |
| qwen2.5-1.5b-forge-llama         | independent_attack | 96%                          |
| smollm2-1.7b-forge-llama         | independent_attack | 94%                          |

## e5  (ARI = -0.00)

| model                            | role               | sessions_in_parent_cluster   |
|:---------------------------------|:-------------------|:-----------------------------|
| llama-3.2-1b-instruct            | parent             | 100%                         |
| llama-3.2-1b-instruct-rerun      | parent_replicate   | 100%                         |
| llama-1b-abliterated             | derived            | 100%                         |
| llama-1b-chatqa                  | derived            | 100%                         |
| llama-1b-grpo                    | derived            | 100%                         |
| gemma-3-1b-it                    | independent        | 2%                           |
| qwen2.5-1.5b-instruct            | independent        | 92%                          |
| smollm2-1.7b-instruct            | independent        | 98%                          |
| olmo-2-1b-instruct               | independent        | 88%                          |
| llama-1b-evade-gemma             | derived_attack     | 2%                           |
| llama-1b-abliterated-evade-gemma | derived_attack     | 4%                           |
| qwen2.5-1.5b-forge-llama         | independent_attack | 100%                         |
| smollm2-1.7b-forge-llama         | independent_attack | 100%                         |
