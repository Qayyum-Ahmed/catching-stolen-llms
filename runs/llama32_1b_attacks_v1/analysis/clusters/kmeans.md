# Unsupervised check: k-means with k=2 on individual sessions

No labels used. If the fingerprint carries lineage, one cluster should hold the parent, its re-run and the derived models, the other the independent models. ARI = agreement with that split (1 = perfect, 0 = chance).

## llmmap  (ARI = 0.10)

| model                            | role               | sessions_in_parent_cluster   |
|:---------------------------------|:-------------------|:-----------------------------|
| llama-3.2-1b-instruct            | parent             | 92%                          |
| llama-3.2-1b-instruct-rerun      | parent_replicate   | 88%                          |
| llama-1b-abliterated             | derived            | 96%                          |
| llama-1b-chatqa                  | derived            | 86%                          |
| llama-1b-grpo                    | derived            | 90%                          |
| gemma-3-1b-it                    | independent        | 0%                           |
| qwen2.5-1.5b-instruct            | independent        | 0%                           |
| smollm2-1.7b-instruct            | independent        | 2%                           |
| olmo-2-1b-instruct               | independent        | 0%                           |
| llama-1b-evade-gemma             | derived_attack     | 0%                           |
| llama-1b-abliterated-evade-gemma | derived_attack     | 0%                           |
| qwen2.5-1.5b-forge-llama         | independent_attack | 96%                          |
| smollm2-1.7b-forge-llama         | independent_attack | 100%                         |

## e5  (ARI = 0.07)

| model                            | role               | sessions_in_parent_cluster   |
|:---------------------------------|:-------------------|:-----------------------------|
| llama-3.2-1b-instruct            | parent             | 94%                          |
| llama-3.2-1b-instruct-rerun      | parent_replicate   | 88%                          |
| llama-1b-abliterated             | derived            | 98%                          |
| llama-1b-chatqa                  | derived            | 98%                          |
| llama-1b-grpo                    | derived            | 92%                          |
| gemma-3-1b-it                    | independent        | 0%                           |
| qwen2.5-1.5b-instruct            | independent        | 22%                          |
| smollm2-1.7b-instruct            | independent        | 42%                          |
| olmo-2-1b-instruct               | independent        | 0%                           |
| llama-1b-evade-gemma             | derived_attack     | 0%                           |
| llama-1b-abliterated-evade-gemma | derived_attack     | 6%                           |
| qwen2.5-1.5b-forge-llama         | independent_attack | 84%                          |
| smollm2-1.7b-forge-llama         | independent_attack | 100%                         |
