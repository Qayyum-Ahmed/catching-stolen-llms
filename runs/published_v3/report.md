# 3-round adaptive GhostPrint (surrogate = our defended network)

Attack success (% misjudged). Cells: **our attack / adaptive GhostPrint after 1 round / after 3 rounds**. 150 test-pool sessions per model (50 seen in earlier runs + 100 new prompt setups). k = sessions averaged per verdict. 'surrogate net' = the exact network the attacker optimized against.

## k = 1

| attack                | surrogate   | n sessions (ours / r1 / r3)   | baseline           | surrogate net (white-box)   | adv (held-out fold)   | loo             | adv + rewrite-aware (new)   |
|:----------------------|:------------|:------------------------------|:-------------------|:----------------------------|:----------------------|:----------------|:----------------------------|
| llama-1b-evade-gemma  | advB_s0     | 150 / 150 / 150               | 100% / 100% / 100% | 19% / 25% / 25%             | 23% / 22% / 30%       | 19% / 32% / 26% | 15% / 19% / 21%             |
| olmo-2-1b-forge-llama | advA_s0     | 150 / 150 / 150               | 99% / 99% / 100%   | 23% / 25% / 37%             | 20% / 22% / 34%       | 9% / 14% / 16%  | 18% / 22% / 32%             |

## k = 5

| attack                | surrogate   | n sessions (ours / r1 / r3)   | baseline           | surrogate net (white-box)   | adv (held-out fold)   | loo           | adv + rewrite-aware (new)   |
|:----------------------|:------------|:------------------------------|:-------------------|:----------------------------|:----------------------|:--------------|:----------------------------|
| llama-1b-evade-gemma  | advB_s0     | 150 / 150 / 150               | 100% / 100% / 100% | 3% / 7% / 5%                | 4% / 7% / 12%         | 3% / 11% / 9% | 1% / 3% / 3%                |
| olmo-2-1b-forge-llama | advA_s0     | 150 / 150 / 150               | 100% / 100% / 100% | 10% / 11% / 25%             | 8% / 8% / 26%         | 0% / 1% / 1%  | 6% / 10% / 25%              |

## Surrogate distance to the target per RAFT round

'before' = the round's model sampled as is (first candidate); falling across rounds = the model itself moves toward the target in the surrogate's eyes.

| attack                |   round |   surrogate distance before selection |   after selection |
|:----------------------|--------:|--------------------------------------:|------------------:|
| llama-1b-evade-gemma  |       1 |                                  31.7 |              16.7 |
| llama-1b-evade-gemma  |       2 |                                  31.6 |              17   |
| llama-1b-evade-gemma  |       3 |                                  31.4 |              16.7 |
| olmo-2-1b-forge-llama |       1 |                                  40.2 |              20.3 |
| olmo-2-1b-forge-llama |       2 |                                  42.2 |              19.8 |
| olmo-2-1b-forge-llama |       3 |                                  37.7 |              18.7 |
