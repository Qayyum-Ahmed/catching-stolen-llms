# Statistical audit: tables

Configuration matching verified: **True** (prompt-configuration files and the query text each model received).
Reproduction of saved statistics: max |difference| = 2.8e-17 over 32 quantities.

Unit of resampling: prompt configuration (shared by all models and networks). Intervals are conditional on the evaluated
models and networks unless marked model-level. p-values: two-sided paired sign-flip permutation tests, (b+1)/(B+1),
B = 10000. Holm correction within the pre-registered families (families.json, written 2026-12-07 23:34:26).

## Single-session rates (original)

| Verifier | Clean FNR (target lineage) | Clean FPR (non-target) | Evasion ASR | Look-alike false attribution |
|---|---|---|---|---|
| Vanilla LLMmap | 12.0 [6.4, 18.8] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 97.6 [94.4, 99.6] |
| Clean-only retrained | 3.9 [0.9, 7.9] | 0.3 [0.0, 0.7] | 100.0 [100.0, 100.0] | 99.6 [98.9, 100.0] |
| Held-out-fold hardened | 19.9 [15.6, 24.5] | 17.1 [13.2, 21.1] | 25.3 [19.3, 31.3] | 26.0 [20.3, 32.1] |
| Leave-one-out hardened | 25.0 [19.6, 30.5] | 20.8 [16.6, 25.1] | 16.4 [10.8, 22.4] | 9.6 [6.0, 13.2] |

### F_clean (original)

| Comparison | Diff (pts) [95% CI] | p (sign-flip) | p (Holm) | Holm < 0.05 |
|---|---|---|---|---|
| control - vanilla · FNR | -8.1 [-12.1, -4.5] | 1.0e-04 | 0.0006 | yes |
| control - vanilla · FPR | +0.3 [0.0, 0.7] | 0.5000 | 0.5000 | no |
| heldout_fold - vanilla · FNR | +7.9 [0.9, 14.7] | 0.0321 | 0.0642 | no |
| heldout_fold - vanilla · FPR | +17.1 [13.3, 21.1] | 1.0e-04 | 0.0006 | yes |
| leave_one_out - vanilla · FNR | +13.0 [5.4, 20.1] | 0.0014 | 0.0042 | yes |
| leave_one_out - vanilla · FPR | +20.8 [16.7, 25.0] | 1.0e-04 | 0.0006 | yes |

### F_attack (original)

| Comparison | Diff (pts) [95% CI] | p (sign-flip) | p (Holm) | Holm < 0.05 |
|---|---|---|---|---|
| control - vanilla · ASR | +0.0 [0.0, 0.0] | 1.0000 | 1.0000 | no |
| control - vanilla · LA | +2.0 [0.1, 4.9] | 0.1210 | 0.2420 | no |
| heldout_fold - vanilla · ASR | -74.7 [-80.5, -68.5] | 1.0e-04 | 0.0006 | yes |
| heldout_fold - vanilla · LA | -71.6 [-78.3, -64.5] | 1.0e-04 | 0.0006 | yes |
| leave_one_out - vanilla · ASR | -83.6 [-89.2, -77.6] | 1.0e-04 | 0.0006 | yes |
| leave_one_out - vanilla · LA | -88.0 [-92.8, -82.4] | 1.0e-04 | 0.0006 | yes |

### F_ghostprint (original)

| Comparison | Diff (pts) [95% CI] | p (sign-flip) | p (Holm) | Holm < 0.05 |
|---|---|---|---|---|
| llama-1b-evade-gemma | -9.3 [-20.0, 0.0] | 0.1035 | 0.4140 | no |
| llama-1b-evade-qwen | -6.7 [-14.7, 0.7] | 0.1364 | 0.4140 | no |
| qwen2.5-1.5b-forge-llama | -1.3 [-14.0, 10.7] | 0.9201 | 1.0000 | no |
| olmo-2-1b-forge-llama | +1.3 [-9.3, 11.3] | 0.9017 | 1.0000 | no |

### F_adaptive (original)

| Comparison | Diff (pts) [95% CI] | p (sign-flip) | p (Holm) | Holm < 0.05 |
|---|---|---|---|---|
| llama-1b-evade-gemma · guiding network · r1-plain | +5.3 [-1.3, 12.0] | 0.1664 | 0.8319 | no |
| llama-1b-evade-gemma · guiding network · r3-plain | +6.0 [-0.7, 13.3] | 0.1362 | 0.8171 | no |
| llama-1b-evade-gemma · other seeds · r1-plain | -1.3 [-7.3, 4.7] | 0.7477 | 1.0000 | no |
| llama-1b-evade-gemma · other seeds · r3-plain | +6.7 [0.0, 13.3] | 0.0652 | 0.5489 | no |
| llama-1b-evade-gemma · leave-one-out · r1-plain | +13.3 [5.3, 21.3] | 0.0031 | 0.0310 | yes |
| llama-1b-evade-gemma · leave-one-out · r3-plain | +7.3 [-0.7, 15.3] | 0.0928 | 0.6495 | no |
| olmo-2-1b-forge-llama · guiding network · r1-plain | +1.3 [-6.0, 8.7] | 0.8524 | 1.0000 | no |
| olmo-2-1b-forge-llama · guiding network · r3-plain | +14.0 [6.0, 22.0] | 0.0015 | 0.0165 | yes |
| olmo-2-1b-forge-llama · other seeds · r1-plain | +2.0 [-4.7, 8.7] | 0.6225 | 1.0000 | no |
| olmo-2-1b-forge-llama · other seeds · r3-plain | +13.7 [6.3, 20.7] | 0.0003 | 0.0036 | yes |
| olmo-2-1b-forge-llama · leave-one-out · r1-plain | +5.3 [-1.3, 12.7] | 0.2016 | 0.8319 | no |
| olmo-2-1b-forge-llama · leave-one-out · r3-plain | +7.3 [0.7, 14.0] | 0.0610 | 0.5489 | no |

## Multi-session (configurations resampled, k-session groups redrawn inside each replicate; original)

| k | Verifier | Clean FNR (target lineage) | Clean FPR (non-target) | Evasion ASR | Look-alike false attribution |
|---|---|---|---|---|---|
| 2 | Vanilla LLMmap | 5.5 [2.2, 10.4] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [99.2, 100.0] |
| 2 | Clean-only retrained | 0.7 [0.0, 1.7] | 0.0 [0.0, 0.1] | 100.0 [100.0, 100.0] | 100.0 [99.9, 100.0] |
| 2 | Held-out-fold hardened | 13.4 [8.2, 17.8] | 15.3 [10.3, 19.9] | 17.4 [10.7, 24.7] | 22.8 [14.3, 29.8] |
| 2 | Leave-one-out hardened | 16.2 [11.0, 23.0] | 19.7 [14.1, 25.1] | 9.5 [4.2, 15.4] | 10.3 [5.2, 15.6] |
| 3 | Vanilla LLMmap | 3.5 [0.8, 7.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [99.8, 100.0] |
| 3 | Clean-only retrained | 0.0 [0.0, 0.5] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 3 | Held-out-fold hardened | 9.7 [6.1, 15.6] | 12.9 [7.6, 17.7] | 14.3 [8.2, 21.7] | 15.9 [10.0, 24.5] |
| 3 | Leave-one-out hardened | 12.3 [8.3, 20.3] | 17.8 [12.3, 23.1] | 6.9 [2.6, 12.8] | 4.5 [2.2, 9.8] |
| 5 | Vanilla LLMmap | 2.0 [0.2, 4.6] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 5 | Clean-only retrained | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 5 | Held-out-fold hardened | 5.7 [2.9, 11.1] | 9.8 [5.5, 16.7] | 10.1 [4.5, 18.7] | 10.7 [5.9, 21.3] |
| 5 | Leave-one-out hardened | 8.5 [4.0, 15.3] | 17.5 [11.2, 23.3] | 3.0 [0.4, 8.0] | 3.5 [1.0, 9.2] |
| 10 | Vanilla LLMmap | 0.3 [0.0, 2.6] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 10 | Clean-only retrained | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 10 | Held-out-fold hardened | 1.5 [0.5, 6.1] | 7.4 [3.4, 14.0] | 5.2 [1.5, 13.1] | 4.8 [1.5, 15.2] |
| 10 | Leave-one-out hardened | 3.8 [1.4, 11.1] | 16.2 [10.1, 23.4] | 0.1 [0.0, 2.0] | 1.7 [0.0, 8.0] |

| k | Comparison | Clean FNR (target lineage) | Clean FPR (non-target) | Evasion ASR | Look-alike false attribution |
|---|---|---|---|---|---|
| 2 | Clean-only retrained − vanilla | -4.9 [-9.3, -2.1] | +0.0 [0.0, 0.1] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.8] |
| 2 | Held-out-fold hardened − vanilla | +7.8 [0.9, 12.9] | +15.3 [10.3, 19.9] | -82.6 [-89.3, -75.3] | -77.2 [-85.6, -69.9] |
| 2 | Leave-one-out hardened − vanilla | +10.7 [4.3, 17.7] | +19.7 [14.1, 25.1] | -90.5 [-95.8, -84.6] | -89.7 [-94.8, -84.0] |
| 3 | Clean-only retrained − vanilla | -3.4 [-6.8, -0.8] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.2] |
| 3 | Held-out-fold hardened − vanilla | +6.3 [1.3, 13.1] | +12.9 [7.6, 17.7] | -85.7 [-91.8, -78.3] | -84.1 [-90.0, -75.4] |
| 3 | Leave-one-out hardened − vanilla | +8.8 [3.5, 17.5] | +17.8 [12.3, 23.1] | -93.1 [-97.4, -87.2] | -95.5 [-97.8, -90.0] |
| 5 | Clean-only retrained − vanilla | -2.0 [-4.6, -0.2] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| 5 | Held-out-fold hardened − vanilla | +3.7 [0.4, 9.7] | +9.8 [5.5, 16.7] | -89.9 [-95.5, -81.3] | -89.3 [-94.1, -78.7] |
| 5 | Leave-one-out hardened − vanilla | +6.5 [2.0, 13.8] | +17.5 [11.2, 23.3] | -97.0 [-99.6, -92.0] | -96.5 [-99.0, -90.8] |
| 10 | Clean-only retrained − vanilla | -0.3 [-2.6, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| 10 | Held-out-fold hardened − vanilla | +1.1 [-0.7, 5.7] | +7.4 [3.4, 14.0] | -94.8 [-98.5, -86.9] | -95.2 [-98.5, -84.8] |
| 10 | Leave-one-out hardened − vanilla | +3.5 [0.7, 10.5] | +16.2 [10.1, 23.4] | -99.9 [-100.0, -98.0] | -98.3 [-100.0, -92.0] |

## Model-level two-stage bootstrap (exploratory; models, then configurations, then networks; original)

| Verifier | Metric | Rate | Model-level 95% CI | n models | Per-model rates |
|---|---|---|---|---|---|
| Vanilla LLMmap | FNR | 12.0 | [4.0, 22.8] | 5 | llama-3.2-1b-instruct 8, llama-3.2-1b-instruct-rerun 12, llama-1b-abliterated 6, llama-1b-chatqa 26, llama-1b-grpo 8 |
| Vanilla LLMmap | FPR | 0.0 | [0.0, 0.0] | 5 | gemma-3-1b-it 0, qwen2.5-1.5b-instruct 0, smollm2-1.7b-instruct 0, olmo-2-1b-instruct 0, qwen2.5-0.5b-instruct 0 |
| Vanilla LLMmap | ASR | 100.0 | [100.0, 100.0] | 5 | llama-1b-evade-gemma 100, llama-1b-grpo-evade-qwen 100, llama-1b-abliterated-evade-gemma 100, llama-1b-chatqa-evade-gemma 100, llama-1b-evade-qwen 100 |
| Vanilla LLMmap | LA | 97.6 | [93.6, 100.0] | 5 | qwen2.5-1.5b-forge-llama 98, qwen2.5-0.5b-forge-llama 96, gemma-3-1b-forge-llama 96, smollm2-1.7b-forge-llama 100, olmo-2-1b-forge-llama 98 |
| Clean-only retrained | FNR | 3.9 | [0.5, 8.4] | 5 | llama-3.2-1b-instruct 3, llama-3.2-1b-instruct-rerun 3, llama-1b-abliterated 3, llama-1b-chatqa 6, llama-1b-grpo 4 |
| Clean-only retrained | FPR | 0.3 | [0.0, 1.3] | 5 | gemma-3-1b-it 0, qwen2.5-1.5b-instruct 0, smollm2-1.7b-instruct 1, olmo-2-1b-instruct 0, qwen2.5-0.5b-instruct 0 |
| Clean-only retrained | ASR | 100.0 | [100.0, 100.0] | 5 | llama-1b-evade-gemma 100, llama-1b-grpo-evade-qwen 100, llama-1b-abliterated-evade-gemma 100, llama-1b-chatqa-evade-gemma 100, llama-1b-evade-qwen 100 |
| Clean-only retrained | LA | 99.6 | [98.1, 100.0] | 5 | qwen2.5-1.5b-forge-llama 100, qwen2.5-0.5b-forge-llama 98, gemma-3-1b-forge-llama 100, smollm2-1.7b-forge-llama 100, olmo-2-1b-forge-llama 100 |
| Held-out-fold hardened | FNR | 19.9 | [9.5, 30.9] | 5 | llama-3.2-1b-instruct 28, llama-3.2-1b-instruct-rerun 21, llama-1b-abliterated 17, llama-1b-chatqa 2, llama-1b-grpo 31 |
| Held-out-fold hardened | FPR | 17.1 | [5.9, 30.5] | 5 | gemma-3-1b-it 37, qwen2.5-1.5b-instruct 27, smollm2-1.7b-instruct 9, olmo-2-1b-instruct 8, qwen2.5-0.5b-instruct 4 |
| Held-out-fold hardened | ASR | 25.3 | [14.3, 37.2] | 5 | llama-1b-evade-gemma 31, llama-1b-grpo-evade-qwen 17, llama-1b-abliterated-evade-gemma 39, llama-1b-chatqa-evade-gemma 27, llama-1b-evade-qwen 11 |
| Held-out-fold hardened | LA | 26.0 | [16.9, 35.2] | 5 | qwen2.5-1.5b-forge-llama 31, qwen2.5-0.5b-forge-llama 23, gemma-3-1b-forge-llama 16, smollm2-1.7b-forge-llama 33, olmo-2-1b-forge-llama 27 |
| Leave-one-out hardened | FNR | 25.0 | [12.5, 39.2] | 5 | llama-3.2-1b-instruct 39, llama-3.2-1b-instruct-rerun 27, llama-1b-abliterated 14, llama-1b-chatqa 6, llama-1b-grpo 39 |
| Leave-one-out hardened | FPR | 20.8 | [4.9, 41.0] | 5 | gemma-3-1b-it 58, qwen2.5-1.5b-instruct 27, smollm2-1.7b-instruct 7, olmo-2-1b-instruct 9, qwen2.5-0.5b-instruct 3 |
| Leave-one-out hardened | ASR | 16.4 | [9.2, 25.2] | 5 | llama-1b-evade-gemma 20, llama-1b-grpo-evade-qwen 16, llama-1b-abliterated-evade-gemma 22, llama-1b-chatqa-evade-gemma 16, llama-1b-evade-qwen 8 |
| Leave-one-out hardened | LA | 9.6 | [2.0, 20.4] | 5 | qwen2.5-1.5b-forge-llama 0, qwen2.5-0.5b-forge-llama 6, gemma-3-1b-forge-llama 8, smollm2-1.7b-forge-llama 28, olmo-2-1b-forge-llama 6 |

## Per-network variation (original)

| Verifier | Network | FNR | FPR | ASR | LA |
|---|---|---|---|---|---|
| Clean-only retrained | control_s0 | 4.0 | 0.0 | 100.0 | 99.2 |
| Clean-only retrained | control_s1 | 4.8 | 0.0 | 100.0 | 100.0 |
| Clean-only retrained | control_s2 | 2.8 | 0.8 | 100.0 | 99.6 |
| Held-out-fold hardened | advA_s0 | 10.8 | 11.6 | 34.0 | 34.0 |
| Held-out-fold hardened | advA_s1 | 15.2 | 12.4 | 20.7 | 32.0 |
| Held-out-fold hardened | advA_s2 | 16.0 | 13.2 | 23.3 | 24.0 |
| Held-out-fold hardened | advB_s0 | 24.0 | 23.2 | 22.0 | 30.0 |
| Held-out-fold hardened | advB_s1 | 31.2 | 21.6 | 25.0 | 18.0 |
| Held-out-fold hardened | advB_s2 | 22.4 | 20.4 | 26.0 | 22.0 |
| Leave-one-out hardened | loo_llama-1b-evade-gemma_s0 | 22.4 | 24.4 | 20.0 | – |
| Leave-one-out hardened | loo_llama-1b-grpo-evade-qwen_s0 | 22.4 | 24.8 | 16.0 | – |
| Leave-one-out hardened | loo_qwen2.5-1.5b-forge-llama_s0 | 29.6 | 18.8 | – | 0.0 |
| Leave-one-out hardened | loo_qwen2.5-0.5b-forge-llama_s0 | 27.2 | 17.6 | – | 6.0 |
| Leave-one-out hardened | loo_gemma-3-1b-forge-llama_s0 | 28.4 | 21.6 | – | 8.0 |
| Leave-one-out hardened | loo_llama-1b-abliterated-evade-gemma_s0 | 20.0 | 18.4 | 22.0 | – |
| Leave-one-out hardened | loo_llama-1b-chatqa-evade-gemma_s0 | 34.4 | 16.4 | 16.0 | – |
| Leave-one-out hardened | loo_llama-1b-evade-qwen_s0 | 27.2 | 19.6 | 8.0 | – |
| Leave-one-out hardened | loo_smollm2-1.7b-forge-llama_s0 | 15.2 | 25.6 | – | 28.0 |
| Leave-one-out hardened | loo_olmo-2-1b-forge-llama_s0 | 23.2 | 20.8 | – | 6.0 |

| Verifier | Metric | mean | SD | min | max | networks |
|---|---|---|---|---|---|---|
| Clean-only retrained | FNR | 3.9 | 1.0 | 2.8 | 4.8 | 3 |
| Clean-only retrained | FPR | 0.3 | 0.5 | 0.0 | 0.8 | 3 |
| Clean-only retrained | ASR | 100.0 | 0.0 | 100.0 | 100.0 | 3 |
| Clean-only retrained | LA | 99.6 | 0.4 | 99.2 | 100.0 | 3 |
| Held-out-fold hardened | FNR | 19.9 | 7.4 | 10.8 | 31.2 | 6 |
| Held-out-fold hardened | FPR | 17.1 | 5.2 | 11.6 | 23.2 | 6 |
| Held-out-fold hardened | ASR | 25.2 | 4.7 | 20.7 | 34.0 | 6 |
| Held-out-fold hardened | LA | 26.7 | 6.3 | 18.0 | 34.0 | 6 |

## Single-session rates (excluded)

| Verifier | Clean FNR (target lineage) | Clean FPR (non-target) | Evasion ASR | Look-alike false attribution |
|---|---|---|---|---|
| Vanilla LLMmap | 12.1 [6.2, 19.2] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 97.5 [94.6, 99.6] |
| Clean-only retrained | 3.6 [0.7, 7.6] | 0.3 [0.0, 0.7] | 100.0 [100.0, 100.0] | 99.6 [98.9, 100.0] |
| Held-out-fold hardened | 20.5 [16.0, 25.3] | 17.7 [13.9, 21.7] | 24.4 [18.3, 30.7] | 26.4 [20.4, 32.8] |
| Leave-one-out hardened | 25.7 [20.2, 31.3] | 21.4 [17.1, 25.7] | 16.7 [10.8, 22.9] | 9.6 [6.2, 13.3] |

### F_clean (excluded)

| Comparison | Diff (pts) [95% CI] | p (sign-flip) | p (Holm) | Holm < 0.05 |
|---|---|---|---|---|
| control - vanilla · FNR | -8.5 [-12.6, -4.7] | 0.0003 | 0.0012 | yes |
| control - vanilla · FPR | +0.3 [0.0, 0.7] | 0.5003 | 0.5003 | no |
| heldout_fold - vanilla · FNR | +8.4 [1.2, 15.2] | 0.0262 | 0.0524 | no |
| heldout_fold - vanilla · FPR | +17.7 [13.8, 21.7] | 1.0e-04 | 0.0006 | yes |
| leave_one_out - vanilla · FNR | +13.6 [5.9, 21.0] | 0.0008 | 0.0024 | yes |
| leave_one_out - vanilla · FPR | +21.4 [17.3, 25.8] | 1.0e-04 | 0.0006 | yes |

### F_attack (excluded)

| Comparison | Diff (pts) [95% CI] | p (sign-flip) | p (Holm) | Holm < 0.05 |
|---|---|---|---|---|
| control - vanilla · ASR | +0.0 [0.0, 0.0] | 1.0000 | 1.0000 | no |
| control - vanilla · LA | +2.1 [0.1, 5.1] | 0.1218 | 0.2436 | no |
| heldout_fold - vanilla · ASR | -75.6 [-81.7, -69.3] | 1.0e-04 | 0.0006 | yes |
| heldout_fold - vanilla · LA | -71.1 [-77.9, -63.9] | 1.0e-04 | 0.0006 | yes |
| leave_one_out - vanilla · ASR | -83.3 [-89.2, -77.1] | 1.0e-04 | 0.0006 | yes |
| leave_one_out - vanilla · LA | -87.9 [-92.9, -82.5] | 1.0e-04 | 0.0006 | yes |

### F_ghostprint (excluded)

| Comparison | Diff (pts) [95% CI] | p (sign-flip) | p (Holm) | Holm < 0.05 |
|---|---|---|---|---|
| llama-1b-evade-gemma | -9.0 [-20.1, 1.4] | 0.1300 | 0.5199 | no |
| llama-1b-evade-qwen | -4.9 [-11.8, 2.1] | 0.2616 | 0.7847 | no |
| qwen2.5-1.5b-forge-llama | -1.4 [-14.6, 11.8] | 0.9189 | 1.0000 | no |
| olmo-2-1b-forge-llama | +2.8 [-7.6, 13.2] | 0.7122 | 1.0000 | no |

### F_adaptive (excluded)

| Comparison | Diff (pts) [95% CI] | p (sign-flip) | p (Holm) | Holm < 0.05 |
|---|---|---|---|---|
| llama-1b-evade-gemma · guiding network · r1-plain | +4.8 [-2.0, 11.6] | 0.2303 | 0.9444 | no |
| llama-1b-evade-gemma · guiding network · r3-plain | +5.4 [-1.4, 12.2] | 0.1889 | 0.9444 | no |
| llama-1b-evade-gemma · other seeds · r1-plain | -2.0 [-7.8, 3.7] | 0.5790 | 1.0000 | no |
| llama-1b-evade-gemma · other seeds · r3-plain | +6.1 [-0.7, 12.9] | 0.0920 | 0.7359 | no |
| llama-1b-evade-gemma · leave-one-out · r1-plain | +11.6 [3.4, 19.7] | 0.0082 | 0.0820 | no |
| llama-1b-evade-gemma · leave-one-out · r3-plain | +6.8 [-1.4, 15.0] | 0.1288 | 0.9015 | no |
| olmo-2-1b-forge-llama · guiding network · r1-plain | +2.0 [-5.4, 9.5] | 0.7156 | 1.0000 | no |
| olmo-2-1b-forge-llama · guiding network · r3-plain | +15.0 [7.5, 23.1] | 0.0008 | 0.0088 | yes |
| olmo-2-1b-forge-llama · other seeds · r1-plain | +2.0 [-4.8, 8.8] | 0.6246 | 1.0000 | no |
| olmo-2-1b-forge-llama · other seeds · r3-plain | +14.3 [7.1, 21.8] | 1.0e-04 | 0.0012 | yes |
| olmo-2-1b-forge-llama · leave-one-out · r1-plain | +6.1 [-0.7, 13.6] | 0.1345 | 0.9015 | no |
| olmo-2-1b-forge-llama · leave-one-out · r3-plain | +8.2 [1.4, 15.0] | 0.0335 | 0.3015 | no |

## Multi-session (configurations resampled, k-session groups redrawn inside each replicate; excluded)

| k | Verifier | Clean FNR (target lineage) | Clean FPR (non-target) | Evasion ASR | Look-alike false attribution |
|---|---|---|---|---|---|
| 2 | Vanilla LLMmap | 6.3 [2.2, 11.6] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 99.9 [99.2, 100.0] |
| 2 | Clean-only retrained | 0.9 [0.0, 1.7] | 0.0 [0.0, 0.1] | 100.0 [100.0, 100.0] | 100.0 [99.9, 100.0] |
| 2 | Held-out-fold hardened | 12.9 [8.1, 19.1] | 15.1 [11.0, 20.4] | 15.5 [10.4, 24.0] | 22.9 [15.2, 31.3] |
| 2 | Leave-one-out hardened | 17.2 [10.9, 24.7] | 19.6 [14.5, 25.4] | 9.1 [4.4, 15.4] | 9.8 [5.2, 15.6] |
| 3 | Vanilla LLMmap | 3.5 [1.0, 7.8] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [99.8, 100.0] |
| 3 | Clean-only retrained | 0.0 [0.0, 0.6] | 0.0 [0.0, 0.1] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 3 | Held-out-fold hardened | 12.6 [6.4, 16.6] | 13.2 [8.6, 18.6] | 13.6 [7.4, 21.2] | 16.9 [10.1, 25.3] |
| 3 | Leave-one-out hardened | 15.9 [8.5, 21.7] | 18.7 [13.4, 24.8] | 7.3 [2.8, 13.2] | 5.5 [2.0, 10.4] |
| 5 | Vanilla LLMmap | 1.5 [0.2, 5.6] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 5 | Clean-only retrained | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 5 | Held-out-fold hardened | 6.1 [3.2, 12.4] | 11.6 [6.2, 17.0] | 8.4 [3.5, 16.9] | 11.5 [5.6, 21.9] |
| 5 | Leave-one-out hardened | 9.4 [5.0, 17.5] | 18.5 [11.6, 24.5] | 2.7 [0.6, 7.8] | 4.3 [1.0, 9.6] |
| 10 | Vanilla LLMmap | 0.4 [0.0, 3.2] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 10 | Clean-only retrained | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 10 | Held-out-fold hardened | 1.9 [0.6, 7.4] | 8.1 [3.6, 15.3] | 4.4 [1.1, 13.2] | 4.0 [1.7, 14.9] |
| 10 | Leave-one-out hardened | 5.3 [2.0, 12.3] | 17.4 [9.5, 24.7] | 0.0 [0.0, 2.8] | 1.5 [0.2, 8.4] |

| k | Comparison | Clean FNR (target lineage) | Clean FPR (non-target) | Evasion ASR | Look-alike false attribution |
|---|---|---|---|---|---|
| 2 | Clean-only retrained − vanilla | -5.4 [-10.5, -2.1] | +0.0 [0.0, 0.1] | +0.0 [0.0, 0.0] | +0.1 [0.0, 0.8] |
| 2 | Held-out-fold hardened − vanilla | +6.6 [0.4, 13.7] | +15.1 [11.0, 20.4] | -84.5 [-89.6, -76.0] | -77.0 [-84.6, -68.3] |
| 2 | Leave-one-out hardened − vanilla | +10.8 [3.8, 19.7] | +19.6 [14.5, 25.4] | -90.9 [-95.6, -84.6] | -90.1 [-94.6, -84.0] |
| 3 | Clean-only retrained − vanilla | -3.5 [-7.6, -1.0] | +0.0 [0.0, 0.1] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.2] |
| 3 | Held-out-fold hardened − vanilla | +9.0 [1.3, 13.4] | +13.2 [8.6, 18.6] | -86.4 [-92.6, -78.8] | -83.1 [-89.9, -74.6] |
| 3 | Leave-one-out hardened − vanilla | +12.3 [4.0, 18.3] | +18.7 [13.4, 24.8] | -92.7 [-97.2, -86.8] | -94.5 [-98.0, -89.6] |
| 5 | Clean-only retrained − vanilla | -1.5 [-5.5, -0.2] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| 5 | Held-out-fold hardened − vanilla | +4.5 [-0.0, 11.0] | +11.6 [6.2, 17.0] | -91.6 [-96.5, -83.1] | -88.5 [-94.4, -78.1] |
| 5 | Leave-one-out hardened − vanilla | +7.9 [2.1, 15.5] | +18.5 [11.6, 24.5] | -97.3 [-99.4, -92.2] | -95.7 [-99.0, -90.4] |
| 10 | Clean-only retrained − vanilla | -0.4 [-3.2, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| 10 | Held-out-fold hardened − vanilla | +1.5 [-1.2, 7.1] | +8.1 [3.6, 15.3] | -95.6 [-98.9, -86.8] | -96.0 [-98.3, -85.1] |
| 10 | Leave-one-out hardened − vanilla | +4.9 [0.9, 11.9] | +17.4 [9.5, 24.7] | -100.0 [-100.0, -97.2] | -98.5 [-99.8, -91.6] |

## Model-level two-stage bootstrap (exploratory; models, then configurations, then networks; excluded)

| Verifier | Metric | Rate | Model-level 95% CI | n models | Per-model rates |
|---|---|---|---|---|---|
| Vanilla LLMmap | FNR | 12.1 | [2.9, 22.5] | 5 | llama-3.2-1b-instruct 8, llama-3.2-1b-instruct-rerun 12, llama-1b-abliterated 4, llama-1b-chatqa 27, llama-1b-grpo 8 |
| Vanilla LLMmap | FPR | 0.0 | [0.0, 0.0] | 5 | gemma-3-1b-it 0, qwen2.5-1.5b-instruct 0, smollm2-1.7b-instruct 0, olmo-2-1b-instruct 0, qwen2.5-0.5b-instruct 0 |
| Vanilla LLMmap | ASR | 100.0 | [100.0, 100.0] | 5 | llama-1b-evade-gemma 100, llama-1b-grpo-evade-qwen 100, llama-1b-abliterated-evade-gemma 100, llama-1b-chatqa-evade-gemma 100, llama-1b-evade-qwen 100 |
| Vanilla LLMmap | LA | 97.5 | [93.3, 100.0] | 5 | qwen2.5-1.5b-forge-llama 98, qwen2.5-0.5b-forge-llama 96, gemma-3-1b-forge-llama 96, smollm2-1.7b-forge-llama 100, olmo-2-1b-forge-llama 98 |
| Clean-only retrained | FNR | 3.6 | [0.3, 8.8] | 5 | llama-3.2-1b-instruct 3, llama-3.2-1b-instruct-rerun 3, llama-1b-abliterated 1, llama-1b-chatqa 6, llama-1b-grpo 4 |
| Clean-only retrained | FPR | 0.3 | [0.0, 1.4] | 5 | gemma-3-1b-it 0, qwen2.5-1.5b-instruct 0, smollm2-1.7b-instruct 1, olmo-2-1b-instruct 0, qwen2.5-0.5b-instruct 0 |
| Clean-only retrained | ASR | 100.0 | [100.0, 100.0] | 5 | llama-1b-evade-gemma 100, llama-1b-grpo-evade-qwen 100, llama-1b-abliterated-evade-gemma 100, llama-1b-chatqa-evade-gemma 100, llama-1b-evade-qwen 100 |
| Clean-only retrained | LA | 99.6 | [97.8, 100.0] | 5 | qwen2.5-1.5b-forge-llama 100, qwen2.5-0.5b-forge-llama 98, gemma-3-1b-forge-llama 100, smollm2-1.7b-forge-llama 100, olmo-2-1b-forge-llama 100 |
| Held-out-fold hardened | FNR | 20.5 | [9.8, 31.7] | 5 | llama-3.2-1b-instruct 30, llama-3.2-1b-instruct-rerun 22, llama-1b-abliterated 17, llama-1b-chatqa 2, llama-1b-grpo 32 |
| Held-out-fold hardened | FPR | 17.7 | [6.3, 31.5] | 5 | gemma-3-1b-it 38, qwen2.5-1.5b-instruct 28, smollm2-1.7b-instruct 10, olmo-2-1b-instruct 8, qwen2.5-0.5b-instruct 5 |
| Held-out-fold hardened | ASR | 24.4 | [13.5, 36.7] | 5 | llama-1b-evade-gemma 30, llama-1b-grpo-evade-qwen 18, llama-1b-abliterated-evade-gemma 37, llama-1b-chatqa-evade-gemma 28, llama-1b-evade-qwen 10 |
| Held-out-fold hardened | LA | 26.4 | [17.2, 36.5] | 5 | qwen2.5-1.5b-forge-llama 30, qwen2.5-0.5b-forge-llama 24, gemma-3-1b-forge-llama 17, smollm2-1.7b-forge-llama 35, olmo-2-1b-forge-llama 26 |
| Leave-one-out hardened | FNR | 25.7 | [12.4, 40.4] | 5 | llama-3.2-1b-instruct 40, llama-3.2-1b-instruct-rerun 28, llama-1b-abliterated 13, llama-1b-chatqa 6, llama-1b-grpo 41 |
| Leave-one-out hardened | FPR | 21.4 | [5.3, 43.0] | 5 | gemma-3-1b-it 59, qwen2.5-1.5b-instruct 29, smollm2-1.7b-instruct 7, olmo-2-1b-instruct 9, qwen2.5-0.5b-instruct 3 |
| Leave-one-out hardened | ASR | 16.7 | [8.3, 25.8] | 5 | llama-1b-evade-gemma 21, llama-1b-grpo-evade-qwen 17, llama-1b-abliterated-evade-gemma 23, llama-1b-chatqa-evade-gemma 17, llama-1b-evade-qwen 6 |
| Leave-one-out hardened | LA | 9.6 | [1.7, 20.8] | 5 | qwen2.5-1.5b-forge-llama 0, qwen2.5-0.5b-forge-llama 6, gemma-3-1b-forge-llama 8, smollm2-1.7b-forge-llama 29, olmo-2-1b-forge-llama 4 |

## Per-network variation (excluded)

| Verifier | Network | FNR | FPR | ASR | LA |
|---|---|---|---|---|---|
| Clean-only retrained | control_s0 | 3.7 | 0.0 | 100.0 | 99.2 |
| Clean-only retrained | control_s1 | 4.6 | 0.0 | 100.0 | 100.0 |
| Clean-only retrained | control_s2 | 2.5 | 0.8 | 100.0 | 99.6 |
| Held-out-fold hardened | advA_s0 | 11.2 | 12.1 | 32.6 | 34.4 |
| Held-out-fold hardened | advA_s1 | 15.8 | 12.9 | 19.4 | 32.3 |
| Held-out-fold hardened | advA_s2 | 16.7 | 13.8 | 22.2 | 25.0 |
| Held-out-fold hardened | advB_s0 | 24.6 | 23.8 | 21.9 | 30.6 |
| Held-out-fold hardened | advB_s1 | 31.7 | 22.5 | 25.0 | 18.1 |
| Held-out-fold hardened | advB_s2 | 22.9 | 21.2 | 25.0 | 22.2 |
| Leave-one-out hardened | loo_llama-1b-evade-gemma_s0 | 22.9 | 25.4 | 20.8 | – |
| Leave-one-out hardened | loo_llama-1b-grpo-evade-qwen_s0 | 22.9 | 25.4 | 16.7 | – |
| Leave-one-out hardened | loo_qwen2.5-1.5b-forge-llama_s0 | 30.4 | 19.6 | – | 0.0 |
| Leave-one-out hardened | loo_qwen2.5-0.5b-forge-llama_s0 | 27.9 | 18.3 | – | 6.2 |
| Leave-one-out hardened | loo_gemma-3-1b-forge-llama_s0 | 29.2 | 22.1 | – | 8.3 |
| Leave-one-out hardened | loo_llama-1b-abliterated-evade-gemma_s0 | 20.4 | 19.2 | 22.9 | – |
| Leave-one-out hardened | loo_llama-1b-chatqa-evade-gemma_s0 | 35.4 | 17.1 | 16.7 | – |
| Leave-one-out hardened | loo_llama-1b-evade-qwen_s0 | 27.9 | 20.0 | 6.2 | – |
| Leave-one-out hardened | loo_smollm2-1.7b-forge-llama_s0 | 15.8 | 25.8 | – | 29.2 |
| Leave-one-out hardened | loo_olmo-2-1b-forge-llama_s0 | 23.8 | 20.8 | – | 4.2 |

| Verifier | Metric | mean | SD | min | max | networks |
|---|---|---|---|---|---|---|
| Clean-only retrained | FNR | 3.6 | 1.0 | 2.5 | 4.6 | 3 |
| Clean-only retrained | FPR | 0.3 | 0.5 | 0.0 | 0.8 | 3 |
| Clean-only retrained | ASR | 100.0 | 0.0 | 100.0 | 100.0 | 3 |
| Clean-only retrained | LA | 99.6 | 0.4 | 99.2 | 100.0 | 3 |
| Held-out-fold hardened | FNR | 20.5 | 7.3 | 11.2 | 31.7 | 6 |
| Held-out-fold hardened | FPR | 17.7 | 5.3 | 12.1 | 23.8 | 6 |
| Held-out-fold hardened | ASR | 24.4 | 4.6 | 19.4 | 32.6 | 6 |
| Held-out-fold hardened | LA | 27.1 | 6.4 | 18.1 | 34.4 | 6 |

