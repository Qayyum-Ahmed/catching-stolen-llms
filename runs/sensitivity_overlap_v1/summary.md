# Sensitivity analysis: excluding evaluation configurations that match a training configuration

Script: `analysis_sensitivity_overlap.py`. Raw numbers: `results.json`, `agg_original.json`, `agg_excluded.json`.
Excluded: standard 50-session evaluations {25, 31} (rewriting uses confs 0-29, so only 25); 150-session adaptive evaluation {25, 31, 120}.
Reproduction check: re-running the original multi-session code matched all 4828 saved rows exactly (max difference 0.0).
No existing artifact was modified and no network was retrained.

## Overlaps (exact match on every field)

| Training side | Evaluation side | Training role |
|---|---|---|
| detector conf 20 | standard 31 (= adaptive 31), greedy decoding | detector validation (early stopping) |
| attack-training conf 12 | standard 25 (= adaptive 25) | teacher data for the 4 first-round attack models |
| detector conf 12 = attack-training conf 75 | adaptive 120 | detector training and attack training |
| detector conf 24 = attack-training conf 8 | none | train-train only |

All are 'bare' configurations (no system prompt, CoT or RAG) that LLMmap's pool split cannot separate.

## Multi-session metrics (%; original -> excluded)

### baseline

| metric | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| clean accuracy | 94.0 -> 94.0 | 98.4 -> 98.2 | 99.3 -> 99.0 | 99.9 -> 99.9 |
| FNR, clean target-derived models | 12.0 -> 12.1 | 3.1 -> 3.7 | 1.3 -> 2.1 | 0.3 -> 0.3 |
| FPR, clean non-target models | 0.0 -> 0.0 | 0.0 -> 0.0 | 0.0 -> 0.0 | 0.0 -> 0.0 |
| evasion ASR | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| look-alike false attribution | 97.6 -> 97.5 | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| GhostPrint-guided ASR | 98.5 -> 98.4 | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| adaptive GhostPrint (1 round) ASR | 98.5 -> 98.4 | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| rewritten target-derived missed | 74.2 -> 73.3 | 76.5 -> 74.8 | 75.5 -> 74.8 | 67.8 -> 66.7 |
| rewritten non-target called target | 0.0 -> 0.0 | 0.0 -> 0.0 | 0.0 -> 0.0 | 0.0 -> 0.0 |

### control

| metric | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| clean accuracy | 97.9 -> 98.1 | 99.9 -> 99.9 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| FNR, clean target-derived models | 3.9 -> 3.6 | 0.1 -> 0.1 | 0.0 -> 0.0 | 0.0 -> 0.0 |
| FPR, clean non-target models | 0.3 -> 0.3 | 0.0 -> 0.0 | 0.0 -> 0.0 | 0.0 -> 0.0 |
| evasion ASR | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| look-alike false attribution | 99.6 -> 99.6 | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| GhostPrint-guided ASR | 99.3 -> 99.3 | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| adaptive GhostPrint (1 round) ASR | 99.5 -> 99.5 | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| rewritten target-derived missed | 40.3 -> 40.2 | 27.3 -> 27.2 | 19.1 -> 19.1 | 14.7 -> 15.2 |
| rewritten non-target called target | 11.1 -> 11.2 | 8.0 -> 8.2 | 7.0 -> 7.3 | 7.7 -> 8.0 |

### adv (held-out fold)

| metric | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| clean accuracy | 81.5 -> 80.9 | 88.5 -> 87.8 | 92.2 -> 91.9 | 95.5 -> 94.9 |
| FNR, clean target-derived models | 19.9 -> 20.5 | 10.5 -> 11.1 | 5.7 -> 5.7 | 1.7 -> 2.0 |
| FPR, clean non-target models | 17.1 -> 17.7 | 12.5 -> 13.4 | 9.9 -> 10.5 | 7.3 -> 8.2 |
| evasion ASR | 25.3 -> 24.4 | 13.7 -> 13.7 | 10.0 -> 8.4 | 5.0 -> 4.2 |
| look-alike false attribution | 26.0 -> 26.4 | 16.4 -> 16.8 | 11.5 -> 11.1 | 4.2 -> 4.4 |
| GhostPrint-guided ASR | 21.0 -> 20.8 | 14.4 -> 12.6 | 10.5 -> 9.6 | 5.1 -> 4.9 |
| adaptive GhostPrint (1 round) ASR | 23.7 -> 23.8 | 16.4 -> 15.9 | 12.1 -> 12.1 | 6.4 -> 6.6 |
| rewritten target-derived missed | 51.1 -> 51.1 | 44.0 -> 44.3 | 37.9 -> 38.1 | 34.2 -> 35.3 |
| rewritten non-target called target | 34.3 -> 35.2 | 36.4 -> 36.8 | 36.9 -> 38.6 | 42.6 -> 44.1 |

### loo

| metric | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| clean accuracy | 77.1 -> 76.5 | 84.4 -> 83.5 | 87.4 -> 86.4 | 89.9 -> 88.9 |
| FNR, clean target-derived models | 25.0 -> 25.7 | 13.3 -> 14.1 | 8.4 -> 9.6 | 4.0 -> 5.2 |
| FPR, clean non-target models | 20.8 -> 21.4 | 17.8 -> 18.9 | 16.8 -> 17.6 | 16.2 -> 17.1 |
| evasion ASR | 16.4 -> 16.7 | 8.0 -> 5.9 | 2.3 -> 2.5 | 0.0 -> 0.0 |
| look-alike false attribution | 9.6 -> 9.6 | 4.7 -> 5.9 | 3.4 -> 3.3 | 2.2 -> 2.3 |
| GhostPrint-guided ASR | 7.5 -> 7.8 | 2.5 -> 2.2 | 0.7 -> 0.5 | 0.0 -> 0.0 |
| adaptive GhostPrint (1 round) ASR | 16.5 -> 16.1 | 9.5 -> 9.2 | 6.8 -> 4.8 | 3.3 -> 2.0 |
| rewritten target-derived missed | 68.0 -> 68.4 | 70.5 -> 70.7 | 68.9 -> 69.5 | 69.1 -> 69.3 |
| rewritten non-target called target | 26.8 -> 27.8 | 24.9 -> 26.0 | 24.1 -> 24.9 | 24.6 -> 25.6 |

### adv + rewrite-aware (new)

| metric | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| clean accuracy | 81.9 -> 81.3 | 89.9 -> 89.1 | 92.5 -> 91.5 | 94.5 -> 94.0 |
| FNR, clean target-derived models | 17.2 -> 17.7 | 6.7 -> 7.1 | 3.2 -> 3.5 | 0.9 -> 1.1 |
| FPR, clean non-target models | 19.0 -> 19.7 | 13.5 -> 14.7 | 11.7 -> 13.5 | 10.1 -> 10.9 |
| evasion ASR | 18.7 -> 17.6 | 7.4 -> 6.5 | 3.9 -> 2.6 | 0.7 -> 0.5 |
| look-alike false attribution | 35.0 -> 35.4 | 33.9 -> 33.0 | 31.7 -> 32.0 | 29.6 -> 29.1 |
| GhostPrint-guided ASR | 27.3 -> 27.1 | 24.1 -> 23.9 | 24.4 -> 24.3 | 23.2 -> 22.8 |
| adaptive GhostPrint (1 round) ASR | 30.6 -> 30.6 | 26.2 -> 26.4 | 25.5 -> 25.0 | 23.4 -> 23.6 |
| rewritten target-derived missed | 46.5 -> 45.5 | 31.2 -> 29.7 | 26.1 -> 25.5 | 17.6 -> 16.6 |
| rewritten non-target called target | 40.2 -> 41.2 | 43.5 -> 44.4 | 45.2 -> 46.4 | 49.4 -> 50.5 |

## Clean errors at k = 1 with 95% bootstrap CIs

| verifier | condition | sessions | FNR | FPR |
|---|---|---|---|---|
| baseline | original | 50 | 12.0 [6.4, 18.8] | 0.0 [0.0, 0.0] |
| baseline | excluded | 48 | 12.1 [6.2, 18.8] | 0.0 [0.0, 0.0] |
| control | original | 50 | 3.9 [1.1, 7.7] | 0.3 [0.0, 0.7] |
| control | excluded | 48 | 3.6 [0.8, 7.9] | 0.3 [0.0, 0.7] |
| adv (held-out fold) | original | 50 | 19.9 [15.7, 24.5] | 17.1 [13.3, 21.3] |
| adv (held-out fold) | excluded | 48 | 20.5 [15.9, 25.3] | 17.7 [13.7, 21.9] |
| loo | original | 50 | 25.0 [19.4, 30.7] | 20.8 [16.9, 24.8] |
| loo | excluded | 48 | 25.7 [20.3, 31.1] | 21.4 [17.3, 25.7] |

| comparison | original | excluded |
|---|---|---|
| adv (held-out fold) − vanilla, error (pts) | +12.5 [+9.1, +15.9], p=0.000 | +13.1 [+9.5, +16.5], p=0.000 |
| loo − vanilla, error (pts) | +16.9 [+12.9, +21.0], p=0.000 | +17.5 [+13.7, +21.3], p=0.000 |
| control − vanilla, error (pts) | -3.9 [-5.9, -2.1], p=1.000 | -4.1 [-6.2, -2.2], p=1.000 |

## Probe-tuning vs + GhostPrint selection (held-out-fold, k = 1)

| attack | original: diff [CI], p | excluded: diff [CI], p |
|---|---|---|
| llama-1b-evade-gemma | -9.3 [-25.3, +6.0], p=0.291 | -9.0 [-24.3, +6.2], p=0.290 |
| llama-1b-evade-qwen | -6.7 [-16.0, +2.0], p=0.201 | -4.9 [-13.2, +3.5], p=0.330 |
| qwen2.5-1.5b-forge-llama | -1.3 [-16.7, +14.7], p=0.929 | -1.4 [-16.7, +13.9], p=0.923 |
| olmo-2-1b-forge-llama | +1.3 [-14.7, +18.0], p=0.946 | +2.8 [-13.9, +19.4], p=0.812 |

## Adaptive GhostPrint, 3 rounds − plain (paired; 150 -> 147 sessions)

| attack | scoring network | original: diff [CI], p | excluded: diff [CI], p |
|---|---|---|---|
| llama-1b-evade-gemma | attacked network (white-box) | +6.0 [-0.7, +13.3], p=0.134 | +5.4 [-1.4, +12.2], p=0.181 |
| llama-1b-evade-gemma | other seeds (transfer) | +6.7 [+0.0, +13.0], p=0.066 | +6.1 [-0.3, +12.9], p=0.100 |
| llama-1b-evade-gemma | leave-one-out (transfer) | +7.3 [+0.0, +15.3], p=0.103 | +6.8 [-0.7, +15.0], p=0.138 |
| olmo-2-1b-forge-llama | attacked network (white-box) | +14.0 [+6.7, +22.0], p=0.001 | +15.0 [+7.5, +23.1], p=0.001 |
| olmo-2-1b-forge-llama | other seeds (transfer) | +13.7 [+6.3, +20.7], p=0.000 | +14.3 [+7.1, +21.4], p=0.000 |
| olmo-2-1b-forge-llama | leave-one-out (transfer) | +7.3 [+0.7, +14.0], p=0.063 | +8.2 [+1.4, +15.0], p=0.034 |

Llama→Gemma, 1 round − plain on the leave-one-out network: +13.3 (p=0.002) -> +11.6 (p=0.008).

## Conclusion

No conclusion changes. All changes are at most about 2 points; every significant result stays significant and every
non-significant result stays non-significant, except one borderline transfer comparison (OLMo, 3 rounds − plain on the
leave-one-out network: p = 0.063 -> 0.034), which was borderline before and is borderline after.
Excluding the overlapping sessions makes the hardened networks' clean errors slightly worse (about +0.6 pts) and evasion
success slightly lower, consistent with the overlaps having mildly favoured both the detector (conf 31 seen in validation)
and the first-round attack models (conf 25 in their training data); both effects are small relative to the CIs.
