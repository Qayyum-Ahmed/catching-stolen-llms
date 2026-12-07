# Feedback analyses (no new training)

Scripts: `scratch_feedback.py`, `scratch_feedback2.py`. Raw numbers: `results.json`, `results2.json`.
CIs are 95% session-bootstrap intervals; p-values are permutation tests.

## A. Why clean accuracy drops (slide 15), 1 session

| Network | Clean accuracy | Llama family missed (false negatives) | Honest unrelated models called Llama (false positives) |
|---|---|---|---|
| Original LLMmap | 94.0% [90.6, 96.8] | 12.0% [6.4, 18.8] (mostly ChatQA, 26%) | **0.0%** |
| Hardened, held-out fold (6 nets) | 81.5% [78.7, 84.3] | 19.9% [15.6, 24.8] | **17.1% [13.2, 21.0]** |
| Hardened, leave-one-out (10 nets) | 77.1% [73.6, 80.3] | 25.0% [19.8, 30.3] | **20.8% [16.8, 25.4]** |

- The drop is significant: +12.5 points error for held-out-fold networks [9.1, 15.9], p < 0.001; +16.9 [13.2, 21.0] for leave-one-out.
- The new errors are false accusations concentrated on the families we used as disguises: honest Gemma (37% held-out fold, 58% leave-one-out) and Qwen-1.5B (27%). SmolLM2, OLMo and Qwen-0.5B stay at 3–9%.

## B. Errors vs number of averaged sessions k

| k | Original: FN / FP | Held-out fold: FN / FP | Leave-one-out: FN / FP |
|---|---|---|---|
| 1 | 12.0 / 0.0 | 19.9 / 17.1 | 25.0 / 20.8 |
| 3 | 3.1 / 0.0 | 10.5 / 12.5 | 13.3 / 17.8 |
| 5 | 1.3 / 0.0 | 5.7 / 9.9 | 8.4 / 16.8 |
| 10 | 0.3 / 0.0 | 1.7 / **7.3** | 4.0 / **16.2** |

Averaging removes missed Llama copies (random errors) but not false accusations (a systematic bias toward
calling Gemma/Qwen "Llama"). "95% honest models recognized at 10 sessions" hides a 7–16% false-accusation rate.

## C. Slide 18: our disguise vs + GhostPrint step (held-out fold, 1 session, 50 sessions per arm)

| Disguise | Ours | + GhostPrint | Difference [95% CI] | p |
|---|---|---|---|---|
| Llama → Gemma | 31.3% | 22.0% | −9.3 [−24.7, +5.3] | 0.29 |
| Llama → Qwen | 11.3% | 4.7% | −6.7 [−15.3, +2.7] | 0.20 |
| Qwen-1.5B → Llama | 30.7% | 29.3% | −1.3 [−17.3, +13.3] | 0.93 |
| OLMo → Llama | 26.7% | 28.0% | +1.3 [−14.0, +17.3] | 0.93 |

None significant: GhostPrint's step has no measurable effect on our hardened network (with 50 sessions,
only differences above ~15 points would show).

## C2. Slide 19: adaptive rounds vs plain disguise (paired, same 150 sessions)

| Disguise / defender | Plain | 1 round | 3 rounds | 3 rounds − plain [CI], p |
|---|---|---|---|---|
| Llama → Gemma / net it attacked | 19.3 | 24.7 | 25.3 | +6.0 [−0.7, 13.3], p = 0.13 |
| Llama → Gemma / other seeds | 23.0 | 21.7 | 29.7 | +6.7 [0.0, 13.3], p = 0.07 |
| Llama → Gemma / trained on 9 | 18.7 | 32.0 | 26.0 | +7.3 [−0.7, 15.3], p = 0.10 (1 round: +13.3, p = 0.003) |
| OLMo → Llama / net it attacked | 23.3 | 24.7 | 37.3 | **+14.0 [6.0, 22.0], p = 0.001** |
| OLMo → Llama / other seeds | 20.3 | 22.3 | 34.0 | **+13.7 [6.7, 20.7], p < 0.001** |
| OLMo → Llama / trained on 9 | 8.7 | 14.0 | 16.0 | +7.3 [0.0, 14.7], p = 0.06 |

The adaptive forgery gain is real (white-box and same-recipe black-box). The evasion gains are within noise.

## D. Surrogate or mimic? (forgers' answers to 200 general WildBench prompts)

Inconclusive. Neither e5 similarity nor phrasing overlap separates a genuine Llama fine-tune from an unrelated
model on general prompts (word 4-gram overlap with Llama: abliterated Llama child 6.1%, unrelated SmolLM2 10.8%;
e5 cosine: child 0.88, unrelated Qwen 0.93), so these measures cannot decide whether the forgers became Llama
surrogates. The SmolLM2 forger stays closer to its own base (17.6% vs 10.9% overlap with Llama); the Qwen forger
is equally close to both. A proper answer needs the distillation experiment.

## E. Cost of hardening (slide 13)

Each hardened network retrains in 6–10 minutes on a laptop GPU (Apple MPS; 17 networks, 367–615 s), on top of
building the disguised training models (one LoRA run each). The verifier's extra cost for averaging is k × 8 queries.
