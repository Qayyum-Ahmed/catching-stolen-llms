# Overnight results (2026-12-07 23:30 – 2026-12-08 01:30 EST)

Starting point: `Qayyum-Ahmed/catching-stolen-llms` commit `f2f541c`; experiments run in the working copy
`derivation-fp/` (same code; LLMmap path `../LLMmap`). Hardware: Apple M5, 16 GB, macOS 26.6, PyTorch 2.7.1 (MPS),
transformers 4.51.3, Python 3.11.18 (`runs/overnight_meta/environment.txt`). One dependency added: `protobuf 7.36.2`
(needed to load the h2o-danube3 tokenizer; see Task 4).

Conventions: k = number of sessions averaged; "conditional" CIs resample prompt configurations with the evaluated models
and networks fixed; p-values are two-sided paired sign-flip permutation tests with (b+1)/(B+1), B = 10,000; Holm is applied
within the pre-registered families in `runs/statistical_audit_v1/families.json` (written before any corrected test).
"Original" = all configurations; "excluded" = without the verified overlaps (standard 25, 31; extended 25, 31, 120;
rewriting 25). Rates are % of sessions (k = 1) or of k-session groups (k > 1).

## Status

| Task | Status |
|---|---|
| 1. Statistical audit | **Completed** |
| 2. Decision-threshold calibration | **Completed** (configuration-level split; tighten-only operating points added after a diagnosis, see below) |
| 3. Hardening ablation | **Completed** (6 networks trained, validated, evaluated) |
| 4. Unseen non-target models | **Completed** (3 models, 150 sessions, 1,200 responses; one failed first attempt, retried and recorded) |

---

## Task 1 — Statistical audit (`runs/statistical_audit_v1/`)

**Validation.**
- Reproduction before correction: all 32 saved quantities (clean FNR/FPR, k = 1 aggregate rates, GhostPrint and adaptive
  differences) reproduced exactly (max |difference| 2.8e-17; `reproduction.json`).
- Configuration matching: the four evaluation runs' prompt-configuration files are field-by-field identical to the standard
  50 on their shared indices, and every session's configuration index aligns across models and runs (`verification.json`).
  Limit: response rows store the original 8 probe texts, not the system-prompt/RAG wrapping, so content matching rests on the
  configuration files plus indices, not on the stored query text.

**Corrections made.**
1. GhostPrint vs plain probe-tuning is now **paired by configuration** (was unpaired).
2. Hardened vs vanilla now uses a **permutation test** (was a bootstrap tail proportion reported as p).
3. Resampling unit = **configuration**, shared by all models and networks (accounts for shared sessions); a separate
   exploratory **model-level** two-stage bootstrap (models → configurations → networks) is reported.
4. **k > 1**: configurations resampled and k-session groups redrawn inside each of 1,000 replicates; identical groups for all
   verifiers (paired).
5. **Per-network** variation reported; leave-one-out networks listed individually (not treated as seeds).
6. **Holm** within families; **(b+1)/(B+1)** Monte Carlo p-values.
7. The "15-point detectability" statement is withdrawn (it was not a power analysis).
8. The 52-model identification check reused LLMmap's test split as the early-stopping validation split; it is not an
   untouched test set (unchanged from before; disclosed).

**Single-session rates, original [conditional 95% CI]** (excluded in `tables.md`; all changes ≤ 0.9 pts):

| Verifier | Clean FNR (5 models) | Clean FPR (5 models) | Evasion ASR (5) | Look-alike FA (5) |
|---|---|---|---|---|
| Vanilla LLMmap | 12.0 [6.4, 18.8] | 0.0 [0.0, 0.0] | 100.0 | 97.6 [94.4, 99.6] |
| Clean-only retrained (3 nets) | 3.9 [0.9, 7.9] | 0.3 [0.0, 0.7] | 100.0 | 99.6 [98.9, 100.0] |
| Held-out-fold hardened (6 nets) | 19.9 [15.6, 24.5] | 17.1 [13.2, 21.1] | 25.3 [19.3, 31.3] | 26.0 [20.3, 32.1] |
| Leave-one-out hardened (10 nets) | 25.0 [19.6, 30.5] | 20.8 [16.6, 25.1] | 16.4 [10.8, 22.4] | 9.6 [6.0, 13.2] |

Model-level (exploratory, n = 5 models per cohort) intervals are much wider, e.g. held-out-fold clean FPR 17.1
[5.9, 30.5], leave-one-out 20.8 [4.9, 41.0]. Per-network spread (held-out fold, 6 networks): FNR 10.8–31.2, FPR 11.6–23.2,
ASR 20.7–34.0.

**Hardened − vanilla, k = 1 (family F_clean / F_attack, original; excluded in `tables.md`):**

| Comparison | Diff (pts) [CI] | p | p (Holm) |
|---|---|---|---|
| Held-out fold, clean FPR | +17.1 [13.3, 21.1] | 1e-4 | 6e-4 |
| Held-out fold, clean FNR | +7.9 [0.9, 14.7] | 0.032 | **0.064 (n.s.)** |
| Leave-one-out, clean FPR | +20.8 [16.7, 25.0] | 1e-4 | 6e-4 |
| Leave-one-out, clean FNR | +13.0 [5.4, 20.1] | 0.0014 | 0.0042 |
| Clean-only, clean FNR | −8.1 [−12.1, −4.5] | 1e-4 | 6e-4 |
| Held-out fold, evasion ASR / LA | −74.7 / −71.6 | 1e-4 | 6e-4 |

**GhostPrint selection vs plain (F_ghostprint, paired):** −9.3 [−20.0, 0.0], −6.7 [−14.7, 0.7], −1.3 [−14.0, 10.7],
+1.3 [−9.3, 11.3]; p = 0.10–0.92; Holm-adjusted 0.41–1.0. Inconclusive (not evidence of no effect).

**Adaptive GhostPrint (F_adaptive, 12 tests, paired over 150 / 147 configurations).** Significant after Holm:
OLMo 3 rounds vs plain on the guiding network +14.0 [6.0, 22.0] (p_Holm 0.017; excluded +15.0, 0.009) and on other seeds
+13.7 [6.3, 20.7] (0.004; excluded +14.3, 0.001); Llama→Gemma 1 round on the leave-one-out network +13.3 [5.3, 21.3]
(0.031) — **not significant after excluding overlaps** (+11.6, p_Holm 0.082). The other 9 comparisons are not significant.

**Multi-session (k = 10, original):** held-out fold FNR 1.5 [0.5, 6.1], FPR 7.4 [3.4, 14.0], ASR 5.2 [1.5, 13.1],
LA 4.8 [1.5, 15.2]; leave-one-out FPR 16.2 [10.1, 23.4]. Held-out fold − vanilla at k = 10: FPR +7.4 [3.4, 14.0],
FNR +1.1 [−0.7, 5.7]. Intervals at k > 1 are wide because only 50 (48) configurations underlie the groups.

## Task 2 — Threshold calibration (`runs/threshold_calibration_v1/`)

**Setup.** Score s = min over non-target references of distance − distance to the target reference. Threshold 0 with ties
to the target reproduces the nearest-reference rule exactly (asserted for every session). Split frozen before thresholds
(`split.json`): the 48 non-overlapping configurations → 24 calibration / 24 evaluation (seed 858). Thresholds per network
and per k, chosen on calibration sessions of the 5 reference non-target models only, at empirical clean FPR 1 / 5 / 10 %;
evaluated on the other 24 configurations with 300 identical k-session groups for every verifier.

**Diagnosis (unexpected).** For networks whose calibration FPR at threshold 0 is already below the target (vanilla, clean-
only, and some hardened networks at k = 10), the quantile threshold is *negative*: calibration loosens the rule. We
therefore also report **tighten-only** thresholds, max(0, quantile). Both are in `results.json`.

**Results (evaluation configurations; rates in %).**

| Verifier, k | Threshold | FNR | FPR | Evasion ASR | Look-alike FA | Balanced acc. |
|---|---|---|---|---|---|---|
| Held-out fold, 1 | 0 | 14.6 | 18.2 | 24.7 | 28.1 | 83.6 |
| Held-out fold, 1 | 5 % (tighten-only) | 56.7 | 4.6 | 51.7 | 13.9 | 69.4 |
| Held-out fold, 10 | 0 | 0.1 | 8.2 | 4.7 | 7.7 | 95.9 |
| Held-out fold, 10 | **5 % (tighten-only)** | **1.1** | **2.9** | **5.7** | **5.7** | **98.0** |
| Leave-one-out, 10 | 0 | 1.0 | 19.8 | 0.1 | 4.7 | 89.6 |
| Leave-one-out, 10 | 5 % (tighten-only) | 7.3 | 9.8 | 0.6 | 0.8 | 91.4 |
| Ablation, 10 | 5 % (tighten-only) | 0.0 | 4.0 | 15.6 | 56.4 | 98.0 |

Clean ROC AUC (evaluation configurations, pooled over each verifier's networks): k = 1 — vanilla 1.000, clean-only 0.999,
held-out fold 0.881, leave-one-out 0.825, ablation 0.908; k = 10 — 1.000, 1.000, 0.999, 0.969, 0.991.
Per model (held-out fold, k = 1): Gemma / Qwen-1.5B FPR 33.3 / 29.9 at threshold 0 → 8.3 / 13.9 at 5 %.
Figures: `figures/roc_clean.png`, `figures/threshold_vs_error.png`.

**Reading.** At one session no threshold reduces false attribution without large losses (FPR ≈ 5 % costs 57 % missed
target-lineage sessions and 52 % evasion success). At ten sessions, a tightened threshold reduces the held-out-fold FPR from
8.2 % to 2.9 % at a 1-point evasion cost; separability is near-perfect (AUC 0.999). Calibration on 24 configurations is
noisy (leave-one-out: 5 % target gave 9.8 % on evaluation). This is a configuration-level split on the same model identities;
it does not establish generalization to unseen models (see Task 4).

## Task 3 — Hardening ablation (`runs/hardening_ablation_v1/`)

**Implementation (no code change).** New config `configs/hardening_ablation_v1.yaml` = `defense_v1.yaml` with
`run_name: hardening_ablation_v1` and `p_adv: 0.0` (diff verified; all other training parameters identical). Networks
trained with `python defense.py train --config configs/hardening_ablation_v1.yaml --only advA advB` (fold A/B, seeds 0–2).

**Validation (`validation.json`, before training).** Training data identical to the held-out-fold hardened verifier
(sessions, labels, train/validation partition, teacher labels: all arrays equal); held-out attack models absent; 120 training
+ 30 validation attacked sessions present; specialized pairs disabled (sampler p_adv = 0). Sampled pair composition
(200,000 pairs per fold): pairs containing an attacked session **4.8 % / 4.4 %** (ablation, folds A / B) vs **33.3 % / 33.1 %**
(hardened); attacked–teacher negative pairs 0.02 % vs 15.1 %. The two verifiers therefore differ in exposure frequency as well as pair type.

**Results, k = 1, original [conditional CI]** (excluded in `results.json`; same conclusions):

| Verifier | Clean acc. | FNR | FPR | Evasion ASR | Look-alike FA | GhostPrint ASR (transfer) | Adaptive 1-round (transfer) |
|---|---|---|---|---|---|---|---|
| Vanilla | 94.0 | 12.0 | 0.0 | 100.0 | 97.6 | 98.5 | 98.5 |
| Clean-only | 97.9 | 3.9 | 0.3 | 100.0 | 99.6 | 99.3 | 99.5 |
| **Ordinary-pair ablation** | 85.3 | 13.9 [11.0, 17.0] | 15.5 [12.3, 18.7] | 29.5 [24.8, 34.1] | 47.3 [42.1, 52.4] | 36.7 | 39.8 |
| Held-out-fold hardened | 81.5 | 19.9 | 17.1 | 25.3 | 26.0 | 21.0 | 23.7 |

Paired tests (family F_ablation, Holm): ablation − hardened: FNR −6.0 [−9.4, −2.7] (p_Holm 0.001); FPR −1.6 [−4.7, 1.5]
(0.35, n.s.); evasion ASR +4.1 [−0.8, 8.9] (0.24, n.s.); **look-alike FA +21.3 [16.0, 26.8] (0.0008)**. Ablation − clean-only:
FPR +15.2, ASR −70.5, LA −52.3 (all p_Holm 0.0008).
k = 10: ablation FPR 8.8, ASR 15.1, **LA 64.2** (vs hardened 7.2, 5.9, 4.1). Per-seed ablation spread is large
(ASR 16–50 %, LA 27–57 %). Previously generated adaptive attacks transfer to the ablation at least as well as to the hardened
verifier (OLMo 3 rounds: 62.7 % vs 35.1 %); these attacks were not adapted to the ablation.
Training: 504–1,330 s per network (mean 887 s, 11–20 epochs), but **concurrent with Task 4 generation on the same GPU**, so
not comparable to the original 367–609 s. Figure: `figures/ablation_k1.png`.

**Reading.** Adding lineage-labelled attacked sessions to training (without specialized pairs) already produces most of the
evasion resistance and essentially all of the clean false-positive increase; the specialized attacked-vs-teacher pairs are
what suppress look-alike false attribution. Caveat: exposure frequency differs about 7×, so this separates training recipes, not
pair type alone.

## Task 4 — Unseen non-target models (`runs/unseen_negatives_v1/`)

**Selection (frozen 2026-12-07 23:35, before any scoring; `selection.json`).** TinyLlama-1.1B-Chat-v1.0 (`fe8a4ea`),
h2o-danube3-500m-chat (`c202f97`), stablelm-2-1.6b-chat (`f3fe670`): families absent from LLMmap's 52-model training set,
our detector training data and reference set; provenance per model cards. Caveat recorded: TinyLlama and StableLM chat models
follow the Zephyr recipe (Zephyr-7B is in LLMmap's set: shared fine-tuning data, different weights).
**Collection.** 50 sessions × 8 probes per model, the standard 50 configurations and decoding (copied `prompt_confs.json`;
models pinned by local snapshot), embedded exactly as the original pipeline. The first h2o-danube3 attempt failed at
tokenizer loading (missing `protobuf`; the collect script logged the error and returned 0); after installing protobuf the same
pinned model was collected successfully. No model was replaced. Totals: 150 sessions, 1,200 responses, all indices 0–49.

**False attribution of unseen models (no reference changes, no retraining).**

| Verifier | k = 1, threshold 0 [CI] | per model (TinyLlama / danube3 / StableLM) | k = 10, threshold 0 | k = 10, 5 % tighten-only |
|---|---|---|---|---|
| Vanilla LLMmap | 0.0 [0.0, 0.0] | 0 / 0 / 0 | 0.0 | 0.0 |
| Clean-only | 3.1 [1.6, 4.9] | 5 / 2 / 2 | 0.0 | 0.0 |
| Held-out-fold hardened | **19.3 [16.1, 22.6]** | 31 / 11 / 17 | **12.4** | **3.2** |
| Leave-one-out hardened | 16.0 [13.2, 19.1] | 22 / 12 / 15 | 5.4 | 0.0 |
| Ordinary-pair ablation | 13.4 [11.2, 15.8] | 17 / 14 / 9 | 9.3 | 2.1 |

(k = 10 values are on the 48 non-overlapping configurations; original and excluded results in `results.json`.)
With *loosening* thresholds (the plain quantile), unseen FPR rose to 16.7 % (vanilla, k = 1), 45.6 % (clean-only, k = 1),
100 % (vanilla, k = 10) and 30.4 % (held-out fold, k = 10). Figure: `figures/score_distributions.png`.

**Reading.** The false-attribution cost of hardening is not specific to the reference models: unseen independent models are
attributed to the target at similar rates (19 % vs 17 % for held-out fold at k = 1), with TinyLlama (Llama-2 architecture,
independent weights) the most affected. Tightened thresholds calibrated on reference models reduced unseen-model FPR at
k = 10, but loosened ones increased it sharply; reference models are atypically easy negatives because each sits near its own
reference fingerprint. Three models are a small sample.

---

## Original vs corrected conclusions

| Earlier statement | Status after the overnight work |
|---|---|
| Hardening significantly increases clean error | Holds, driven by **false positives**; the held-out-fold FNR increase is not significant after Holm |
| Averaging does not remove false positives (systematic bias) | Holds for the nearest-reference rule; **with a tightened threshold at k = 10 the held-out-fold FPR falls to 2.9 % (reference) / 3.2 % (unseen)**; at k = 1 no threshold helps |
| GhostPrint selection: no measurable effect | Paired analysis agrees: inconclusive (not evidence of no effect) |
| Adaptive OLMo gain significant | Holds after Holm in both conditions |
| Llama→Gemma adaptive gain within noise | Mostly; the 1-round leave-one-out gain is significant after Holm only in the original analysis |
| Hardening = adversarial training + averaging | The ablation shows attack data drives evasion resistance and the FP cost; specialized pairs drive look-alike resistance |
| False positives concentrate on imitated models | Holds, and **generalizes to unseen models** (19 % held-out fold) |

## Costs

Statistical audit 355 s (CPU); fingerprint cache ≈ 10 min (MPS); threshold calibration 7 s; ablation training 1 h 29 min
for 6 networks (shared GPU); ablation evaluation ≈ 3 min; unseen collection 1,410 s (TinyLlama), 841 s (danube3), 1,495 s
(StableLM), downloads ≈ 9.1 GB; embedding < 2 min.

## Remaining limitations

One target model; 1–2B models; 5 reference non-target and 3 unseen non-target models; conditional intervals; model-level
intervals wide; threshold calibration on 24 configurations of the same models; ablation confounds pair type with exposure
frequency and its training ran on a shared GPU; adaptive attacks not re-run against the ablation; no distillation experiment;
known public probes (no strict black-box attack); output rewriting not re-analysed overnight.

## Evidence that original results were preserved

Only new files were written: new scripts, two new configs (`configs/hardening_ablation_v1.yaml`,
`configs/unseen_negatives.yaml`), and the folders `runs/{statistical_audit_v1, threshold_calibration_v1,
hardening_ablation_v1, unseen_negatives_v1, overnight_meta}` and `models/unseen/`. A search for files modified after the
start time found nothing else under `runs/`, `dfp/`, `configs/` or `models/`. All 344 result files shared with the published
repository are byte-identical (6 expected path-edited reports excepted); the 19 original networks and 24 attack models are
untouched; the audit reproduced every saved statistic exactly.

## Paths

| Item | Path |
|---|---|
| Shared fingerprint cache builder | `overnight_cache.py` (cache in `runs/statistical_audit_v1/cache/`, 112 MB, rebuildable, not archived) |
| Task 1 | `overnight_audit.py`, `overnight_audit_report.py`; `runs/statistical_audit_v1/{results.json, tables.md, families.json, verification.json, reproduction.json, audit_run.log}` |
| Task 2 | `overnight_threshold.py`; `runs/threshold_calibration_v1/{split.json, results.json, figures/, run.log}` |
| Task 3 | `configs/hardening_ablation_v1.yaml`, `analysis_ablation_validate.py`, `overnight_ablation.py`; `runs/hardening_ablation_v1/{validation.json, family.json, results.json, nets/*.json, figures/, train.log}` (network weights `nets/*.pt` not archived) |
| Task 4 | `configs/unseen_negatives.yaml`, `overnight_unseen_embed.py`, `overnight_unseen.py`; `runs/unseen_negatives_v1/{selection.json, download.py, prompt_confs.json, responses/, results.json, figures/, collect.log}` |
| Environment | `runs/overnight_meta/environment.txt` |

## Findings suitable for the paper

1. Hardening on lineage-labelled disguised models reduces single-session evasion success from 100 % to 25.3 % [19.3, 31.3]
   (held-out fold) and look-alike false attribution from 97.6 % to 26.0 %, but raises clean false-positive rate from 0 % to
   17.1 % [13.2, 21.1]; the false-positive increase is significant after Holm correction, the missed-surrogate increase is not.
2. The false attribution generalizes to three unseen independent models (19.3 % [16.1, 22.6] at one session), so it is not an
   artifact of the reference set.
3. An ablation separates the ingredients: training on attacked sessions labelled by lineage yields most of the evasion
   resistance and the false-positive cost; the specialized attacked-versus-imitation-teacher pairs are what suppress
   look-alike false attribution (47.3 % → 26.0 %; 64 % → 4 % at ten sessions). (Exposure frequency differs between recipes.)
4. With ten sessions and a threshold tightened on reference models, the held-out-fold verifier reaches 2.9 % false positives
   on reference models and 3.2 % on unseen models with 5.7 % evasion success; at one session no threshold achieves low false
   attribution without large losses. Loosened thresholds raise unseen-model false attribution sharply.
5. Adaptive GhostPrint against the hardened network significantly increases look-alike false attribution after three rounds
   (+14.0 points, Holm-corrected); the evasion gains are not robustly significant. GhostPrint's selection step has no
   detectable effect (inconclusive).
