# Catching Stolen LLMs from Their Answers

Code and results for the CS 858 (University of Waterloo, Fall 2026) project by Qayyum Ahmed, Shu Cong
and Sarina Heshmati (mentor: Asim Waheed).

**Question.** Can an attack–defend loop turn a black-box LLM fingerprinter into an ownership verifier
that still recognizes a surrogate of a target model when the surrogate's owner tries to disguise it?
This repository runs one iteration of that loop, starting from LLMmap (Pasquini et al., USENIX
Security 2025) as the classifier, because it is the closest existing black-box fingerprinter. LLMmap was
not designed for ownership verification; it is a starting point, and the loop does not depend on it.

One iteration consists of:

1. **Build** – use LLMmap as a verifier: a suspect model answers LLMmap's 8 probe queries, the answers
   are embedded and passed through the fingerprint network, and the verdict is the nearest of six
   reference models (the target model Llama-3.2-1B-Instruct and five independent models).
2. **Attack** – disguise models by LoRA fine-tuning on another model's answers to the 8 probe queries
   (evasion: a surrogate learns to answer like an independent model), plus GhostPrint selection.
   Independent models tuned to answer like the target (look-alike models) are used to stress-test
   the false-positive rate, not as an adversary.
3. **Harden** – adversarial training of the fingerprint network on attack models labelled with their
   true family, and averaging fingerprints over k sessions.
4. **Re-attack** – adaptive GhostPrint against the hardened network, for up to 3 rounds.

We also explored **output rewriting** (Kurian et al. 2025, which defeats LLMmap) as a candidate attack
for the next iteration; it is not yet part of the loop.

All models are 0.5–1.7B parameters and everything except utility scoring runs locally on a laptop
(tested on Apple M-series, PyTorch MPS).

## Code terms and report terms

The code was written before the report's terminology was fixed. Names map as follows:

| In the code | In the report |
|---|---|
| `parent` | target model (Llama-3.2-1B-Instruct) |
| `parent_replicate` | the target model sampled with a second seed |
| `derived` | weight-derived surrogate (abliterated, ChatQA, GRPO) |
| `independent` | independent model |
| `*-evade-*` | evasion model (probe-tuning) |
| `*-forge-llama` ("forgery") | look-alike model: independent model probe-tuned on the target's answers (stress test for false positives) |
| `gp-*` | GhostPrint selection |
| `agp-*`, `agp3-*` | adaptive GhostPrint, 1 round / 3 rounds |
| rewrite filter, `rewrite_*` | output rewriting (exploratory) |
| `baseline` network | vanilla LLMmap |
| `control` network | clean-only retrained network: same procedure, but with no attacked examples and no attack-specific pairs (not an isolated pair-sampling ablation) |
| `advA`, `advB` networks | hardened network, held-out fold (trained on one fold of attacks, tested on the other) |
| `loo_<attack>` networks | hardened network, leave-one-out (trained on 9 attacks, tested on the 10th) |
| session / prompt setup | session: the 8 probe queries under one prompt configuration |

## Repository layout

```
dfp/              pipeline package (collect, featurize, attack, defense, published attacks, aggregation, utility)
configs/          one YAML per experiment (models, folds, seeds, training settings)
*.py              entry points: run.py, attack.py, defense.py, published.py, rwdefense.py,
                  adaptive3.py, aggregate.py, utility.py
scripts/          the stages chained in the order we ran them
analysis/         significance tests, error breakdowns, closed-set accuracy
runs/             all results: every model's answers, scores, reports, figures (see below)
MODELS.md         every model used, with Hugging Face links, and how each attack model is built
setup.sh          fetches LLMmap and WildBench at pinned versions and checks their hashes
```

`runs/` contains every model's text answers to the probe queries (`runs/<run>/responses/*.jsonl`),
the teacher answers used to build the attack models, per-session scores, reports and figures. It does
not contain the 24 attack models (about 55 GB), the fingerprint network weights or the embeddings;
these are rebuilt by the commands below.

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
./setup.sh            # external/LLMmap @ f661d55 and external/wildbench (WildBench v2), hash-checked
```

All Hugging Face models are public; the configs use ungated mirrors, so no token is needed
(see `MODELS.md`). Scripts default to `.venv/bin/python`; override with `PY=python3 bash scripts/...`.

## Reproducing the results

Every stage is resumable and skips work whose output already exists. Because `runs/` already contains
all collected answers, the **collection steps are no-ops by default** and the detector-side results can
be recomputed without downloading or running any LLM. To regenerate the answers too, delete
`runs/<run>/responses/` for that run first.

### Fast path: detector-side results from the included answers

Needs only the e5 embedder and LLMmap (no LLM weights).

```bash
.venv/bin/python defense.py all --config configs/defense_v1.yaml   # embed, train 19 networks, evaluate
.venv/bin/python rwdefense.py train                                 # rewriting-aware networks
.venv/bin/python rwdefense.py evaluate && .venv/bin/python rwdefense.py report
.venv/bin/python adaptive3.py evaluate                              # 3-round adaptive GhostPrint scores
.venv/bin/python aggregate.py                                       # multi-session (k = 1, 2, 3, 5, 10)
.venv/bin/python analysis/stats_errors_and_attacks.py               # FNR / FPR, CIs, significance
.venv/bin/python analysis/stats_adaptive_paired.py                  # paired tests for adaptive rounds
.venv/bin/python analysis/closed_set_accuracy.py                    # LLMmap's original 52-model task
.venv/bin/python analysis/sensitivity_overlap.py                    # excludes eval configs that match a training config
```

Each fingerprint network takes 6–10 minutes to train on a laptop GPU (367–615 s on Apple MPS).

### Full pipeline, in the order we ran it

| Step | Command | Writes |
|---|---|---|
| 1. Clean models answer the probes (test pool, 50 prompt configurations) | `python run.py all --config configs/llama32_1b.yaml` | `runs/llama32_1b_population_v2/` |
| 2. First 4 attack models (teacher answers, LoRA) | `python attack.py all --config configs/attacks_llama32_1b.yaml` | `runs/attacks_llama32_1b_v1/teacher_data/`, `models/` |
| 3. 6 more attack models, evaluation and train-pool sessions, adversarial training, evaluation | `python run.py collect --config configs/llama32_1b_attacks_v2.yaml --only llama-3.2-1b-instruct llama-3.2-1b-instruct-rerun llama-1b-abliterated llama-1b-chatqa llama-1b-grpo gemma-3-1b-it qwen2.5-1.5b-instruct smollm2-1.7b-instruct olmo-2-1b-instruct llama-1b-evade-gemma llama-1b-abliterated-evade-gemma qwen2.5-1.5b-forge-llama smollm2-1.7b-forge-llama` then `bash scripts/run_defense.sh` (which builds and collects the other 6) | `runs/llama32_1b_attacks_v2/`, `runs/defense_trainpool_v1/`, `runs/defense_v1/` |
| 4. Output rewriting (exploratory) and GhostPrint selection against vanilla LLMmap | `bash scripts/run_published_attacks.sh` | `runs/rewrite_filter_v1/`, `runs/ghostprint_eval_v1/`, `runs/published_attacks_v1/` |
| 5. Rewriting-aware networks; adaptive GhostPrint, round 1 | `bash scripts/run_rewriting_defense_and_adaptive_gp.sh` | `runs/rewrite_trainpool_F1/`, `runs/rewrite_trainpool_F2/`, `runs/defense_rw_v1/`, `runs/ghostprint_adaptive_v1/` |
| 6. Adaptive GhostPrint, rounds 2–3; 150 test sessions | `bash scripts/run_adaptive_gp_3rounds.sh` | `runs/published_v3/`, `runs/adaptive3_eval_v1/` |
| 7. Multi-session verdicts | `python aggregate.py` | `runs/defense_rw_v1/aggregate/` |
| 8. Utility (WildBench) of 4 attack models and their originals | `python utility.py all --config configs/utility_wildbench_512.yaml` | `runs/utility_wildbench_v2_512/` |
| 9. Statistics and closed-set accuracy | `analysis/stats_errors_and_attacks.py`, `stats_adaptive_paired.py`, `closed_set_accuracy.py` | `runs/feedback_v1/`, `runs/defense_rw_v1/original_task.json` |
| 10. Prompt-configuration overlap sensitivity | `analysis/sensitivity_overlap.py` | `runs/sensitivity_overlap_v1/` |

Step 8 is the only step that calls an external service: answers are scored by an LLM judge
(`claude -p`, Claude Sonnet) with WildBench's official template. The judgments are included in
`runs/utility_wildbench_v2_512/judgments/`, so the utility numbers can be checked without re-judging
(re-judging 8 models cost about USD 29).

### Where each result is

| Result | File |
|---|---|
| Vanilla LLMmap under probe-tuning; hardened networks per attack model | `runs/defense_v1/report.md` |
| Attack success and clean accuracy vs number of sessions k | `runs/defense_rw_v1/aggregate/report.md` |
| False negatives / false positives per model, confidence intervals, significance | `runs/feedback_v1/summary.md`, `results.json` |
| Adaptive GhostPrint, paired tests per scoring network | `runs/feedback_v1/results2.json`, `runs/published_v3/report.md` |
| GhostPrint selection and output rewriting | `runs/published_attacks_v1/report.md`, `runs/defense_rw_v1/report.md` |
| Utility per model (WB-Score before / after, paired CI) | `runs/utility_wildbench_v2_512/report.md` |
| Closed-set accuracy on LLMmap's 52 models (nearest-mean identification; LLMmap's test split was also the validation split for early stopping, so this is not an untouched test) | `runs/defense_rw_v1/original_task.json` |
| Overlap sensitivity: original vs excluded, all metrics and tests | `runs/sensitivity_overlap_v1/summary.md`, `results.json` |
| Status of the statistical audit and of experiments not yet run | `ANALYSIS_STATUS.md` |

Runs named `*_v1` that are superseded by a `*_v2` run (`llama32_1b_population_v1`,
`llama32_1b_attacks_v1`, `utility_wildbench_v1`) and `llama_vs_gemma_v1` (a first exploratory run) are
kept for completeness and are not used in the report.

## Overnight analyses (2026-12-08)

Statistical audit, threshold calibration, hardening ablation and unseen non-target models: results and exact numbers in
`OVERNIGHT_RESULTS.md`; status in `ANALYSIS_STATUS.md`. Scripts in `overnight/` (run from the repo root, after the fast
path above):

```bash
python overnight/overnight_cache.py                      # fingerprint cache for all existing networks
python overnight/overnight_audit.py && python overnight/overnight_audit_report.py
python overnight/overnight_threshold.py
python overnight/analysis_ablation_validate.py           # before training the ablation
python defense.py train --config configs/hardening_ablation_v1.yaml --only advA advB
python overnight/overnight_cache.py --ablation
python overnight/overnight_ablation.py
python runs/unseen_negatives_v1/download.py              # pinned revisions -> models/unseen/
python run.py collect --config configs/unseen_negatives.yaml --only tinyllama-1.1b-chat h2o-danube3-500m-chat stablelm-2-1.6b-chat
python overnight/overnight_unseen_embed.py tinyllama-1.1b-chat h2o-danube3-500m-chat stablelm-2-1.6b-chat
python overnight/overnight_cache.py --ablation --unseen tinyllama-1.1b-chat h2o-danube3-500m-chat stablelm-2-1.6b-chat
python overnight/overnight_unseen.py
```

## Third-party work

- **LLMmap** (MIT): probe queries, prompt configurations, pretrained network and dataset, used
  unmodified from [`pasquini-dario/LLMmap`](https://github.com/pasquini-dario/LLMmap).
- **WildBench** (Apache-2.0): v2 test set and judge template from
  [`allenai/WildBench`](https://github.com/allenai/WildBench).
- **GhostPrint** (Zhang et al., arXiv:2606.16100, 2026) and **output rewriting** (Kurian et al.,
  "Attacks and Defenses Against LLM Fingerprinting", arXiv:2508.09021, 2025) are our
  reimplementations from the papers' descriptions (`dfp/published.py`), not the authors' code.
