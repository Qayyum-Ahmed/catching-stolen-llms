# Analysis status (as of 2026-12-08)

Only work that has been run and validated is listed as completed. Full numbers: `OVERNIGHT_RESULTS.md`.

## Completed

| Analysis | Script | Output |
|---|---|---|
| Prompt-configuration overlap sensitivity | `analysis/sensitivity_overlap.py` | `runs/sensitivity_overlap_v1/` |
| **Statistical audit**: exact reproduction of saved statistics; configuration-matching check; paired configuration-bootstrap CIs and sign-flip permutation tests with (b+1)/(B+1) p-values; Holm within pre-registered families; model-level two-stage bootstrap; per-network variation; k > 1 intervals with groups redrawn inside each replicate; original and overlap-excluded | `overnight/overnight_audit.py`, `overnight/overnight_audit_report.py` | `runs/statistical_audit_v1/` |
| **Decision-threshold calibration** on a frozen configuration-level split (24 / 24), per network and per k, plain and tighten-only operating points, ROC and threshold curves | `overnight/overnight_threshold.py` | `runs/threshold_calibration_v1/` |
| **Hardening ablation**: ordinary-pair, attack-data retrained verifier (p_adv = 0; 6 networks), validated data identity and pair composition, compared with vanilla, clean-only and held-out-fold verifiers | `configs/hardening_ablation_v1.yaml`, `overnight/analysis_ablation_validate.py`, `overnight/overnight_ablation.py` | `runs/hardening_ablation_v1/` |
| **Unseen non-target models**: 3 models frozen before scoring, 150 sessions, threshold 0 and frozen thresholds | `configs/unseen_negatives.yaml`, `overnight/overnight_unseen_embed.py`, `overnight/overnight_unseen.py` | `runs/unseen_negatives_v1/` |
| Earlier: clean FNR/FPR breakdown, GhostPrint and adaptive tests (superseded by the audit), similarity check (inconclusive), closed-set accuracy | `analysis/stats_*.py`, `analysis/closed_set_accuracy.py` | `runs/feedback_v1/`, `runs/defense_rw_v1/original_task.json` |

All overnight scripts read a shared fingerprint cache built by `overnight/overnight_cache.py` (not included; rebuild after
the README fast path; `--ablation` needs the six ablation networks, `--unseen <names>` the unseen-model embeddings).

## Statistical conventions now in force

- Resampling unit: prompt configuration, shared by all models and networks. Intervals are conditional on the evaluated
  models and networks; model-level intervals (n = 5 models per cohort) are exploratory and much wider.
- p-values: two-sided paired sign-flip permutation tests, (b+1)/(B+1), B = 10,000; Holm within the families in
  `runs/statistical_audit_v1/families.json` (and `runs/hardening_ablation_v1/family.json`).
- The earlier "15-point detectability" statement is withdrawn (it was not a power analysis).
- A non-significant result is reported as inconclusive, not as evidence of no effect.
- The 52-model identification check reuses LLMmap's test split, which was also the early-stopping validation split; it is
  not an untouched test.

## Not done

| Item | Status |
|---|---|
| Matched distilled vs independent students | Not started |
| Adaptive attacks re-run against the ablation verifier | Not started (existing adaptive attacks evaluated as transfer only) |
| Strict black-box (unknown-probe) attacks | Not started |
| Output-rewriting results under the corrected statistics | Not re-analysed (original descriptive numbers only) |
| Threshold calibration across model identities | Not done (split is by configuration; unseen-model results show calibration on reference models can fail when thresholds loosen) |

## Known limitations of the completed work

One target model; 1–2B models; 5 reference non-target and 3 unseen non-target models; calibration on 24 configurations;
the ablation differs from the hardened verifier in attacked-pair exposure (about 4.4–4.8 % vs 33 % of pairs) as well as pair
type, and its training ran on a GPU shared with generation (training times not comparable); one added dependency
(`protobuf`, needed to load the h2o-danube3 tokenizer).

## Integrity of the original artifacts

Checked on 2026-12-08: the overnight work wrote only new files (scripts, two configs, five new `runs/` folders,
`models/unseen/`). No file under the existing `runs/`, `dfp/`, `configs/` or `models/` was modified; all 344 result files
shared with the published repository are byte-identical (6 path-edited reports excepted); the audit reproduced every saved
statistic exactly.
