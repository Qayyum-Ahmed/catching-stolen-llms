# Analysis status (as of 2026-12-07)

What has been verified, what has not, and what was never run. Use this before quoting any statistic.

## 1. Completed analyses

| Analysis | Script | Output |
|---|---|---|
| Clean FNR / FPR at one session, per model, with session-bootstrap 95% CIs; paired session bootstrap of hardened vs vanilla error | `analysis/stats_errors_and_attacks.py` (part A) | `runs/feedback_v1/results.json`, `summary.md` |
| FNR / FPR vs number of sessions k (point estimates only) | `analysis/stats_errors_and_attacks.py` (part B), from `runs/defense_rw_v1/aggregate/scores.json` | same |
| Probe-tuning vs probe-tuning + GhostPrint selection: bootstrap CI and two-sided permutation test, **unpaired** | `analysis/stats_errors_and_attacks.py` (part C) | same |
| Plain vs 1 / 3 adaptive GhostPrint rounds: **paired** bootstrap CI and sign-flip test over the same 150 sessions | `analysis/stats_adaptive_paired.py` (C2) | `runs/feedback_v1/results2.json` |
| Surrogate-vs-imitation similarity on WildBench prompts (inconclusive) | `analysis/stats_errors_and_attacks.py` (D), `stats_adaptive_paired.py` (D2) | same |
| Closed-set (52-model) nearest-mean identification before / after hardening | `analysis/closed_set_accuracy.py` | `runs/defense_rw_v1/original_task.json` |
| Prompt-configuration overlap sensitivity (all multi-session metrics and the tests above, original vs excluded) | `analysis/sensitivity_overlap.py` | `runs/sensitivity_overlap_v1/` |

### Overlap sensitivity: result

Exact overlaps (zero-based): detector validation conf 20 = standard eval 31 (greedy decoding); attack-training conf 12 =
standard eval 25; detector training conf 12 = attack-training conf 75 = adaptive eval 120 (also detector conf 24 =
attack-training conf 8, train-train only). All are configurations with no system prompt, CoT or RAG, which LLMmap's
pool split cannot separate. Excluding eval confs {25, 31} (and {25, 31, 120} for the 150-session evaluation) changes no
conclusion: all changes are at most about 2 points; one borderline transfer comparison moves from p = 0.063 to 0.034.
The original multi-session code reproduced all 4,828 saved rows exactly before exclusion.

## 2. Statistical audit: NOT completed

The items below were identified but not done. The numbers in `runs/feedback_v1/` should be read with these limits.

| Issue | Current state | What a complete audit needs |
|---|---|---|
| Paired comparisons | Hardened vs vanilla and adaptive rounds are paired by session. **GhostPrint vs probe-tuning used an unpaired test**, although both arms use the same 50 prompt configurations. | Re-run as a paired test (sign-flip or paired bootstrap). |
| Overlapping multi-session groups (k > 1) | Rates average 300 random groups of k sessions drawn from only 50 (or 30) sessions; groups share sessions, so they are not independent. **No uncertainty is reported for k > 1.** | Bootstrap over sessions, redrawing the k-session groups inside each replicate; report CIs for k > 1. |
| Repeated detector seeds / networks | Per-session errors are averaged over 3 seeds (control), 6 held-out-fold networks or 10 leave-one-out networks; CIs resample sessions only, so they are conditional on these networks and omit seed-to-seed variance. | Hierarchical bootstrap over networks and sessions, or report per-seed spread. |
| Statistical unit | Session is the resampling unit. The unit of generalization is the model (5 target-derived, 5 non-target reference models, 10 attack models); model-level uncertainty is not quantified and would be much wider. | State CIs as conditional on the evaluated models; add model-level resampling or per-model ranges. |
| Multiple comparisons | **No correction applied** (4 GhostPrint tests; 12 adaptive tests = 2 attacks × 3 scoring networks × 2 round counts; per-model breakdowns). | Holm (or similar) correction within each family of tests. |
| Power | The earlier statement that "only differences above about 15 points are detectable with 50 sessions" was a rule of thumb, not a power analysis. | Remove, or compute power properly. |
| Labelling | "p" for hardened vs vanilla is a bootstrap tail proportion, not a permutation test; p-values from 2,000 resamples cannot go below 1/2,000. | Label methods precisely; report "p < 0.0005" rather than 0. |
| Confidence intervals | Percentile session bootstrap, conditional as above. | Keep the method, state the conditioning. |

## 3. Experiments not run (would need approval)

| Item | Status | Cost to run |
|---|---|---|
| Decision-threshold calibration (instead of nearest reference) | Not started | Low: no retraining; uses existing fingerprints, but needs a calibration split defined in advance |
| Hardening ablation separating attacked examples from attack-specific pair sampling | Not started | Moderate: new networks (6–10 min each on a laptop GPU, e.g. 2 folds × 3 seeds ≈ 1 h) |
| Unseen non-target models (negatives not among the six reference models) | Not started | Moderate: download models and collect 50 sessions each; no retraining |
| Matched distilled vs independent students | Not started | High: new student training |

## 4. Figures

The new analyses produce tables only. The run-level figures are the PNGs under `runs/*/`. The script that produced the
two presentation figures (attack map, decision strips) was in a temporary folder that has since been cleared, so those
figures are not reproducible from this repository.

## 5. Integrity of the original artifacts

Checked on 2026-12-07: no file under `runs/`, `dfp/`, `configs/` or `models/` of the working copy was modified by the
recent analyses (only new files were added). All 346 result files in this repository match the working copy byte for
byte, except 6 report files in which local absolute paths were replaced by relative ones; `dfp/` and `configs/` differ
only by the LLMmap location (`../LLMmap` → `external/LLMmap`).
