"""Tables for the statistical audit -> runs/statistical_audit_v1/tables.md (reads results.json, verification.json,
reproduction.json, families.json)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # run from the repo root: python overnight/<script>.py

import json
from pathlib import Path

O = Path("runs/statistical_audit_v1")
R = json.loads((O / "results.json").read_text())
ver = json.loads((O / "verification.json").read_text())
rep = json.loads((O / "reproduction.json").read_text())
fam = json.loads((O / "families.json").read_text())
G = ["vanilla", "control", "heldout_fold", "leave_one_out"]
GL = {"vanilla": "Vanilla LLMmap", "control": "Clean-only retrained", "heldout_fold": "Held-out-fold hardened", "leave_one_out": "Leave-one-out hardened"}
ML = {"FNR": "Clean FNR (target lineage)", "FPR": "Clean FPR (non-target)", "ASR": "Evasion ASR", "LA": "Look-alike false attribution"}
f1 = lambda x: f"{x:.1f}"
ci = lambda c: f"[{c[0]:.1f}, {c[1]:.1f}]"
pv = lambda p: f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}"
L = ["# Statistical audit: tables", "",
     f"Configuration matching verified: **{ver['all_aligned']}** (prompt-configuration files and the query text each model received).",
     f"Reproduction of saved statistics: max |difference| = {rep['max_abs_difference']:.1e} over {len(rep) - 1} quantities.", "",
     "Unit of resampling: prompt configuration (shared by all models and networks). Intervals are conditional on the evaluated",
     "models and networks unless marked model-level. p-values: two-sided paired sign-flip permutation tests, (b+1)/(B+1),",
     f"B = {R['settings']['B_tests']}. Holm correction within the pre-registered families (families.json, written {fam['written_at']}).", ""]
for cond in ("original", "excluded"):
    L += [f"## Single-session rates ({cond})", "", "| Verifier | " + " | ".join(ML[m] for m in ML) + " |", "|---|" + "---|" * len(ML)]
    for g in G:
        cells = [f"{f1(R[f'{cond} | rate | {g} | {m}']['rate_pct'])} {ci(R[f'{cond} | rate | {g} | {m}']['ci95_pct'])}" for m in ML]
        L.append(f"| {GL[g]} | " + " | ".join(cells) + " |")
    L.append("")
    for fname, tests in R[f"{cond} | families"].items():
        L += [f"### {fname} ({cond})", "", "| Comparison | Diff (pts) [95% CI] | p (sign-flip) | p (Holm) | Holm < 0.05 |", "|---|---|---|---|---|"]
        for n, t in tests.items():
            L.append(f"| {n.replace(' | ', ' · ')} | {t['diff_pts']:+.1f} {ci(t['ci95_pts'])} | {pv(t['p_signflip'])} | {pv(t['p_holm'])} | {'yes' if t['significant_holm_0.05'] else 'no'} |")
        L.append("")
    L += [f"## Multi-session (configurations resampled, k-session groups redrawn inside each replicate; {cond})", "",
          "| k | Verifier | " + " | ".join(ML[m] for m in ML) + " |", "|---|---|" + "---|" * len(ML)]
    for k in (2, 3, 5, 10):
        for g in G:
            cells = []
            for m in ML:
                x = R["multi_session"].get(f"{cond} | k={k} | {g} | {m}")
                cells.append(f"{f1(x['rate_pct'])} {ci(x['ci95_pct'])}" if x else "–")
            L.append(f"| {k} | {GL[g]} | " + " | ".join(cells) + " |")
    L += ["", "| k | Comparison | " + " | ".join(ML[m] for m in ML) + " |", "|---|---|" + "---|" * len(ML)]
    for k in (2, 3, 5, 10):
        for g in ("control", "heldout_fold", "leave_one_out"):
            cells = []
            for m in ML:
                x = R["multi_session"].get(f"{cond} | k={k} | {g} - vanilla | {m}")
                cells.append(f"{x['diff_pts']:+.1f} {ci(x['ci95_pts'])}" if x else "–")
            L.append(f"| {k} | {GL[g]} − vanilla | " + " | ".join(cells) + " |")
    L.append("")
    L += [f"## Model-level two-stage bootstrap (exploratory; models, then configurations, then networks; {cond})", "",
          "| Verifier | Metric | Rate | Model-level 95% CI | n models | Per-model rates |", "|---|---|---|---|---|---|"]
    for g in G:
        for m in ML:
            x = R["model_level"][f"{cond} | {g} | {m}"]
            pm = ", ".join(f"{k.split('/')[-1]} {v:.0f}" for k, v in x["per_model_pct"].items())
            L.append(f"| {GL[g]} | {m} | {f1(x['rate_pct'])} | {ci(x['model_level_ci95_pct'])} | {x['n_models']} | {pm} |")
    L.append("")
    L += [f"## Per-network variation ({cond})", "", "| Verifier | Network | FNR | FPR | ASR | LA |", "|---|---|---|---|---|---|"]
    for k, v in R["per_network"].items():
        if k.startswith(cond) and "spread" not in k:
            _, g, n = k.split(" | ")
            L.append(f"| {GL[g]} | {n} | " + " | ".join(f1(v[m]) if m in v else "–" for m in ("FNR", "FPR", "ASR", "LA")) + " |")
    L += ["", "| Verifier | Metric | mean | SD | min | max | networks |", "|---|---|---|---|---|---|---|"]
    for k, v in R["per_network"].items():
        if k.startswith(cond) and "spread" in k:
            _, g, _, m = k.split(" | ")
            L.append(f"| {GL[g]} | {m} | {f1(v['mean'])} | {f1(v['sd'])} | {f1(v['min'])} | {f1(v['max'])} | {v['n_networks']} |")
    L.append("")
(O / "tables.md").write_text("\n".join(L) + "\n")
print("written", O / "tables.md")
