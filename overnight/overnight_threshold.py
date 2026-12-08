"""Overnight Task 2: decision-threshold calibration (no retraining; reads the shared fingerprint cache).

score s(x) = min_{M != T} ||f(x) - mu_M|| - ||f(x) - mu_T||   (positive favours target attribution)
threshold 0 with ties to the target reproduces the existing nearest-reference rule (target is reference index 0).
Configuration split frozen BEFORE thresholds are chosen: the 48 standard configurations left after excluding the
overlaps {25, 31} are split once (seed 858) into 24 calibration and 24 evaluation configurations.
Thresholds are chosen per network and per k on calibration clean non-target sessions only, targeting empirical
clean FPR 1 / 5 / 10 % (exploratory operating points, not guarantees), then frozen and applied to evaluation
configurations. Multi-session: fingerprints averaged before distances; identical groups for every verifier.
-> runs/threshold_calibration_v1/
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # run from the repo root: python overnight/<script>.py

import json
import time
from pathlib import Path

import numpy as np

import overnight_cache as oc

OUT = Path("runs/threshold_calibration_v1")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)
V1 = oc.V1
PI = list(V1.bases).index(V1.parent)
assert PI == 0
role = {m["name"]: m["role"] for m in V1.eval_cfg["models"]}
LL = [m for m, r in role.items() if r in ("parent", "parent_replicate", "derived")]
IN = [m for m, r in role.items() if r == "independent"]
EV = [a for a, m in V1.attacks.items() if m["kind"] == "evasion"]
LA = [a for a, m in V1.attacks.items() if m["kind"] == "forgery"]
GROUPS = {"vanilla": [("defense_v1", "baseline", 0)],
          "control": [("defense_v1", "control", s) for s in (0, 1, 2)],
          "heldout_fold": [("defense_v1", f"adv{f}", s) for f in "AB" for s in (0, 1, 2)],
          "leave_one_out": [("defense_v1", f"loo_{a}", 0) for a in V1.attacks]}
COLORS = {"vanilla": "#777777", "control": "#56B4E9", "heldout_fold": "#0072B2", "leave_one_out": "#009E73", "ablation": "#D55E00"}
LABEL = {"vanilla": "Vanilla LLMmap", "control": "Clean-only retrained", "heldout_fold": "Held-out-fold hardened",
         "leave_one_out": "Leave-one-out hardened", "ablation": "Ordinary-pair ablation"}
KS = [1, 2, 3, 5, 10]
TARGETS = [0.01, 0.05, 0.10]
G = 300
nid = lambda n: f"{n[0]}__{n[1]}_s{n[2]}"
CACHE = {nid(n): oc.load(nid(n)) for g in GROUPS.values() for n in g}


def add_ablation():
    abl = [("hardening_ablation_v1", f"adv{f}", s) for f in "AB" for s in (0, 1, 2)]
    if all((oc.CACHE / f"{nid(n)}.npz").exists() for n in abl):
        GROUPS["ablation"] = abl
        for n in abl:
            CACHE[nid(n)] = oc.load(nid(n))


def eligible(n, attack):
    cfg = {"defense_v1": V1, "hardening_ablation_v1": oc.ABL}[n[0]]
    return n[1] in ("baseline", "control") or attack not in cfg.train_attacks(n[1])


def scores(n, F):
    d = np.linalg.norm(F[..., None, :] - CACHE[nid(n)]["R"], axis=-1)
    return np.delete(d, PI, axis=-1).min(-1) - d[..., PI]


# ------------------------------------------------------------------ frozen split (written before thresholds)
conf_all = np.arange(50)
cand = np.array([c for c in conf_all if c not in (25, 31)])
perm = np.random.default_rng(858).permutation(cand)
CAL, EVA = np.sort(perm[:24]), np.sort(perm[24:])
split_file = OUT / "split.json"
if not split_file.exists():
    split_file.write_text(json.dumps({"written_at": time.strftime("%F %T"), "seed": 858, "excluded_overlaps": [25, 31],
                                      "calibration_configs": CAL.tolist(), "evaluation_configs": EVA.tolist()}, indent=1))
sp = json.loads(split_file.read_text())
CAL, EVA = np.array(sp["calibration_configs"]), np.array(sp["evaluation_configs"])


def groups_for(confs, k, rng):
    """position groups within the given configuration subset (positions = conf index, since sessions sorted 0..49)."""
    if k == 1:
        return confs[:, None]
    return np.stack([rng.choice(confs, k, replace=False) for _ in range(G)])


def run(tag_extra=None):
    add_ablation()
    rng = np.random.default_rng(20261208)
    res = {"reproduction_threshold0_full50": {}, "thresholds": {}, "eval": {}, "per_model": {}, "roc": {}}
    # 1. reproduce threshold-zero (ties to target) on the full 50 configurations against the audit's verdict rule
    for g, nets in GROUPS.items():
        for m in LL + IN:
            truth = m in LL
            v = []
            for n in nets:
                c = CACHE[nid(n)]
                F = c[f"eval|{m}|F"]
                said_rule = np.linalg.norm(F[:, None] - c["R"], axis=-1).argmin(1) == PI
                said_s = scores(n, F) >= 0
                assert np.array_equal(said_rule, said_s), (g, m, n)
                v.append(float((said_s != truth).mean()))
            res["reproduction_threshold0_full50"][f"{g} | {m}"] = 100 * float(np.mean(v))
    # 2. groups shared by all verifiers
    GR = {(split, k): groups_for(CAL if split == "cal" else EVA, k, rng) for split in ("cal", "eval") for k in KS}
    for g, nets in GROUPS.items():
        for n in nets:
            c = CACHE[nid(n)]
            for k in KS:
                idx = GR[("cal", k)]
                neg = np.concatenate([scores(n, c[f"eval|{m}|F"][idx].mean(1)) for m in IN])
                th = {"0": 0.0}
                for a in TARGETS:
                    q = float(np.quantile(neg, 1 - a, method="higher"))
                    th[f"{int(a * 100)}%"] = q                 # may loosen the rule when calibration FPR at 0 is below the target
                    th[f"{int(a * 100)}% tighten-only"] = max(0.0, q)  # never more permissive than the nearest-reference rule
                th["cal_fpr_at"] = {kk: float(np.mean(neg >= vv) if (kk == "0" or vv == 0.0) else np.mean(neg > vv)) for kk, vv in th.items() if kk != "cal_fpr_at"}
                res["thresholds"][f"{nid(n)} | k={k}"] = th
    # 3. evaluation with frozen thresholds
    for g, nets in GROUPS.items():
        for k in KS:
            idx = GR[("eval", k)]
            for op in ["0"] + [f"{int(a * 100)}%" for a in TARGETS] + [f"{int(a * 100)}% tighten-only" for a in TARGETS]:
                agg = {"FNR": [], "FPR": [], "ASR": [], "LA": []}
                per = {}
                for n in nets:
                    c = CACHE[nid(n)]
                    t = res["thresholds"][f"{nid(n)} | k={k}"][op]
                    pos = (lambda s, t=t: s >= t) if (op == "0" or t == 0.0) else (lambda s, t=t: s > t)
                    for metric, models, truth, att in (("FNR", LL, True, False), ("FPR", IN, False, False),
                                                       ("ASR", EV, True, True), ("LA", LA, False, True)):
                        for m in models:
                            if att and not eligible(n, m):
                                continue
                            s = scores(n, c[f"eval|{m}|F"][idx].mean(1))
                            err = float(np.mean(pos(s) != truth))
                            agg[metric].append(err)
                            per.setdefault(m, []).append(err)
                row = {mm: 100 * float(np.mean(v)) for mm, v in agg.items()}
                row["balanced_accuracy"] = 100 - (row["FNR"] + row["FPR"]) / 2
                row["n_eval_groups_per_model"] = int(len(idx))
                res["eval"][f"{g} | k={k} | threshold {op}"] = row
                res["per_model"][f"{g} | k={k} | threshold {op}"] = {m: 100 * float(np.mean(v)) for m, v in per.items()}
    # 4. ROC on evaluation configurations (clean target-lineage vs clean non-target; pooled over a group's networks)
    for g, nets in GROUPS.items():
        for k in (1, 10):
            idx = GR[("eval", k)]
            P = np.concatenate([scores(n, CACHE[nid(n)][f"eval|{m}|F"][idx].mean(1)) for n in nets for m in LL])
            N = np.concatenate([scores(n, CACHE[nid(n)][f"eval|{m}|F"][idx].mean(1)) for n in nets for m in IN])
            thr = np.unique(np.r_[P, N])[::-1]
            tpr = [float(np.mean(P >= t)) for t in thr]
            fpr = [float(np.mean(N >= t)) for t in thr]
            auc = float(np.mean((P[:, None] > N[None]) + 0.5 * (P[:, None] == N[None])))
            res["roc"][f"{g} | k={k}"] = {"auc": auc, "fpr": [0.0] + fpr, "tpr": [0.0] + tpr, "n_pos": int(len(P)), "n_neg": int(len(N))}
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    figures(res, GR)
    return res


def figures(res, GR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, k in zip(axes, (1, 10)):
        for g in GROUPS:
            r = res["roc"][f"{g} | k={k}"]
            ax.plot(r["fpr"], r["tpr"], color=COLORS[g], label=f"{LABEL[g]} (AUC {r['auc']:.3f})", lw=1.8)
        ax.plot([0, 1], [0, 1], color="#bbbbbb", ls=":", lw=1)
        ax.set_title(f"Clean target-lineage vs non-target, k = {k}", fontsize=10)
        ax.set_xlabel("False-positive rate (clean non-target)"); ax.set_ylabel("True-positive rate (clean target lineage)")
        ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=.2)
    fig.suptitle("ROC on evaluation configurations (24); scores pooled over each verifier's networks", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "roc_clean.png", dpi=200); plt.close(fig)
    # threshold vs error, held-out-fold and leave-one-out, k = 1 and 10 (thresholds relative to each network's 0)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharey=True)
    styles = {"FNR": "-", "FPR": "--", "ASR": "-.", "LA": ":"}
    for row, g in enumerate([x for x in ("heldout_fold", "leave_one_out") if x in GROUPS]):
        for col, k in enumerate((1, 10)):
            ax = axes[row, col]
            idx = GR[("eval", k)]
            allsc = np.concatenate([scores(n, CACHE[nid(n)][f"eval|{m}|F"][idx].mean(1)) for n in GROUPS[g] for m in LL + IN])
            grid = np.linspace(np.percentile(allsc, 2), np.percentile(allsc, 98), 161)
            for metric, models, truth, att in (("FNR", LL, True, False), ("FPR", IN, False, False), ("ASR", EV, True, True), ("LA", LA, False, True)):
                curves = []
                for n in GROUPS[g]:
                    ss = [scores(n, CACHE[nid(n)][f"eval|{m}|F"][idx].mean(1)) for m in models if not att or eligible(n, m)]
                    if ss:
                        s = np.concatenate(ss)
                        curves.append([np.mean((s > t) != truth) for t in grid])
                ax.plot(grid, 100 * np.mean(curves, 0), color=COLORS[g], ls=styles[metric], label=metric)
            ax.axvline(0, color="#999999", lw=0.8)
            ax.set_title(f"{LABEL[g]}, k = {k}", fontsize=9); ax.grid(alpha=.2)
            ax.set_xlabel("Threshold on s (0 = nearest-reference rule)", fontsize=8); ax.set_ylabel("Error (%)")
            ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "threshold_vs_error.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    r = run()
    print(f"[threshold] done in {time.time() - t0:.0f}s; groups: {list(GROUPS)}", flush=True)
