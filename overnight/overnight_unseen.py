"""Overnight Task 4: false attribution of unseen non-target models (not in LLMmap's training set, our detector training
data or reference set). No retraining, no reference changes. Threshold 0 (nearest-reference rule) and the thresholds
frozen in Task 2 (runs/threshold_calibration_v1/results.json; chosen on reference non-target models only).
-> runs/unseen_negatives_v1/
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # run from the repo root: python overnight/<script>.py

import json
from pathlib import Path

import numpy as np

import overnight_cache as oc

OUT = Path("runs/unseen_negatives_v1")
(OUT / "figures").mkdir(exist_ok=True)
SEL = json.loads((OUT / "selection.json").read_text())
UNSEEN = [m["name"] for m in SEL["models"]]
V1 = oc.V1
PI = list(V1.bases).index(V1.parent)
role = {m["name"]: m["role"] for m in V1.eval_cfg["models"]}
REF_IN = [m for m, r in role.items() if r == "independent"]
GROUPS = {"vanilla": [("defense_v1", "baseline", 0)],
          "control": [("defense_v1", "control", s) for s in (0, 1, 2)],
          "heldout_fold": [("defense_v1", f"adv{f}", s) for f in "AB" for s in (0, 1, 2)],
          "leave_one_out": [("defense_v1", f"loo_{a}", 0) for a in V1.attacks]}
abl = [("hardening_ablation_v1", f"adv{f}", s) for f in "AB" for s in (0, 1, 2)]
if all((oc.CACHE / f"hardening_ablation_v1__{n[1]}_s{n[2]}.npz").exists() for n in abl):
    GROUPS["ablation"] = abl
COLORS = {"vanilla": "#777777", "control": "#56B4E9", "heldout_fold": "#0072B2", "leave_one_out": "#009E73", "ablation": "#D55E00"}
LABEL = {"vanilla": "Vanilla LLMmap", "control": "Clean-only retrained", "heldout_fold": "Held-out-fold hardened",
         "leave_one_out": "Leave-one-out hardened", "ablation": "Ordinary-pair ablation"}
nid = lambda n: f"{n[0]}__{n[1]}_s{n[2]}"
CACHE = {nid(n): oc.load(nid(n)) for g in GROUPS.values() for n in g}
TH = json.loads(Path("runs/threshold_calibration_v1/results.json").read_text())["thresholds"]
rng = np.random.default_rng(20261210)
KS = [1, 2, 3, 5, 10]


def score(n, F):
    d = np.linalg.norm(F[..., None, :] - CACHE[nid(n)]["R"], axis=-1)
    return np.delete(d, PI, -1).min(-1) - d[..., PI]


res = {"models": UNSEEN, "fpr": {}, "per_model": {}, "scores_k1": {}, "reference_nontarget_fpr_same_configs": {}}
for cond, ex in (("original", set()), ("excluded", {25, 31})):
    confs = np.array([c for c in range(50) if c not in ex])
    for k in KS:
        idx = confs[:, None] if k == 1 else np.stack([rng.choice(confs, k, replace=False) for _ in range(300)])
        for g, nets in GROUPS.items():
            for op in ("0", "1%", "5%", "10%", "1% tighten-only", "5% tighten-only", "10% tighten-only"):
                if op != "0" and g not in ("vanilla", "control", "heldout_fold", "leave_one_out", "ablation"):
                    continue
                per, ref = {}, []
                cells = []
                for n in nets:
                    key = f"{nid(n)} | k={k}"
                    if op != "0" and key not in TH:
                        continue
                    t = 0.0 if op == "0" else TH[key][op]
                    pos = (lambda s, t=t: s >= t) if (op == "0" or t == 0.0) else (lambda s, t=t: s > t)
                    for m in UNSEEN:
                        c = CACHE[nid(n)]
                        assert np.array_equal(c[f"unseen|{m}|conf"], np.arange(50)), m
                        fp = pos(score(n, c[f"unseen|{m}|F"][idx].mean(1))).astype(float)
                        per.setdefault(m, []).append(fp.mean())
                        cells.append(fp)
                    for m in REF_IN:
                        ref.append(pos(score(n, CACHE[nid(n)][f"eval|{m}|F"][idx].mean(1))).mean())
                if not cells:
                    continue
                M = np.stack(cells)  # [cells, groups]
                if k == 1:  # configuration bootstrap (sessions = configurations at k = 1)
                    pc = M.mean(0)
                    boot = pc[rng.integers(0, len(pc), (5000, len(pc)))].mean(1)
                    ci = [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))]
                else:
                    ci = None
                res["fpr"][f"{cond} | k={k} | {g} | threshold {op}"] = {"unseen_fpr_pct": 100 * float(M.mean()), "ci95_pct_k1_config_bootstrap": ci,
                                                                         "n_networks": len(nets), "n_units_per_model": int(len(idx))}
                res["per_model"][f"{cond} | k={k} | {g} | threshold {op}"] = {m: 100 * float(np.mean(v)) for m, v in per.items()}
                res["reference_nontarget_fpr_same_configs"][f"{cond} | k={k} | {g} | threshold {op}"] = 100 * float(np.mean(ref))
for g, nets in GROUPS.items():
    for m in UNSEEN + REF_IN:
        tag = "unseen" if m in UNSEEN else "eval"
        res["scores_k1"][f"{g} | {m}"] = np.concatenate([score(n, CACHE[nid(n)][f"{tag}|{m}|F"]) for n in nets]).round(4).tolist()
(OUT / "results.json").write_text(json.dumps(res, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
gs = list(GROUPS)
fig, axes = plt.subplots(len(gs), 1, figsize=(7, 1.9 * len(gs)), sharex=True)
for ax, g in zip(axes, gs):
    for m, ls in zip(UNSEEN, ("-", "--", ":")):
        ax.hist(res["scores_k1"][f"{g} | {m}"], bins=40, histtype="step", color=COLORS[g], ls=ls, lw=1.5, density=True, label=m)
    ax.hist(np.concatenate([res["scores_k1"][f"{g} | {m}"] for m in REF_IN]), bins=40, histtype="stepfilled", color="#dddddd",
            density=True, label="reference non-target models (pooled)", zorder=0)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(LABEL[g], fontsize=9, loc="left"); ax.grid(alpha=.2)
    ax.legend(fontsize=6.5, loc="upper left")
axes[-1].set_xlabel("Score s (> 0 = attributed to target under the nearest-reference rule), k = 1, all networks pooled")
fig.tight_layout(); fig.savefig(OUT / "figures" / "score_distributions.png", dpi=200); plt.close(fig)
print("[unseen] done", flush=True)
