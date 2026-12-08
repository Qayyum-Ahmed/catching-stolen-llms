"""Overnight Task 3: evaluate the ordinary-pair, attack-data retrained verifier (hardening_ablation_v1, p_adv = 0)
against vanilla LLMmap, clean-only retrained and held-out-fold hardened verifiers. Threshold 0 (nearest-reference
rule, ties to target). Reads the shared fingerprint cache (run overnight_cache.py --ablation first).
Previously generated GhostPrint / adaptive attacks are evaluated as TRANSFER to the new verifier, not as attacks
adapted to it. -> runs/hardening_ablation_v1/
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # run from the repo root: python overnight/<script>.py

import json
import time
from pathlib import Path

import numpy as np

import overnight_cache as oc

OUT = Path("runs/hardening_ablation_v1")
V1, ABL = oc.V1, oc.ABL
PI = list(V1.bases).index(V1.parent)
role = {m["name"]: m["role"] for m in V1.eval_cfg["models"]}
LL = [m for m, r in role.items() if r in ("parent", "parent_replicate", "derived")]
IN = [m for m, r in role.items() if r == "independent"]
EV = [a for a, m in V1.attacks.items() if m["kind"] == "evasion"]
LA = [a for a, m in V1.attacks.items() if m["kind"] == "forgery"]
GROUPS = {"vanilla": [("defense_v1", "baseline", 0)],
          "control": [("defense_v1", "control", s) for s in (0, 1, 2)],
          "ablation": [("hardening_ablation_v1", f"adv{f}", s) for f in "AB" for s in (0, 1, 2)],
          "heldout_fold": [("defense_v1", f"adv{f}", s) for f in "AB" for s in (0, 1, 2)]}
CFG = {"defense_v1": V1, "hardening_ablation_v1": ABL}
EX = {"eval": {25, 31}, "gp": {25, 31}, "agp": {25, 31}, "ad3": {25, 31, 120}}
nid = lambda n: f"{n[0]}__{n[1]}_s{n[2]}"
CACHE = {nid(n): oc.load(nid(n)) for g in GROUPS.values() for n in g}
rng = np.random.default_rng(20261209)
B = 10000


def eligible(n, a):
    return n[1] in ("baseline", "control") or a not in CFG[n[0]].train_attacks(n[1])


def err(n, tag, name, truth, F=None):
    c = CACHE[nid(n)]
    F = c[f"{tag}|{name}|F"] if F is None else F
    return (np.linalg.norm(F[..., None, :] - c["R"], axis=-1).argmin(-1) == PI) != truth


def conf(n, tag, name):
    return CACHE[nid(n)][f"{tag}|{name}|conf"]


def keep(c, tag, cond):
    return np.ones(len(c), bool) if cond == "original" else ~np.isin(c, list(EX[tag]))


COHORTS = {"FNR": ("eval", LL, True, False), "FPR": ("eval", IN, False, False), "ASR": ("eval", EV, True, True),
           "LA": ("eval", LA, False, True),
           "GhostPrint-guided": ("gp", [f"gp-{a}" for a in oc.GP_ATTACKS], None, True),
           "adaptive GhostPrint (1 round, transfer)": ("agp", [f"agp-{a}" for a in oc.GP_ATTACKS], None, True)}


def attack_of(name):
    return name.split("-", 1)[1] if name.startswith(("gp-", "agp-")) else name


def truth_of(name):
    a = attack_of(name)
    return (V1.attacks[a]["kind"] == "evasion") if a in V1.attacks else (name in LL)


def per_conf(g, metric, cond):
    tag, models, truth, att = COHORTS[metric]
    cells, cc = [], None
    for m in models:
        t = truth_of(m) if truth is None else truth
        for n in GROUPS[g]:
            if att and not eligible(n, attack_of(m)):
                continue
            c = conf(n, tag, m)
            k = keep(c, tag, cond)
            cells.append(err(n, tag, m, t)[k].astype(float))
            cc = c[k]
    return np.stack(cells).mean(0), len(cells)


def paired(d):
    n = len(d)
    boot = d[rng.integers(0, n, (B, n))].mean(1)
    flips = (d[None] * rng.choice([-1.0, 1.0], (B, n))).mean(1)
    b = int(np.sum(np.abs(flips) >= abs(d.mean()) - 1e-12))
    return {"diff_pts": 100 * float(d.mean()), "ci95_pts": [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))],
            "p_signflip": (b + 1) / (B + 1), "n_configs": n}


def holm(ps):
    o, m, adj, run = np.argsort(ps), len(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


FAMILY = {"written_at": time.strftime("%F %T"),
          "F_ablation": "k=1, paired by configuration: ablation minus held-out-fold hardened and ablation minus clean-only, "
                        "on {FNR, FPR, ASR, LA} (8 tests); Holm within the family, separately for original and excluded"}
OUT.mkdir(exist_ok=True)
(OUT / "family.json").write_text(json.dumps(FAMILY, indent=1))
res = {"rates_k1": {}, "tests": {}, "per_model": {}, "per_network": {}, "multi_session": {}, "adaptive_transfer": {}, "training_cost": {}}
for cond in ("original", "excluded"):
    for g in GROUPS:
        for metric in COHORTS:
            v, ncell = per_conf(g, metric, cond)
            boot = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
            res["rates_k1"][f"{cond} | {g} | {metric}"] = {"rate_pct": 100 * float(v.mean()), "n_cells": ncell, "n_configs": len(v),
                                                            "ci95_pct": [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))]}
        acc = 100 - (res["rates_k1"][f"{cond} | {g} | FNR"]["rate_pct"] * len(LL) + res["rates_k1"][f"{cond} | {g} | FPR"]["rate_pct"] * len(IN)) / (len(LL) + len(IN))
        res["rates_k1"][f"{cond} | {g} | clean accuracy"] = {"rate_pct": acc}
    tests = {}
    for other in ("heldout_fold", "control"):
        for metric in ("FNR", "FPR", "ASR", "LA"):
            a, _ = per_conf("ablation", metric, cond)
            b, _ = per_conf(other, metric, cond)
            tests[f"ablation - {other} | {metric}"] = paired(a - b)
    adj = holm(np.array([t["p_signflip"] for t in tests.values()]))
    for (k, t), p in zip(tests.items(), adj):
        t["p_holm"], t["significant_holm_0.05"] = float(p), bool(p < 0.05)
    res["tests"][cond] = tests
    # per model and per network
    for g in GROUPS:
        for metric in ("FNR", "FPR", "ASR", "LA"):
            tag, models, truth, att = COHORTS[metric]
            for m in models:
                vals = [err(n, tag, m, truth)[keep(conf(n, tag, m), tag, cond)].mean() for n in GROUPS[g] if not att or eligible(n, m)]
                res["per_model"][f"{cond} | {g} | {m}"] = 100 * float(np.mean(vals))
        if g in ("ablation", "heldout_fold"):
            for n in GROUPS[g]:
                row = {}
                for metric in ("FNR", "FPR", "ASR", "LA"):
                    tag, models, truth, att = COHORTS[metric]
                    ms = [m for m in models if not att or eligible(n, m)]
                    row[metric] = 100 * float(np.mean([err(n, tag, m, truth)[keep(conf(n, tag, m), tag, cond)].mean() for m in ms]))
                res["per_network"][f"{cond} | {g} | {n[1]}_s{n[2]}"] = row
    # multi-session, identical groups across verifiers, configurations resampled with groups redrawn per replicate
    c0 = conf(GROUPS["vanilla"][0], "eval", LL[0])
    pos0 = np.where(keep(c0, "eval", cond))[0]
    for k in (2, 3, 5, 10):
        reps = {(g, m): [] for g in GROUPS for m in ("FNR", "FPR", "ASR", "LA")}
        point = {}
        for r in range(501):
            pos = pos0 if r == 0 else pos0[rng.integers(0, len(pos0), len(pos0))]
            idx = np.stack([pos[rng.choice(len(pos), k, replace=False)] for _ in range(300 if r == 0 else 100)])
            for g in GROUPS:
                for metric in ("FNR", "FPR", "ASR", "LA"):
                    tag, models, truth, att = COHORTS[metric]
                    vals = [err(n, tag, m, truth, CACHE[nid(n)][f"{tag}|{m}|F"][idx].mean(1)).mean()
                            for m in models for n in GROUPS[g] if not att or eligible(n, m)]
                    (point.__setitem__((g, metric), float(np.mean(vals))) if r == 0 else reps[(g, metric)].append(float(np.mean(vals))))
        for (g, metric), v in reps.items():
            res["multi_session"][f"{cond} | k={k} | {g} | {metric}"] = {"rate_pct": 100 * point[(g, metric)],
                                                                         "ci95_pct": [100 * float(np.percentile(v, 2.5)), 100 * float(np.percentile(v, 97.5))]}
    # transfer of the previously generated adaptive attacks (generated against defense_v1 networks)
    for a in oc.AD3_ATTACKS:
        other = [f for f in "AB" if f != V1.attacks[a]["fold"]][0]
        truth = V1.attacks[a]["kind"] == "evasion"
        for g in ("ablation", "heldout_fold"):
            nets = [n for n in GROUPS[g] if n[1] == f"adv{other}"]
            row = {}
            for t, name in (("plain", a), ("r1", f"agp-{a}"), ("r3", f"agp3-{a}")):
                c = conf(nets[0], "ad3", name)
                row[t] = np.mean([err(n, "ad3", name, truth)[keep(c, "ad3", cond)] for n in nets], 0)
            out = {t: 100 * float(v.mean()) for t, v in row.items()}
            out["r3-plain"] = paired(row["r3"] - row["plain"])
            res["adaptive_transfer"][f"{cond} | {a} | {g} (fold {other}, 3 seeds)"] = out
for n in GROUPS["ablation"] + GROUPS["heldout_fold"] + GROUPS["control"]:
    j = json.loads(Path(f"runs/{n[0]}/nets/{n[1]}_s{n[2]}.json").read_text())
    res["training_cost"][nid(n)] = {"seconds": j["seconds"], "best_epoch": j["best_epoch"], "epochs_run": len(j["history"])}
(OUT / "results.json").write_text(json.dumps(res, indent=1))
print("[ablation] done", flush=True)
