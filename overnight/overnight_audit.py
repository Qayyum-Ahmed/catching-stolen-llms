"""Overnight Task 1: statistical audit. Reads the shared fingerprint cache (overnight_cache.py); no training.

Unit of resampling = prompt configuration (shared by every model and every network), so all inference is
"conditional on the evaluated models and networks" unless labelled model-level.
  1. verification: configuration matching by index AND by the query text each model actually received
  2. reproduction of the saved statistics (point estimates must match exactly)
  3. corrected single-session inference: paired configuration bootstrap CIs + paired sign-flip permutation tests
     with (b+1)/(B+1) p-values; Holm within pre-registered families; original and overlap-excluded
  4. model-level (two-stage) bootstrap, exploratory
  5. per-network / per-seed variation
  6. multi-session (k > 1): configuration bootstrap with k-session groups redrawn inside every replicate,
     identical groups across all verifiers (paired)
-> runs/statistical_audit_v1/
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # run from the repo root: python overnight/<script>.py

import ast
import json
import time
from pathlib import Path

import numpy as np

import overnight_cache as oc

OUT = Path("runs/statistical_audit_v1")
EX = {"eval": {25, 31}, "gp": {25, 31}, "agp": {25, 31}, "ad3": {25, 31, 120}, "rw": {25}}
B_TEST, B_K, G_K = 10000, 1000, 100
KS = [1, 2, 3, 5, 10]
t_start = time.time()

# ------------------------------------------------------------------ 0. pre-registered families (written first)
FAMILIES = {
    "written_at": time.strftime("%F %T"),
    "note": "Families fixed before any corrected significance was computed. Holm is applied within each family, "
            "separately for the original and the overlap-excluded analysis.",
    "F_clean": "hardened/control minus vanilla, k=1, on clean FNR and clean FPR: {control, held-out-fold, leave-one-out} x {FNR, FPR} (6 tests)",
    "F_attack": "hardened/control minus vanilla, k=1, on evasion ASR and look-alike false attribution: {control, held-out-fold, leave-one-out} x {ASR, LA} (6 tests)",
    "F_ghostprint": "GhostPrint-guided minus plain probe-tuning, held-out-fold verifier (3 seeds, held-out fold), k=1, paired by configuration: 4 attacks (4 tests)",
    "F_adaptive": "adaptive rounds minus plain, k=1, paired over the 150 extended configurations: 2 attacks x {guiding network, other seeds, leave-one-out} x {1 round, 3 rounds} (12 tests)",
}
OUT.mkdir(exist_ok=True)
(OUT / "families.json").write_text(json.dumps(FAMILIES, indent=1))

V1, RW = oc.V1, oc.RW
PI = list(V1.bases).index(V1.parent)
role = {m["name"]: m["role"] for m in V1.eval_cfg["models"]}
LL = [m for m, r in role.items() if r in ("parent", "parent_replicate", "derived")]
IN = [m for m, r in role.items() if r == "independent"]
EV = [a for a, m in V1.attacks.items() if m["kind"] == "evasion"]
LA = [a for a, m in V1.attacks.items() if m["kind"] == "forgery"]
GROUPS = {"vanilla": [("defense_v1", "baseline", 0)],
          "control": [("defense_v1", "control", s) for s in (0, 1, 2)],
          "heldout_fold": [("defense_v1", f"adv{f}", s) for f in "AB" for s in (0, 1, 2)],
          "leave_one_out": [("defense_v1", f"loo_{a}", 0) for a in V1.attacks]}
CFG = {"defense_v1": V1, "defense_rw_v1": RW}
nid = lambda n: f"{n[0]}__{n[1]}_s{n[2]}"
CACHE = {nid(n): oc.load(nid(n)) for g in GROUPS.values() for n in g}


def eligible(n, attack):
    cfg = CFG[n[0]]
    return n[1] in ("baseline", "control") or attack not in cfg.train_attacks(n[1])


def said(n, tag, name, F=None):
    c = CACHE[nid(n)]
    if F is None:
        F = c[f"{tag}|{name}|F"]
    d = np.linalg.norm(F[..., None, :] - c["R"], axis=-1)
    return d.argmin(-1) == PI


def conf_of(n, tag, name):
    return CACHE[nid(n)][f"{tag}|{name}|conf"]


# ------------------------------------------------------------------ 1. verification of configuration matching
def rows(run, name):
    from dfp.defense import load_rows
    return {int(r["conf_idx"]): [t[0] for t in (ast.literal_eval(r["traces"]) if isinstance(r["traces"], str) else r["traces"])]
            for r in load_rows(V1.runs, run, name)}


ver = {"prompt_conf_files": {}, "query_text_alignment": {}}
std = json.load(open("runs/llama32_1b_attacks_v2/prompt_confs.json"))
keyc = lambda c: json.dumps(c, sort_keys=True)
for run in ("ghostprint_eval_v1", "ghostprint_adaptive_v1", "rewrite_filter_v1", "adaptive3_eval_v1"):
    d = json.load(open(f"runs/{run}/prompt_confs.json"))
    ver["prompt_conf_files"][run] = {"n": len(d), "first50_identical_to_standard": all(keyc(a) == keyc(b) for a, b in zip(d[:50], std))}
ref_q = rows(V1.eval_run, V1.parent)
for tag, run, name in oc.session_sets():
    q = rows(run, name)
    mism = [c for c in q if c in ref_q and q[c] != ref_q[c]]
    ver["query_text_alignment"][f"{run}/{name}"] = {"n_sessions": len(q), "confs": [min(q), max(q)],
                                                    "mismatch_vs_target_eval_on_shared_confs": mism}
ad3_ref = rows("adaptive3_eval_v1", "llama-1b-evade-gemma")
for n in ("olmo-2-1b-forge-llama", "agp3-olmo-2-1b-forge-llama", "agp-llama-1b-evade-gemma"):
    q = rows("adaptive3_eval_v1", n)
    ver["query_text_alignment"][f"adaptive3_eval_v1/{n} vs llama-1b-evade-gemma (all 150)"] = [c for c in q if q[c] != ad3_ref.get(c)]
ver["all_aligned"] = all(not v["mismatch_vs_target_eval_on_shared_confs"] for k, v in ver["query_text_alignment"].items() if isinstance(v, dict)) \
    and all(not v for k, v in ver["query_text_alignment"].items() if isinstance(v, list)) \
    and all(v["first50_identical_to_standard"] for v in ver["prompt_conf_files"].values())
(OUT / "verification.json").write_text(json.dumps(ver, indent=1))
print("[audit] verification all_aligned =", ver["all_aligned"], flush=True)


# ------------------------------------------------------------------ per-configuration error matrices (k = 1)
def cohort_matrix(group, models, truth, tag="eval", attack_rule=False):
    """per-configuration error averaged over (model, eligible network) cells; returns conf array, [cells, confs]."""
    cells, conf = [], None
    for m in models:
        for n in GROUPS[group]:
            if attack_rule and not eligible(n, m):
                continue
            e = (said(n, tag, m) != truth).astype(float)
            c = conf_of(n, tag, m)
            if conf is None:
                conf = c
            assert np.array_equal(conf, c)
            cells.append(e)
    return conf, np.stack(cells)


METRICS = {"FNR": (LL, True, False), "FPR": (IN, False, False), "ASR": (EV, True, True), "LA": (LA, False, True)}
MAT = {(g, m): cohort_matrix(g, METRICS[m][0], METRICS[m][1], attack_rule=METRICS[m][2]) for g in GROUPS for m in METRICS}

# ------------------------------------------------------------------ 2. reproduction
fb = json.load(open("runs/feedback_v1/results.json"))
fb2 = json.load(open("runs/feedback_v1/results2.json"))
gmap = {"vanilla": "baseline", "heldout_fold": "adv", "leave_one_out": "loo"}
repro = {}
for g, k in gmap.items():
    old = fb["A_clean_errors_k1"][k]
    # saved analysis averaged over networks first, then models: identical to the mean over cells when every model has all networks
    repro[f"clean FNR {g}"] = {"saved": old["false_negative_rate"], "recomputed": float(MAT[(g, 'FNR')][1].mean())}
    repro[f"clean FPR {g}"] = {"saved": old["false_positive_rate"], "recomputed": float(MAT[(g, 'FPR')][1].mean())}
agg = json.load(open("runs/defense_rw_v1/aggregate/scores.json"))
for (g, m), (conf, M) in MAT.items():
    keys = {"FNR": LL, "FPR": IN, "ASR": EV, "LA": LA}[m]
    rws = [r for r in agg if r["k"] == 1 and r["net"] == "defense_v1" and r["key"].split("|")[1] in keys and r["key"].startswith("orig|")
           and ((g == "vanilla" and r["variant"] == "baseline") or (g == "control" and r["variant"] == "control")
                or (g == "heldout_fold" and r["variant"].startswith("adv")) or (g == "leave_one_out" and r["variant"].startswith("loo")))]
    if rws:
        repro[f"aggregate k=1 {m} {g}"] = {"saved": float(np.average([1 - r["acc"] for r in rws], weights=[r["n"] for r in rws])),
                                           "recomputed": float(M.mean())}


def ghost_cells(a, tag):
    other = [f for f in "AB" if f != V1.attacks[a]["fold"]][0]
    truth = V1.attacks[a]["kind"] == "evasion"
    nets_ = [("defense_v1", f"adv{other}", s) for s in (0, 1, 2)]
    name = a if tag == "eval" else f"gp-{a}"
    return conf_of(nets_[0], tag, name), np.mean([(said(n, tag, name) != truth).astype(float) for n in nets_], 0)


for a in oc.GP_ATTACKS:
    c0, x = ghost_cells(a, "eval")
    c1, y = ghost_cells(a, "gp")
    assert np.array_equal(c0, c1)
    old = fb["C_attack_significance"][f"slide18|{a}"]
    repro[f"ghostprint {a}"] = {"saved_diff": old["diff"], "recomputed_diff": float(y.mean() - x.mean())}

AD3_GROUPS = lambda a: {"guiding network": [("defense_v1", f"adv{[f for f in 'AB' if f != V1.attacks[a]['fold']][0]}", 0)],
                        "other seeds": [("defense_v1", f"adv{[f for f in 'AB' if f != V1.attacks[a]['fold']][0]}", s) for s in (1, 2)],
                        "leave-one-out": [("defense_v1", f"loo_{a}", 0)]}
AD3 = {}
for a in oc.AD3_ATTACKS:
    truth = V1.attacks[a]["kind"] == "evasion"
    for g, nets_ in AD3_GROUPS(a).items():
        per = {}
        for t, name in (("plain", a), ("r1", f"agp-{a}"), ("r3", f"agp3-{a}")):
            per[t] = (np.mean([(said(n, "ad3", name) != truth).astype(float) for n in nets_], 0), conf_of(nets_[0], "ad3", name))
        assert all(np.array_equal(per[t][1], per["plain"][1]) for t in per)
        AD3[(a, g)] = per
        old = fb2["C2_slide19_paired"][f"{a} | {g.replace('guiding network', 'net it attacked (white-box)').replace('other seeds', 'other seeds (black-box)').replace('leave-one-out', 'trained on 9 (black-box)')}"]
        repro[f"adaptive {a} {g} r3-plain"] = {"saved_diff": old["r3-plain"]["diff"], "recomputed_diff": float((per["r3"][0] - per["plain"][0]).mean())}
mx = max(abs(v.get("saved", v.get("saved_diff")) - v.get("recomputed", v.get("recomputed_diff"))) for v in repro.values())
repro["max_abs_difference"] = float(mx)
(OUT / "reproduction.json").write_text(json.dumps(repro, indent=1))
print(f"[audit] reproduction max |diff| = {mx:.2e}", flush=True)

# ------------------------------------------------------------------ 3. corrected single-session inference
rng = np.random.default_rng(20261207)


def paired_test(d, B=B_TEST):
    """d: per-configuration paired differences. Bootstrap percentile CI over configurations; two-sided sign-flip
    permutation p with (b+1)/(B+1) correction."""
    d = np.asarray(d, float)
    n = len(d)
    boot = d[rng.integers(0, n, (B, n))].mean(1)
    flips = (d[None] * rng.choice([-1.0, 1.0], (B, n))).mean(1)
    b = int(np.sum(np.abs(flips) >= abs(d.mean()) - 1e-12))
    return {"n_configs": n, "diff_pts": 100 * float(d.mean()), "ci95_pts": [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))],
            "p_signflip": (b + 1) / (B + 1), "n_resamples": B}


def holm(ps):
    order = np.argsort(ps)
    m, adj, run = len(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def keep_mask(conf, tag, cond):
    return np.ones(len(conf), bool) if cond == "original" else ~np.isin(conf, list(EX[tag]))


RES = {}
for cond in ("original", "excluded"):
    fam = {}
    # rates with configuration-cluster CIs
    for (g, m), (conf, M) in MAT.items():
        k = keep_mask(conf, "eval", cond)
        pc = M[:, k].mean(0)
        boot = pc[rng.integers(0, len(pc), (B_TEST, len(pc)))].mean(1)
        RES[f"{cond} | rate | {g} | {m}"] = {"rate_pct": 100 * float(pc.mean()), "ci95_pct": [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))],
                                            "n_configs": int(k.sum()), "n_cells": int(M.shape[0]), "unit": "configuration (conditional on models and networks)"}
    for fname, metrics in (("F_clean", ("FNR", "FPR")), ("F_attack", ("ASR", "LA"))):
        tests = {}
        for g in ("control", "heldout_fold", "leave_one_out"):
            for m in metrics:
                conf, Mg = MAT[(g, m)]
                _, Mv = MAT[("vanilla", m)]
                k = keep_mask(conf, "eval", cond)
                tests[f"{g} - vanilla | {m}"] = paired_test(Mg[:, k].mean(0) - Mv[:, k].mean(0))
        fam[fname] = tests
    tests = {}
    for a in oc.GP_ATTACKS:
        c0, x = ghost_cells(a, "eval")
        _, y = ghost_cells(a, "gp")
        k = keep_mask(c0, "gp", cond)
        tests[a] = paired_test(y[k] - x[k])
        tests[a].update({"plain_pct": 100 * float(x[k].mean()), "ghostprint_pct": 100 * float(y[k].mean())})
    fam["F_ghostprint"] = tests
    tests = {}
    for (a, g), per in AD3.items():
        k = keep_mask(per["plain"][1], "ad3", cond)
        for t in ("r1", "r3"):
            tests[f"{a} | {g} | {t}-plain"] = paired_test(per[t][0][k] - per["plain"][0][k])
            tests[f"{a} | {g} | {t}-plain"].update({"plain_pct": 100 * float(per["plain"][0][k].mean()), f"{t}_pct": 100 * float(per[t][0][k].mean())})
    fam["F_adaptive"] = tests
    for f, tests in fam.items():
        names = list(tests)
        adj = holm(np.array([tests[n]["p_signflip"] for n in names]))
        for n, pa in zip(names, adj):
            tests[n]["p_holm"] = float(pa)
            tests[n]["significant_holm_0.05"] = bool(pa < 0.05)
    RES[f"{cond} | families"] = fam
print("[audit] single-session tests done", flush=True)

# ------------------------------------------------------------------ 4. model-level two-stage bootstrap (exploratory)
ML = {}
for cond in ("original", "excluded"):
    for g in ("vanilla", "control", "heldout_fold", "leave_one_out"):
        for m, (models, truth, att) in METRICS.items():
            per_model = []
            for mod in models:
                nets_ = [n for n in GROUPS[g] if not att or eligible(n, mod)]
                E = np.stack([(said(n, "eval", mod) != truth).astype(float) for n in nets_])
                conf = conf_of(nets_[0], "eval", mod)
                per_model.append(E[:, keep_mask(conf, "eval", cond)])
            nconf = per_model[0].shape[1]
            reps = []
            for _ in range(2000):
                mi = rng.integers(0, len(per_model), len(per_model))
                ci = rng.integers(0, nconf, nconf)
                vals = []
                for i in mi:
                    E = per_model[i]
                    ni = rng.integers(0, E.shape[0], E.shape[0])
                    vals.append(E[ni][:, ci].mean())
                reps.append(np.mean(vals))
            ML[f"{cond} | {g} | {m}"] = {"rate_pct": 100 * float(np.mean([E.mean() for E in per_model])),
                                         "model_level_ci95_pct": [100 * float(np.percentile(reps, 2.5)), 100 * float(np.percentile(reps, 97.5))],
                                         "n_models": len(per_model),
                                         "per_model_pct": {mod: 100 * float(E.mean()) for mod, E in zip(models, per_model)}}
RES["model_level"] = ML
print("[audit] model-level bootstrap done", flush=True)

# ------------------------------------------------------------------ 5. per-network variation
PN = {}
for cond in ("original", "excluded"):
    for g in ("control", "heldout_fold", "leave_one_out"):
        for n in GROUPS[g]:
            row = {}
            for m, (models, truth, att) in METRICS.items():
                ms = [x for x in models if not att or eligible(n, x)]
                if not ms:
                    continue
                vals = [(said(n, "eval", x) != truth)[keep_mask(conf_of(n, "eval", x), "eval", cond)].mean() for x in ms]
                row[m] = 100 * float(np.mean(vals))
                row[f"{m}_models"] = ms if att else len(ms)
            PN[f"{cond} | {g} | {n[1]}_s{n[2]}"] = row
    for g in ("control", "heldout_fold"):
        for m in METRICS:
            v = [PN[f"{cond} | {g} | {n[1]}_s{n[2]}"].get(m) for n in GROUPS[g]]
            v = [x for x in v if x is not None]
            PN[f"{cond} | {g} | spread | {m}"] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "min": float(min(v)), "max": float(max(v)), "n_networks": len(v)}
RES["per_network"] = PN
print("[audit] per-network done", flush=True)

# ------------------------------------------------------------------ 6. multi-session, groups redrawn inside each replicate
def ksession_errors(tag, name, truth, nets_, idx):
    """idx: [G, k] session positions; returns error rate over groups for each network, shape [len(nets_)]"""
    out = []
    for n in nets_:
        F = CACHE[nid(n)][f"{tag}|{name}|F"]
        out.append(float((said(n, tag, name, F[idx].mean(1)) != truth).mean()))
    return out


MS = {}
grp_nets = {g: GROUPS[g] for g in GROUPS}
for cond in ("original", "excluded"):
    conf = conf_of(GROUPS["vanilla"][0], "eval", LL[0])
    base_pos = np.where(keep_mask(conf, "eval", cond))[0]
    for k in KS[1:]:
        reps = {(g, m): [] for g in GROUPS for m in METRICS}
        diffs = {(g, m): [] for g in ("control", "heldout_fold", "leave_one_out") for m in METRICS}
        point = {}
        for r in range(B_K + 1):  # r = 0: point estimate on the original configurations (no resampling)
            pos = base_pos if r == 0 else base_pos[rng.integers(0, len(base_pos), len(base_pos))]
            G = 300 if r == 0 else G_K
            idx = np.stack([pos[rng.choice(len(pos), k, replace=False)] for _ in range(G)])  # same groups for every verifier
            rate = {}
            for g in GROUPS:
                for m, (models, truth, att) in METRICS.items():
                    vals = []
                    for mod in models:
                        nets_ = [n for n in GROUPS[g] if not att or eligible(n, mod)]
                        vals += ksession_errors("eval", mod, truth, nets_, idx)
                    rate[(g, m)] = float(np.mean(vals))
            if r == 0:
                point = rate
            else:
                for key in reps:
                    reps[key].append(rate[key])
                for (g, m) in diffs:
                    diffs[(g, m)].append(rate[(g, m)] - rate[("vanilla", m)])
        for (g, m), v in reps.items():
            MS[f"{cond} | k={k} | {g} | {m}"] = {"rate_pct": 100 * point[(g, m)], "ci95_pct": [100 * float(np.percentile(v, 2.5)), 100 * float(np.percentile(v, 97.5))]}
        for (g, m), v in diffs.items():
            MS[f"{cond} | k={k} | {g} - vanilla | {m}"] = {"diff_pts": 100 * (point[(g, m)] - point[("vanilla", m)]),
                                                           "ci95_pts": [100 * float(np.percentile(v, 2.5)), 100 * float(np.percentile(v, 97.5))]}
        print(f"[audit] multi-session {cond} k={k} done ({time.time() - t_start:.0f}s)", flush=True)
        (OUT / "results.json").write_text(json.dumps({**RES, "multi_session": MS}, indent=1))
RES["multi_session"] = MS
RES["settings"] = {"B_tests": B_TEST, "B_multisession": B_K, "groups_per_replicate": G_K, "groups_point_estimate": 300,
                   "rng_seed": 20261207, "exclusions": {k: sorted(v) for k, v in EX.items()}, "runtime_s": time.time() - t_start}
(OUT / "results.json").write_text(json.dumps(RES, indent=1))
print(f"[audit] done in {time.time() - t_start:.0f}s", flush=True)
