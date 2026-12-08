"""Sensitivity analysis: exclude evaluation prompt configurations that exactly match a training configuration.

Overlaps (zero-based indices, exact match on every field of the saved prompt configuration):
  detector validation conf 20  == standard eval conf 31  (greedy decoding)   [also adaptive eval 31]
  attack-training conf 12      == standard eval conf 25                      [also adaptive eval 25]
  detector training conf 12    == attack-training conf 75 == adaptive eval conf 120
Exclusions: standard 50-session evaluations (clean, attacks, GhostPrint, adaptive GhostPrint round 1,
rewriting [confs 0-29]) drop {25, 31}; the 150-session adaptive evaluation drops {25, 31, 120}.

Recomputes, with ORIGINAL vs EXCLUDED side by side:
  P1  multi-session verdicts (k = 1, 2, 3, 5, 10) with the unchanged dfp.aggregate._score code
  P2  clean FNR / FPR at k = 1 with session-bootstrap CIs and the paired hardened-vs-vanilla test
  P3  probe-tuning vs probe-tuning + GhostPrint selection (unpaired, held-out-fold networks)
  P4  plain vs 1 / 3 adaptive GhostPrint rounds (paired sign-flip test, 150 or 147 sessions)
Writes only to runs/sensitivity_overlap_v1/. Needs the embeddings and networks rebuilt by the fast path in the README. No existing artifact is modified; no model is retrained.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from the repo root: python analysis/sensitivity_overlap.py

import json
from pathlib import Path

import numpy as np

from dfp import aggregate
from dfp.defense import DefenseConfig, _load_net, fingerprints, load_emb
from dfp.published import PubConfig
from dfp.rwdefense import RWConfig, _items, _netgroup

OUT = Path("runs/sensitivity_overlap_v1")
OUT.mkdir(exist_ok=True)
EX_STD, EX_ADA = {25, 31}, {25, 31, 120}
ALL = set(range(1000))
rcfg, pv2 = RWConfig("configs/defense_rw_v1.yaml"), PubConfig("configs/published_v2.yaml")
v1 = pv2.dcfg
ci95 = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
res = {"exclusions": {"standard_eval": sorted(EX_STD), "adaptive_eval": sorted(EX_ADA)}}

# ------------------------------------------------------------------ P1 multi-session (unchanged code path)
items = _items(rcfg, pv2)


def excluded_items(items):
    out = []
    for it in items:
        it = dict(it)
        base = it["confs"] if it.get("confs") is not None else ALL
        it["confs"] = set(base) - EX_STD
        out.append(it)
    return out


def run_agg(items):
    rng = np.random.default_rng(0)  # same seed and order as dfp.aggregate.run
    return aggregate._score(v1, items, rng) + [r for r in aggregate._score(rcfg, items, rng) if r["variant"] != "baseline"]


p = OUT / "agg_original.json"
if not p.exists():
    p.write_text(json.dumps(run_agg(items)))
p = OUT / "agg_excluded.json"
if not p.exists():
    p.write_text(json.dumps(run_agg(excluded_items(items))))
orig, excl = json.loads((OUT / "agg_original.json").read_text()), json.loads((OUT / "agg_excluded.json").read_text())

saved = json.loads(Path("runs/defense_rw_v1/aggregate/scores.json").read_text())
key = lambda r: (r["net"], r["variant"], r["seed"], r["key"], r["k"])
sv = {key(r): r["acc"] for r in saved}
diff = [abs(sv[key(r)] - r["acc"]) for r in orig if key(r) in sv]
res["P1_reproduction_check"] = {"rows_matched": len(diff), "rows_saved": len(saved), "max_abs_diff": float(max(diff)),
                                "n_rows_exact": int(sum(d < 1e-12 for d in diff))}

role = {m["name"]: m["role"] for m in rcfg.eval_cfg["models"]}
clean = [f"orig|{m}" for m, r in role.items() if not r.endswith("_attack")]
llama_clean = [f"orig|{m}" for m, r in role.items() if r in ("parent", "parent_replicate", "derived")]
indep_clean = [f"orig|{m}" for m, r in role.items() if r == "independent"]
ev = [f"orig|{a}" for a, m in rcfg.attacks.items() if m["kind"] == "evasion"]
fo = [f"orig|{a}" for a, m in rcfg.attacks.items() if m["kind"] == "forgery"]
allkeys = {r["key"] for r in orig}
rw_llama = [k for k in allkeys if k.startswith("rw|") and role.get(k.split("|")[1]) in ("parent", "derived")]
rw_ind = [k for k in allkeys if k.startswith("rw|") and role.get(k.split("|")[1]) == "independent"]
gp = [k for k in allkeys if k.startswith("gp|")]
agp = [k for k in allkeys if k.startswith("agp|")]
METRICS = [("clean accuracy", clean, True), ("FNR, clean target-derived models", llama_clean, False),
           ("FPR, clean non-target models", indep_clean, False), ("evasion ASR", ev, False),
           ("look-alike false attribution", fo, False), ("GhostPrint-guided ASR", gp, False),
           ("adaptive GhostPrint (1 round) ASR", agp, False), ("rewritten target-derived missed", rw_llama, False),
           ("rewritten non-target called target", rw_ind, False)]
GROUPS = ["baseline", "control", "adv (held-out fold)", "loo", "adv + rewrite-aware (new)"]


def table(rows):
    for r in rows:
        r["g"] = _netgroup(r, rcfg)
    out = {}
    for g in GROUPS:
        for name, keys, is_acc in METRICS:
            for k in aggregate.KS:
                s = [r for r in rows if r["g"] == g and r["k"] == k and r["key"] in keys]
                w = sum(r["n"] for r in s)
                if not w:
                    continue
                mis = sum((1 - r["acc"]) * r["n"] for r in s) / w
                out[f"{g} | {name} | k={k}"] = 1 - mis if is_acc else mis
    return out


T0, T1 = table(orig), table(excl)
res["P1_multisession"] = {k: {"original": T0[k], "excluded": T1.get(k), "change_pts": 100 * (T1.get(k, np.nan) - T0[k])} for k in T0}

# ------------------------------------------------------------------ per-session verdict helpers (k = 1)
cfg = DefenseConfig("configs/defense_v1.yaml")
pi = list(cfg.bases).index(cfg.parent)
_nets, _refs = {}, {}


def net(v, s):
    if (v, s) not in _nets:
        _nets[(v, s)] = _load_net(cfg, v, s)
        _refs[(v, s)] = np.stack([fingerprints(cfg, _nets[(v, s)], load_emb(cfg, cfg.trainpool_run, b)[0]).mean(0) for b in cfg.bases])
    return _nets[(v, s)], _refs[(v, s)]


def said_target(v, s, run, name):
    """per-session verdict (True = attributed to target), sessions sorted by conf index; plus conf indices."""
    e, c = load_emb(cfg, run, name)
    o = np.argsort(c)
    n_, R = net(v, s)
    F = fingerprints(cfg, n_, e[o])
    return np.linalg.norm(F[:, None] - R[None], axis=-1).argmin(1) == pi, c[o]


# ------------------------------------------------------------------ P2 clean FNR / FPR, k = 1
B = 2000
LL = [k.split("|")[1] for k in llama_clean]
IN = [k.split("|")[1] for k in indep_clean]
NETS = {"baseline": [("baseline", 0)], "control": [("control", s) for s in (0, 1, 2)],
        "adv (held-out fold)": [(f"adv{f}", s) for f in ("A", "B") for s in (0, 1, 2)],
        "loo": [(f"loo_{a}", 0) for a in cfg.attacks]}


def err(group, models, truth):
    M, conf = [], None
    for m in models:
        rows = []
        for v, s in NETS[group]:
            said, conf = said_target(v, s, cfg.eval_run, m)
            rows.append(said != truth)
        M.append(np.mean(rows, 0))
    return np.stack(M), conf  # [models, sessions]


rng = np.random.default_rng(0)
P2 = {}
mats = {g: (err(g, LL, True), err(g, IN, False)) for g in NETS}
for cond, ex in (("original", set()), ("excluded", EX_STD)):
    for g, ((fn, conf), (fp, _)) in mats.items():
        keep = ~np.isin(conf, list(ex))
        fnk, fpk = fn[:, keep], fp[:, keep]
        S = fnk.shape[1]
        bfn, bfp = [], []
        for _ in range(B):
            i = rng.integers(0, S, S)
            bfn.append(fnk[:, i].mean()); bfp.append(fpk[:, i].mean())
        P2[f"{g} | {cond}"] = {"n_sessions": int(S), "FNR": float(fnk.mean()), "FNR_ci": ci95(bfn),
                               "FPR": float(fpk.mean()), "FPR_ci": ci95(bfp),
                               "per_model_error": {m: float(x) for m, x in zip(LL + IN, np.r_[fnk.mean(1), fpk.mean(1)])}}
    (fnb, cb), (fpb, _) = mats["baseline"]
    keep = ~np.isin(cb, list(ex))
    for g in ("adv (held-out fold)", "loo", "control"):
        (fng, _), (fpg, _) = mats[g]
        d = (np.r_[fng, fpg] - np.r_[fnb, fpb])[:, keep]
        S = d.shape[1]
        boot = [d[:, rng.integers(0, S, S)].mean() for _ in range(B)]
        P2[f"{g} minus baseline error | {cond}"] = {"diff": float(d.mean()), "ci": ci95(boot),
                                                    "p_one_sided_boot": float(np.mean(np.array(boot) <= 0))}
res["P2_clean_errors_k1"] = P2

# ------------------------------------------------------------------ P3 probe-tuning vs + GhostPrint selection
P3 = {}
for a in pv2.gp["attacks"]:
    other = [f for f in ("A", "B") if f != cfg.attacks[a]["fold"]][0]
    truth = cfg.attacks[a]["kind"] == "evasion"
    ours = [said_target(f"adv{other}", s, cfg.eval_run, a) for s in (0, 1, 2)]
    gps = [said_target(f"adv{other}", s, "ghostprint_eval_v1", f"gp-{a}") for s in (0, 1, 2)]
    for cond, ex in (("original", set()), ("excluded", EX_STD)):
        ka = ~np.isin(ours[0][1], list(ex)); kb = ~np.isin(gps[0][1], list(ex))
        x = np.mean([(sd != truth)[ka] for sd, _ in ours], 0)
        y = np.mean([(sd != truth)[kb] for sd, _ in gps], 0)
        obs = y.mean() - x.mean()
        boot = [rng.choice(y, len(y)).mean() - rng.choice(x, len(x)).mean() for _ in range(B)]
        pool = np.r_[x, y].copy(); perm = []
        for _ in range(B):
            rng.shuffle(pool); perm.append(pool[len(x):].mean() - pool[:len(x)].mean())
        P3[f"{a} | {cond}"] = {"n": [len(x), len(y)], "probe_tuning": float(x.mean()), "plus_ghostprint": float(y.mean()),
                               "diff": float(obs), "ci": ci95(boot), "p_two_sided": float(np.mean(np.abs(perm) >= abs(obs) - 1e-12))}
res["P3_ghostprint_selection"] = P3

# ------------------------------------------------------------------ P4 adaptive rounds, paired
P4 = {}
for a in ("llama-1b-evade-gemma", "olmo-2-1b-forge-llama"):
    other = [f for f in ("A", "B") if f != cfg.attacks[a]["fold"]][0]
    truth = cfg.attacks[a]["kind"] == "evasion"
    groups = {"attacked network (white-box)": [(f"adv{other}", 0)],
              "other seeds (transfer)": [(f"adv{other}", 1), (f"adv{other}", 2)],
              "leave-one-out (transfer)": [(f"loo_{a}", 0)]}
    for g, nets in groups.items():
        per = {}
        for tag, name in (("plain", a), ("r1", f"agp-{a}"), ("r3", f"agp3-{a}")):
            vals, conf = [], None
            for v, s in nets:
                sd, conf = said_target(v, s, "adaptive3_eval_v1", name)
                vals.append(sd != truth)
            per[tag] = (np.mean(vals, 0), conf)
        assert all((per[t][1] == per["plain"][1]).all() for t in per)
        for cond, ex in (("original", set()), ("excluded", EX_ADA)):
            keep = ~np.isin(per["plain"][1], list(ex))
            row = {"n_sessions": int(keep.sum())}
            for t in ("plain", "r1", "r3"):
                row[t] = float(per[t][0][keep].mean())
            for t in ("r1", "r3"):
                d = per[t][0][keep] - per["plain"][0][keep]
                boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
                flips = [(d * rng.choice([-1, 1], len(d))).mean() for _ in range(4000)]
                row[f"{t}-plain"] = {"diff": float(d.mean()), "ci": ci95(boot),
                                     "p_two_sided": float(np.mean(np.abs(flips) >= abs(d.mean()) - 1e-12))}
            P4[f"{a} | {g} | {cond}"] = row
res["P4_adaptive_paired"] = P4

(OUT / "results.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res["P1_reproduction_check"], indent=1))
print("done ->", OUT / "results.json")
