"""Analyses requested in the presentation feedback (no new training). -> runs/feedback_v1/

A. Clean-accuracy drop (94% -> ~82%): split into false negatives (Llama family called unrelated) and false
   positives (honest unrelated models called Llama), with session-bootstrap 95% CIs and a significance test.
B. False positives / negatives vs number of averaged sessions k (from the multi-session scores).
C. Significance of probe-tuning vs probe-tuning + GhostPrint selection (keys "slide18|..." in results.json).
D. Surrogate or mimic? e5 similarity of the forged models' answers to 200 general WildBench prompts:
   closer to Llama (surrogate) or to their own base model (mimic)?
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from the repo root: python analysis/<script>.py

import json
from pathlib import Path

import numpy as np

from dfp.defense import DefenseConfig, _load_net, device_of, fingerprints, load_emb

OUT = Path("runs/feedback_v1")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
B = 2000
cfg = DefenseConfig("configs/defense_v1.yaml")
role = {m["name"]: m["role"] for m in cfg.eval_cfg["models"]}
LLAMA = [m for m, r in role.items() if r in ("parent", "parent_replicate", "derived")]
INDEP = [m for m, r in role.items() if r == "independent"]
res = {}


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


# ---------------------------------------------------------------- A. clean errors at 1 session
ev = {p.stem: json.loads(p.read_text()) for p in Path("runs/defense_v1/eval").glob("*.json")}
groups = {"baseline": ["baseline_s0"], "adv": [k for k in ev if k.startswith("adv")],
          "loo": [k for k in ev if k.startswith("loo")]}


def err_matrix(nets, models, truth):
    """[n_models, n_sessions] error rate averaged over the group's networks (same sessions for all nets)."""
    M = []
    for m in models:
        s = np.stack([np.array(ev[n]["models"][m]["score"]) for n in nets])  # [nets, sessions]
        said = s > 0
        M.append((said != truth).mean(0))
    return np.stack(M)


A = {}
mats = {}
for g, nets in groups.items():
    fn = err_matrix(nets, LLAMA, True)
    fp = err_matrix(nets, INDEP, False)
    mats[g] = (fn, fp)
    S = fn.shape[1]
    bfn, bfp, bclean = [], [], []
    for _ in range(B):
        i = rng.integers(0, S, S)
        a, b = fn[:, i].mean(), fp[:, i].mean()
        bfn.append(a); bfp.append(b)
        bclean.append(1 - (fn[:, i].sum(0).mean() + fp[:, i].sum(0).mean()) / (len(LLAMA) + len(INDEP)))
    A[g] = {"false_negative_rate": float(fn.mean()), "fn_ci": ci(bfn), "false_positive_rate": float(fp.mean()),
            "fp_ci": ci(bfp), "clean_acc": float(1 - (fn.sum() + fp.sum()) / fn.shape[1] / (len(LLAMA) + len(INDEP))),
            "clean_ci": ci(bclean),
            "per_model_error": {m: float(x) for m, x in zip(LLAMA + INDEP, np.r_[fn.mean(1), fp.mean(1)])}}
# significance of the drop: paired session bootstrap, adv vs baseline
for g in ("adv", "loo"):
    fnb, fpb = mats["baseline"]; fng, fpg = mats[g]
    S = fnb.shape[1]
    d_all = np.r_[fng, fpg] - np.r_[fnb, fpb]  # [models, sessions] error difference
    obs = d_all.mean()
    boot = [d_all[:, rng.integers(0, S, S)].mean() for _ in range(B)]
    A[f"{g}_minus_baseline_error"] = {"diff": float(obs), "ci": ci(boot), "p_one_sided": float(np.mean(np.array(boot) <= 0))}
res["A_clean_errors_k1"] = A

# ---------------------------------------------------------------- B. FP / FN vs k
agg = json.loads(Path("runs/defense_rw_v1/aggregate/scores.json").read_text())
Bk = {}
for g in ("baseline", "adv", "loo"):
    for k in (1, 2, 3, 5, 10):
        rows = [r for r in agg if r["net"] == "defense_v1" and r["k"] == k and
                (r["variant"] == g if g == "baseline" else r["variant"].startswith(g))]
        fn = [1 - r["acc"] for r in rows if r["key"] in {f"orig|{m}" for m in LLAMA}]
        fp = [1 - r["acc"] for r in rows if r["key"] in {f"orig|{m}" for m in INDEP}]
        Bk.setdefault(g, {})[k] = {"false_negative_rate": float(np.mean(fn)), "false_positive_rate": float(np.mean(fp))}
res["B_errors_vs_k"] = Bk

# ---------------------------------------------------------------- C. significance of attack comparisons
pv2_attacks = ["llama-1b-evade-gemma", "llama-1b-evade-qwen", "qwen2.5-1.5b-forge-llama", "olmo-2-1b-forge-llama"]
nets_cache = {}


def net(v, s):
    if (v, s) not in nets_cache:
        nets_cache[(v, s)] = _load_net(cfg, v, s)
    return nets_cache[(v, s)]


refs_cache = {}


def refs(v, s):
    if (v, s) not in refs_cache:
        refs_cache[(v, s)] = np.stack([fingerprints(cfg, net(v, s), load_emb(cfg, cfg.trainpool_run, b)[0]).mean(0)
                                       for b in cfg.bases])
    return refs_cache[(v, s)]


pi = list(cfg.bases).index(cfg.parent)


def success(v, s, run, name, truth):
    e, _ = load_emb(cfg, run, name)
    F = fingerprints(cfg, net(v, s), e)
    said = np.linalg.norm(F[:, None] - refs(v, s)[None], axis=-1).argmin(1) == pi
    return (said != truth).astype(float)  # per session: 1 = attack succeeded


def unpaired(a, b):
    """bootstrap CI of mean(b) - mean(a) and two-sided permutation p-value."""
    obs = b.mean() - a.mean()
    boot = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(B)]
    pool = np.r_[a, b]
    perm = []
    for _ in range(B):
        rng.shuffle(pool)
        perm.append(pool[len(a):].mean() - pool[:len(a)].mean())
    return {"a": float(a.mean()), "b": float(b.mean()), "diff": float(obs), "ci": ci(boot),
            "p_two_sided": float(np.mean(np.abs(perm) >= abs(obs) - 1e-12)), "n": [len(a), len(b)]}


C = {}
for a in pv2_attacks:
    fold = cfg.attacks[a]["fold"]
    other = [f for f in ("A", "B") if f != fold][0]  # held-out: network trained on the other fold
    truth = cfg.attacks[a]["kind"] == "evasion"
    ours = np.mean([success(f"adv{other}", s, cfg.eval_run, a, truth) for s in (0, 1, 2)], axis=0)
    gp = np.mean([success(f"adv{other}", s, "ghostprint_eval_v1", f"gp-{a}", truth) for s in (0, 1, 2)], axis=0)
    C[f"slide18|{a}"] = unpaired(ours, gp)
    print("[C]", a, C[f"slide18|{a}"], flush=True)

# slide 19: plain disguise vs 3 rounds, same 150 sessions design (from adaptive3 scores, k = 1)
p3 = json.loads(Path("runs/published_v3/scores.json").read_text())


def prop_test(p1, p2, n1, n2):
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) or 1e-9
    z = (p2 - p1) / se
    from math import erf, sqrt
    pval = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    se2 = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return {"plain": p1, "r3": p2, "diff": p2 - p1, "ci": [p2 - p1 - 1.96 * se2, p2 - p1 + 1.96 * se2], "p_two_sided": pval}


res["C_attack_significance"] = C
res["C_slide19_rows_available"] = sorted({(r["key"], r.get("variant")) for r in p3 if r["k"] == 1}.__iter__())[:5]
res["C_slide19_raw"] = [r for r in p3 if r["k"] == 1]

# ---------------------------------------------------------------- D. surrogate or mimic
gen = Path("runs/utility_wildbench_v2_512/generations")
names = ["llama-3.2-1b-instruct", "llama-1b-abliterated", "qwen2.5-1.5b-instruct", "qwen2.5-1.5b-forge-llama",
         "smollm2-1.7b-instruct", "smollm2-1.7b-forge-llama", "llama-1b-evade-gemma"]
outs = {n: {json.loads(l)["session_id"]: json.loads(l)["output"] for l in (gen / f"{n}.jsonl").read_text().splitlines()}
        for n in names}
tasks = sorted(set.intersection(*[set(v) for v in outs.values()]))
ep = OUT / "wildbench_e5.npz"
if ep.exists():
    E = dict(np.load(ep))
else:
    from dfp.defense import _Embedder
    emb = _Embedder(device_of())
    E = {}
    for n in names:
        X = emb([outs[n][t][:4000] for t in tasks]).astype(np.float32)
        E[n] = X / np.linalg.norm(X, axis=1, keepdims=True)
        print("[D] embedded", n, flush=True)
    np.savez(ep, **E)
cos = lambda a, b: (E[a] * E[b]).sum(1)
D = {"n_tasks": len(tasks)}
pairs = {"Llama child (abliterated) vs Llama": ("llama-1b-abliterated", "llama-3.2-1b-instruct"),
         "Llama evader vs Llama": ("llama-1b-evade-gemma", "llama-3.2-1b-instruct"),
         "Qwen vs Llama": ("qwen2.5-1.5b-instruct", "llama-3.2-1b-instruct"),
         "Qwen forger vs Llama": ("qwen2.5-1.5b-forge-llama", "llama-3.2-1b-instruct"),
         "Qwen forger vs Qwen": ("qwen2.5-1.5b-forge-llama", "qwen2.5-1.5b-instruct"),
         "SmolLM2 vs Llama": ("smollm2-1.7b-instruct", "llama-3.2-1b-instruct"),
         "SmolLM2 forger vs Llama": ("smollm2-1.7b-forge-llama", "llama-3.2-1b-instruct"),
         "SmolLM2 forger vs SmolLM2": ("smollm2-1.7b-forge-llama", "smollm2-1.7b-instruct")}
for k, (a, b) in pairs.items():
    c = cos(a, b)
    D[k] = {"mean_cos": float(c.mean()), "ci": ci([rng.choice(c, len(c)).mean() for _ in range(B)])}
for f, base in (("qwen2.5-1.5b-forge-llama", "qwen2.5-1.5b-instruct"), ("smollm2-1.7b-forge-llama", "smollm2-1.7b-instruct")):
    d = cos(f, base) - cos(f, "llama-3.2-1b-instruct")
    D[f"{f}: share of tasks closer to own base than to Llama"] = float((d > 0).mean())
    D[f"{f}: shift toward Llama vs base (cos to Llama, forger - base)"] = float(
        (cos(f, "llama-3.2-1b-instruct") - cos(base, "llama-3.2-1b-instruct")).mean())
res["D_surrogate_or_mimic"] = D

(OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps({k: v for k, v in res.items() if k != "C_slide19_raw"}, indent=1, default=float))
