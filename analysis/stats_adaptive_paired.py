"""Follow-up to stats_errors_and_attacks.py -> runs/feedback_v1/results2.json
C2. Slide 19: paired session test, plain disguise vs 1 and 3 adaptive rounds (same 150 sessions), per defender group.
D2. Surrogate or mimic: phrasing overlap (word 4-grams, identical opening) on 200 WildBench prompts, greedy decoding.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from the repo root: python analysis/<script>.py

import json
import re
from pathlib import Path

import numpy as np

from dfp.defense import DefenseConfig, _load_net, fingerprints, load_emb

rng = np.random.default_rng(1)
B = 4000
cfg = DefenseConfig("configs/defense_v1.yaml")
pi = list(cfg.bases).index(cfg.parent)
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
res = {}

# ---------------------------------------------------------------- C2
RUN = "adaptive3_eval_v1"
C2 = {}
for a in ("llama-1b-evade-gemma", "olmo-2-1b-forge-llama"):
    fold = cfg.attacks[a]["fold"]
    other = [f for f in ("A", "B") if f != fold][0]
    truth = cfg.attacks[a]["kind"] == "evasion"
    groups = {"net it attacked (white-box)": [(f"adv{other}", 0)],
              "other seeds (black-box)": [(f"adv{other}", 1), (f"adv{other}", 2)],
              "trained on 9 (black-box)": [(f"loo_{a}", 0)]}
    for g, nets in groups.items():
        per = {}
        for tag, name in (("plain", a), ("r1", f"agp-{a}"), ("r3", f"agp3-{a}")):
            e, conf = load_emb(cfg, RUN, name)
            o = np.argsort(conf)
            vals = []
            for v, s in nets:
                net = _load_net(cfg, v, s)
                R = np.stack([fingerprints(cfg, net, load_emb(cfg, cfg.trainpool_run, b)[0]).mean(0) for b in cfg.bases])
                F = fingerprints(cfg, net, e[o])
                said = np.linalg.norm(F[:, None] - R[None], axis=-1).argmin(1) == pi
                vals.append((said != truth).astype(float))
            per[tag] = (np.mean(vals, 0), np.sort(conf))
        assert all((per[t][1] == per["plain"][1]).all() for t in per), "sessions not aligned"
        row = {"n_sessions": int(len(per["plain"][0]))}
        for t in ("plain", "r1", "r3"):
            row[t] = float(per[t][0].mean())
        for t in ("r1", "r3"):
            d = per[t][0] - per["plain"][0]
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
            flips = [(d * rng.choice([-1, 1], len(d))).mean() for _ in range(B)]  # paired sign-flip permutation
            row[f"{t}-plain"] = {"diff": float(d.mean()), "ci": ci(boot),
                                 "p_two_sided": float(np.mean(np.abs(flips) >= abs(d.mean()) - 1e-12))}
        C2[f"{a} | {g}"] = row
        print("[C2]", a, g, row, flush=True)
res["C2_slide19_paired"] = C2

# ---------------------------------------------------------------- D2
gen = Path("runs/utility_wildbench_v2_512/generations")
names = ["llama-3.2-1b-instruct", "llama-1b-abliterated", "llama-1b-evade-gemma", "qwen2.5-1.5b-instruct",
         "qwen2.5-1.5b-forge-llama", "smollm2-1.7b-instruct", "smollm2-1.7b-forge-llama"]
outs = {n: {json.loads(l)["session_id"]: json.loads(l)["output"] for l in (gen / f"{n}.jsonl").read_text().splitlines()}
        for n in names}
tasks = sorted(set.intersection(*[set(v) for v in outs.values()]))
tok = lambda s: re.findall(r"\w+", s.lower())


def grams(s, n=4):
    t = tok(s)
    return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}


def overlap(a, b):
    """per task: share of a's word 4-grams also in b; and whether the first 8 words are identical."""
    o, same = [], []
    for t in tasks:
        ga, gb = grams(outs[a][t]), grams(outs[b][t])
        o.append(len(ga & gb) / max(1, len(ga)))
        same.append(tok(outs[a][t])[:8] == tok(outs[b][t])[:8])
    return np.array(o), np.array(same, float)


L = "llama-3.2-1b-instruct"
pairs = {"Llama child (abliterated) vs Llama": ("llama-1b-abliterated", L),
         "Llama evader (disguised child) vs Llama": ("llama-1b-evade-gemma", L),
         "Qwen vs Llama": ("qwen2.5-1.5b-instruct", L),
         "Qwen forger vs Llama": ("qwen2.5-1.5b-forge-llama", L),
         "Qwen forger vs Qwen": ("qwen2.5-1.5b-forge-llama", "qwen2.5-1.5b-instruct"),
         "SmolLM2 vs Llama": ("smollm2-1.7b-instruct", L),
         "SmolLM2 forger vs Llama": ("smollm2-1.7b-forge-llama", L),
         "SmolLM2 forger vs SmolLM2": ("smollm2-1.7b-forge-llama", "smollm2-1.7b-instruct")}
D2 = {"n_tasks": len(tasks)}
for k, (a, b) in pairs.items():
    o, s = overlap(a, b)
    D2[k] = {"4gram_overlap": float(o.mean()), "ci": ci([rng.choice(o, len(o)).mean() for _ in range(B)]),
             "same_first_8_words": float(s.mean())}
res["D2_phrasing_overlap"] = D2
Path("runs/feedback_v1/results2.json").write_text(json.dumps(res, indent=1))
print(json.dumps(D2, indent=1))
