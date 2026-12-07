"""3-round adaptive GhostPrint (configs/published_v3.yaml), scored on 150 test-pool sessions per model
(50 old + 100 new setups) by every defense_v1 / defense_rw_v1 network, single- and multi-session.
-> runs/published_v3/{scores.json, report.md}
"""
from __future__ import annotations

import json

import numpy as np

from . import aggregate
from .defense import embed


def items(pv3):
    run, out = pv3.gp["eval_run"], []
    for a in pv3.gp["attacks"]:
        t = pv3.dcfg.attacks[a]["kind"] == "evasion"
        for key, name in (("orig", a), ("agp1", f"agp-{a}"), ("agp3", f"agp3-{a}")):
            out.append({"key": f"{key}|{a}", "run": run, "name": name, "truth_derived": t, "heldout_as": a})
    return out


def evaluate(rcfg, pv3):
    embed(pv3.dcfg, extra_runs=(pv3.gp["eval_run"],))
    rng = np.random.default_rng(0)
    it = items(pv3)
    rows = aggregate._score(pv3.dcfg, it, rng) + [r for r in aggregate._score(rcfg, it, rng) if r["variant"] != "baseline"]
    (pv3.out / "scores.json").write_text(json.dumps(rows))


def report(rcfg, pv3):
    import pandas as pd
    from .published import surrogate_net, _gp_dir
    from .rwdefense import _netgroup
    df = pd.DataFrame(json.loads((pv3.out / "scores.json").read_text()))
    fmt = lambda x: "–" if x != x else f"{x:.0%}"
    G = ["baseline", "surrogate net (white-box)", "adv (held-out fold)", "loo", "adv + rewrite-aware (new)"]
    L = ["# 3-round adaptive GhostPrint (surrogate = our defended network)", "",
         "Attack success (% misjudged). Cells: **our attack / adaptive GhostPrint after 1 round / after 3 rounds**. "
         "150 test-pool sessions per model (50 seen in earlier runs + 100 new prompt setups). k = sessions averaged "
         "per verdict. 'surrogate net' = the exact network the attacker optimized against.", ""]
    for k in (1, 5):
        t = []
        for a in pv3.gp["attacks"]:
            _, sname = surrogate_net(pv3, a)
            sub = df[(df.k == k) & df.key.str.endswith(f"|{a}")].copy()
            sub["g"] = [_netgroup(r, rcfg, surrogate=sname) for r in sub.to_dict("records")]
            row = {"attack": a, "surrogate": sname, "n sessions (ours / r1 / r3)": " / ".join(str(int(sub[sub.key == f"{p}|{a}"]["n"].max())) if (sub.key == f"{p}|{a}").any() else "–" for p in ("orig", "agp1", "agp3"))}
            for g in G:
                s = sub[sub.g == g]
                row[g] = " / ".join(fmt(1 - s[s.key == f"{p}|{a}"]["acc"].mean()) for p in ("orig", "agp1", "agp3"))
            t.append(row)
        L += [f"## k = {k}", "", pd.DataFrame(t).to_markdown(index=False), ""]
    t = []
    for a in pv3.gp["attacks"]:
        for r in range(1, pv3.gp.get("rounds", 1) + 1):
            p = _gp_dir(pv3, a, r) / "selected.jsonl"
            if p.exists():
                s = [json.loads(l) for l in p.read_text().splitlines()]
                t.append({"attack": a, "round": r, "surrogate distance before selection": f"{np.mean([x['dist_before'] for x in s]):.1f}",
                          "after selection": f"{np.mean([x['dist_after'] for x in s]):.1f}"})
    L += ["## Surrogate distance to the target per RAFT round", "",
          "'before' = the round's model sampled as is (first candidate); falling across rounds = the model itself "
          "moves toward the target in the surrogate's eyes.", "", pd.DataFrame(t).to_markdown(index=False), ""]
    (pv3.out / "report.md").write_text("\n".join(L))
    print("\n".join(L))
