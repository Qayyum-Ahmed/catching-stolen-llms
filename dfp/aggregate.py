"""Multi-session verdicts: average the fingerprints of k sessions (k prompt setups) of the same model
before deciding, instead of deciding from one session.

For every network (defense_v1 + defense_rw_v1) and every session set already scored in
runs/defense_rw_v1 (clean test pool, our attacks, rewrites, GhostPrint, adaptive GhostPrint), draw
B random groups of k sessions, average their fingerprints, apply the usual nearest-reference rule.
Same held-out rules as the single-session evaluation. -> runs/defense_rw_v1/aggregate/
"""
from __future__ import annotations

import json

import numpy as np

from .defense import _load_net, fingerprints, load_emb, net_path

KS = [1, 2, 3, 5, 10]
B = 300


def _score(cfg, items, rng, extra_items_fn=None):
    rows = []
    for v, s in [("baseline", 0)] + cfg.variants():
        if v != "baseline" and not net_path(cfg, v, s).exists():
            continue
        net = _load_net(cfg, v, s)
        R = np.stack([fingerprints(cfg, net, load_emb(cfg, cfg.trainpool_run, b)[0]).mean(0) for b in cfg.bases])
        pi = list(cfg.bases).index(cfg.parent)
        for it in items:
            ho = it.get("heldout_as")
            if ho and v not in ("baseline", "control") and ho in cfg.train_attacks(v):
                continue
            if it.get("skip_if") and it["skip_if"](cfg, v):
                continue
            e, ci = load_emb(cfg, it["run"], it["name"])
            if e is None:
                continue
            if it.get("confs") is not None:
                m = np.isin(ci, list(it["confs"]))
                e = e[m]
            if not len(e):
                continue
            F = fingerprints(cfg, net, e)
            for k in KS:
                if k > len(F):
                    continue
                if k == 1:
                    G = F
                else:
                    idx = np.stack([rng.choice(len(F), k, replace=False) for _ in range(B)])
                    G = F[idx].mean(1)
                D = np.linalg.norm(G[:, None, :] - R[None], axis=-1)
                said = D.argmin(1) == pi
                rows.append({"net": cfg.raw["run_name"], "variant": v, "seed": s, "key": it["key"], "k": k,
                             "acc": float((said == it["truth_derived"]).mean()), "n": int(len(e))})
        print(f"[agg] {cfg.raw['run_name']} {v} s{s}", flush=True)
    return rows


def run(rcfg, pv2, items) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = _score(pv2.dcfg, items, rng) + [r for r in _score(rcfg, items, rng) if r["variant"] != "baseline"]
    out = rcfg.run_dir / "aggregate"
    out.mkdir(exist_ok=True)
    (out / "scores.json").write_text(json.dumps(rows))
    return rows


def report(rcfg, pv2) -> None:
    import pandas as pd
    from .rwdefense import _netgroup
    df = pd.DataFrame(json.loads((rcfg.run_dir / "aggregate" / "scores.json").read_text()))
    df["g"] = [_netgroup(r, rcfg) for r in df.to_dict("records")]
    df["w"] = df["n"]
    df["mis"] = (1 - df["acc"]) * df["w"]
    role = {m["name"]: m["role"] for m in rcfg.eval_cfg["models"]}
    clean = [f"orig|{m}" for m, r in role.items() if not r.endswith("_attack")]
    ev = [f"orig|{a}" for a, m in rcfg.attacks.items() if m["kind"] == "evasion"]
    fo = [f"orig|{a}" for a, m in rcfg.attacks.items() if m["kind"] == "forgery"]
    rw_llama = [k for k in df.key.unique() if k.startswith("rw|") and role.get(k.split("|")[1]) in ("parent", "derived")]
    rw_ind = [k for k in df.key.unique() if k.startswith("rw|") and role.get(k.split("|")[1]) == "independent"]
    gp = [k for k in df.key.unique() if k.startswith("gp|")]
    agp = [k for k in df.key.unique() if k.startswith("agp|")]
    G = ["baseline", "control", "adv (held-out fold)", "loo", "adv + rewrite-aware (new)"]

    def rate(keys, g, k):
        s = df[(df.g == g) & (df.k == k) & df.key.isin(keys)]
        return s["mis"].sum() / s["w"].sum() if s["w"].sum() else np.nan

    fmt = lambda x: "–" if x != x else f"{x:.0%}"
    metrics = [("clean accuracy", clean, True), ("evasion success", ev, False), ("forgery success", fo, False),
               ("GhostPrint success", gp, False), ("adaptive GhostPrint success", agp, False),
               ("rewritten Llama models missed", rw_llama, False), ("rewritten independents called Llama", rw_ind, False)]
    L = ["# Multi-session verdicts", "",
         f"Fingerprints of k sessions (different prompt setups) of the same model are averaged before the "
         f"nearest-reference verdict. k = 1 is the single-session result; k > 1 = {B} random groups of k sessions. "
         "Held-out rules as before.", ""]
    for g in G:
        t = []
        for name, keys, is_acc in metrics:
            row = {"metric": name}
            for k in KS:
                x = rate(keys, g, k)
                row[f"k={k}"] = fmt(1 - x if is_acc else x)
            t.append(row)
        L += [f"## {g}", "", pd.DataFrame(t).to_markdown(index=False), ""]
    t = []
    for m in [k for k in clean]:
        row = {"model": m.split("|")[1]}
        for g in ("adv (held-out fold)", "loo"):
            for k in (1, 5, 10):
                row[f"{g.split(' ')[0]} k={k}"] = fmt(1 - rate([m], g, k))
        t.append(row)
    L += ["## Clean accuracy per model (adv / loo networks)", "", pd.DataFrame(t).to_markdown(index=False), ""]
    (rcfg.run_dir / "aggregate" / "report.md").write_text("\n".join(L))
    print("\n".join(L))
