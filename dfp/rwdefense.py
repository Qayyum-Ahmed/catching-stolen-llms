"""Next steps after the published-attacks test (runs/published_attacks_v1):

(1) Rewriting-aware adversarial training (configs/defense_rw_v1.yaml). defense_v1's recipe plus
    train-pool sessions rewritten by paper 1's filter LLM, labeled with the true lineage of the model
    that wrote the original answer (adversarial negative = the filter model). Filters are split in two
    folds; each network trains on one filter fold + one attack fold and is tested on the other two.
(2) Adaptive GhostPrint (configs/published_v2.yaml): RAFT selection with our defended network as the
    surrogate. Scored per network: the surrogate itself (white-box), same recipe with other seeds,
    leave-one-out networks, and the rewriting-aware networks (all never trained on the attack).

All networks (defense_v1 and defense_rw_v1) score the same session sets -> runs/defense_rw_v1/.
"""
from __future__ import annotations

import json

import numpy as np

from .defense import DefenseConfig, evaluate_items, load_rows, train_variant


class RWConfig(DefenseConfig):
    def __init__(self, path):
        super().__init__(path)
        self.filter_folds: dict[str, dict] = self.raw["filter_folds"]
        self.rw_test_run = self.raw["rewrite_test_run"]
        self._filters_cache = {}

    def variants(self):
        folds = sorted({a["fold"] for a in self.attacks.values()})
        return [(f"adv{f}_rw{ff}", s) for f in folds for ff in self.filter_folds for s in self.tr["seeds"]]

    @staticmethod
    def split_variant(v):
        a, f = v.split("_rw")
        return a[3:], f

    def train_attacks(self, variant):
        if variant in ("baseline", "control"):
            return []
        fold, _ = self.split_variant(variant)
        return [a for a, m in self.attacks.items() if m["fold"] == fold]

    def train_filters(self, variant):
        if variant in ("baseline", "control"):
            return []
        return self.filter_folds[self.split_variant(variant)[1]]["filters"]

    def session_filters(self, run, name) -> dict[int, list[str]]:
        k = (run, name)
        if k not in self._filters_cache:
            self._filters_cache[k] = {r["conf_idx"]: r.get("filters", []) for r in load_rows(self.runs, run, name)}
        return self._filters_cache[k]

    def extra_train(self, variant):
        """Rewritten train-pool sessions: clean bases + this variant's training attacks, filter fold of the variant."""
        _, ff = self.split_variant(variant)
        run = self.filter_folds[ff]["train_run"]
        out = []
        names = [(b, self.bases[b]) for b in self.bases] + \
                [(a, self.bases[self.attacks[a]["lineage"]]) for a in self.train_attacks(variant)]
        for name, label in names:
            fl = self.session_filters(run, name)
            if not fl:
                print(f"[train]   WARNING: no rewritten sessions for {run}/{name}", flush=True)
                continue
            out.append((run, name, label, "attack",
                        (lambda c, fl=fl: self.bases[fl[c][0]]), (lambda c, fl=fl: c in fl and len(fl[c]) == 1)))
        return out


def train_all(cfg: RWConfig) -> None:
    for v, s in cfg.variants():
        train_variant(cfg, v, s)


# ----------------------------------------------------------------------------- evaluation

def _items(rcfg: RWConfig, pv2) -> list[dict]:
    """Session sets scored by every network. heldout_as = attack the network must not have trained on;
    skip_if drops rewriting-aware networks that trained on the filter fold of a rewritten subset."""
    items = []
    role = {m["name"]: m["role"] for m in rcfg.eval_cfg["models"]}
    truth = lambda r: r in ("parent", "parent_replicate", "derived", "derived_attack")
    for name, r in role.items():  # clean test pool (+ our attacks)
        ho = name if name in rcfg.attacks else None
        items.append({"key": f"orig|{name}", "run": rcfg.eval_run, "name": name, "truth_derived": truth(r), "heldout_as": ho})
    rw_models = [p.stem for p in (rcfg.runs / rcfg.rw_test_run / "responses").glob("*.jsonl")]
    for name in rw_models:  # paper-1 rewrites, split by filter fold
        fl = rcfg.session_filters(rcfg.rw_test_run, name)
        ho = name if name in rcfg.attacks else None
        for ff, fd in rcfg.filter_folds.items():
            confs = {c for c, f in fl.items() if f and set(f) <= set(fd["filters"])}
            skip = (lambda cfg, v, ff=ff: hasattr(cfg, "split_variant") and v not in ("baseline", "control")
                    and cfg.split_variant(v)[1] == ff)
            items.append({"key": f"rw|{name}|{ff}", "run": rcfg.rw_test_run, "name": name, "truth_derived": truth(role[name]),
                          "heldout_as": ho, "confs": confs, "skip_if": skip})
    gp_runs = {"gp": "ghostprint_eval_v1", "agp": pv2.gp["eval_run"]}
    for a in pv2.gp["attacks"]:
        t = rcfg.attacks[a]["kind"] == "evasion"
        for pre, run in gp_runs.items():
            items.append({"key": f"{pre}|{a}", "run": run, "name": f"{pre}-{a}", "truth_derived": t, "heldout_as": a})
    return items


def evaluate(rcfg: RWConfig, pv2) -> None:
    from .defense import embed
    v1 = pv2.dcfg
    embed(v1, extra_runs=(rcfg.rw_test_run, "ghostprint_eval_v1", pv2.gp["eval_run"],
                          *[fd["train_run"] for fd in rcfg.filter_folds.values()]))
    items = _items(rcfg, pv2)
    rows = evaluate_items(v1, items) + [r for r in evaluate_items(rcfg, items) if r["variant"] != "baseline"]
    (rcfg.run_dir / "scores_all.json").write_text(json.dumps(rows))
    print(f"[eval] {len(rows)} scores", flush=True)


def _netgroup(r, rcfg, attack=None, surrogate=None):
    v = r["variant"]
    if r["net"] == rcfg.raw["run_name"]:
        return "adv + rewrite-aware (new)"
    if v.startswith("loo_"):
        return "loo"
    if v.startswith("adv"):
        if surrogate and f"{v}_s{r['seed']}" == surrogate:
            return "surrogate net (white-box)"
        return "adv (held-out fold)"
    return v


def report(rcfg: RWConfig, pv2) -> None:
    import pandas as pd
    from .published import surrogate_net
    df = pd.DataFrame(json.loads((rcfg.run_dir / "scores_all.json").read_text()))
    df["mis"] = (1 - df["acc"]) * df["n"]
    rcfg_name = rcfg.raw["run_name"]
    df["g"] = [_netgroup(r, rcfg) for r in df.to_dict("records")]

    def rate(sub):
        return sub["mis"].sum() / sub["n"].sum() if sub["n"].sum() else np.nan

    fmt = lambda x: "–" if x != x else f"{x:.0%}"
    G = ["baseline", "control", "adv (held-out fold)", "loo", "adv + rewrite-aware (new)"]
    role = {m["name"]: m["role"] for m in rcfg.eval_cfg["models"]}
    rw_models = sorted({k.split("|")[1] for k in df["key"] if k.startswith("rw|")})
    groups = {
        "Llama parent + children": [m for m in rw_models if role[m] in ("parent", "derived")],
        "our evaders (+ rewriting)": [m for m in rw_models if role[m] == "derived_attack"],
        "independents (false 'derived')": [m for m in rw_models if role[m] == "independent"],
    }
    L = ["# Next steps: rewriting-aware defense + adaptive GhostPrint", "",
         "Numbers = **% of sessions misjudged** (lower = better for the defender). Every network is scored only on "
         "attacks it never trained on; rewriting-aware networks only on rewrites by the filter fold they never saw.", ""]

    # --- 1. rewriting
    t = []
    for gname, ms in groups.items():
        row = {"group": gname}
        for g in G:
            before = rate(df[(df.g == g) & df.key.isin([f"orig|{m}" for m in ms])])
            after = rate(df[(df.g == g) & df.key.str.startswith("rw|") & df.key.str.split("|").str[1].isin(ms)])
            row[g] = f"{fmt(before)} → {fmt(after)}"
        t.append(row)
    L += ["## 1. Paper 1 rewriting filter: before → after rewriting", "",
          "Rewritten sessions: 30 test-pool sessions per model (rewrite_filter_v1). 'before' = the model's clean "
          "test-pool sessions.", "", pd.DataFrame(t).to_markdown(index=False), ""]
    t = []
    for m in rw_models:
        row = {"model": m, "role": role[m]}
        for g in G:
            row[g] = fmt(rate(df[(df.g == g) & df.key.str.startswith(f"rw|{m}|")]))
        t.append(row)
    L += ["Per model, after rewriting:", "", pd.DataFrame(t).to_markdown(index=False), ""]

    # --- 2. clean cost + our attacks
    t = []
    clean = [m for m, r in role.items() if not r.endswith("_attack")]
    for g in G:
        sub = df[df.g == g]
        row = {"networks": g, "clean accuracy (all clean models)": fmt(1 - rate(sub[sub.key.isin([f"orig|{m}" for m in clean])]))}
        for kind in ("evasion", "forgery"):
            ks = [f"orig|{a}" for a, m in rcfg.attacks.items() if m["kind"] == kind]
            row[f"{kind} success (held-out)"] = fmt(rate(sub[sub.key.isin(ks)]))
        t.append(row)
    L += ["## 2. Clean accuracy and our fine-tuning attacks (no rewriting)", "", pd.DataFrame(t).to_markdown(index=False), ""]
    t = []
    for m in clean:
        row = {"model": m, "role": role[m]}
        for g in G:
            row[g] = fmt(1 - rate(df[(df.g == g) & (df.key == f"orig|{m}")]))
        t.append(row)
    L += ["Clean verdict accuracy per model:", "", pd.DataFrame(t).to_markdown(index=False), ""]

    # --- 3. adaptive GhostPrint
    t = []
    G3 = ["baseline", "control", "surrogate net (white-box)", "adv (held-out fold)", "loo", "adv + rewrite-aware (new)"]
    for a in pv2.gp["attacks"]:
        _, sname = surrogate_net(pv2, a)
        sub = df[df.key.isin([f"orig|{a}", f"gp|{a}", f"agp|{a}"])].copy()
        sub["g"] = [_netgroup(r, rcfg, surrogate=sname) for r in sub.to_dict("records")]
        row = {"attack": a, "surrogate": sname}
        for g in G3:
            s = sub[sub.g == g]
            row[g] = " / ".join(fmt(rate(s[s.key == f"{p}|{a}"])) for p in ("orig", "gp", "agp"))
        sp = pv2.out / "ghostprint" / a / "selected.jsonl"
        if sp.exists():
            sel = [json.loads(l) for l in sp.read_text().splitlines()]
            row["surrogate dist (before → after selection)"] = \
                f"{np.mean([x['dist_before'] for x in sel]):.1f} → {np.mean([x['dist_after'] for x in sel]):.1f}"
        t.append(row)
    L += ["## 3. Adaptive GhostPrint (surrogate = our defended network)", "",
          "Cells: attack success for **our attack / GhostPrint with the released LLMmap as surrogate / GhostPrint "
          "with our defended network as surrogate**. 'surrogate net' = the exact network the attacker optimized "
          "against (white-box); 'adv (held-out fold)' = same recipe, other seeds (attacker knows the design and "
          "data, not the weights).", "", pd.DataFrame(t).to_markdown(index=False), ""]
    (rcfg.run_dir / "report.md").write_text("\n".join(L))
    print("\n".join(L))
