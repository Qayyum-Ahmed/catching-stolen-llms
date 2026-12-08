"""Shared fingerprint cache for the overnight tasks (no training; resumable).

For every verifier network: reference means R [6, D] (from the 30 train-pool sessions per reference model, exactly as
dfp.defense / dfp.aggregate) and the fingerprints of every evaluation session, sorted by prompt-configuration index.
  python overnight_cache.py [--ablation] [--unseen]
-> runs/statistical_audit_v1/cache/<net>.npz   (net = <run>__<variant>_s<seed>)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # run from the repo root: python overnight/<script>.py

import argparse
import json
from pathlib import Path

import numpy as np

from dfp.defense import DefenseConfig, _load_net, fingerprints, load_emb, net_path
from dfp.published import PubConfig
from dfp.rwdefense import RWConfig

CACHE = Path("runs/statistical_audit_v1/cache")
CACHE.mkdir(parents=True, exist_ok=True)
V1 = DefenseConfig("configs/defense_v1.yaml")
RW = RWConfig("configs/defense_rw_v1.yaml")
PV2 = PubConfig("configs/published_v2.yaml")
ABL = DefenseConfig("configs/hardening_ablation_v1.yaml")
GP_ATTACKS = list(PV2.gp["attacks"])
AD3_ATTACKS = ["llama-1b-evade-gemma", "olmo-2-1b-forge-llama"]


def session_sets(unseen_names=()):
    s = [("eval", V1.eval_run, m["name"]) for m in V1.eval_cfg["models"]]
    s += [("gp", "ghostprint_eval_v1", f"gp-{a}") for a in GP_ATTACKS]
    s += [("agp", PV2.gp["eval_run"], f"agp-{a}") for a in GP_ATTACKS]
    for a in AD3_ATTACKS:
        s += [("ad3", "adaptive3_eval_v1", n) for n in (a, f"agp-{a}", f"agp3-{a}")]
    s += [("rw", RW.rw_test_run, p.stem) for p in sorted((RW.runs / RW.rw_test_run / "responses").glob("*.jsonl"))]
    s += [("unseen", "unseen_negatives_v1", n) for n in unseen_names]
    return s


def nets(include_ablation=False):
    out = [(V1, "baseline", 0)] + [(V1, v, s) for v, s in V1.variants()] + [(RW, v, s) for v, s in RW.variants()]
    if include_ablation:
        out += [(ABL, v, s) for v, s in ABL.variants() if v in ("advA", "advB")]
    return out


def net_id(cfg, v, s):
    return f"{cfg.raw['run_name']}__{v}_s{s}"


def load_unseen_emb(name):
    p = Path("runs/unseen_negatives_v1/emb") / f"{name}.npz"
    if not p.exists():
        return None, None
    z = np.load(p)
    return z["emb"], z["conf_idx"]


def build(include_ablation=False, unseen_names=()):
    sets = session_sets(unseen_names)
    for cfg, v, s in nets(include_ablation):
        if v != "baseline" and not net_path(cfg, v, s).exists():
            print(f"[cache] missing network {net_id(cfg, v, s)}; skipped", flush=True)
            continue
        out = CACHE / f"{net_id(cfg, v, s)}.npz"
        have = dict(np.load(out)) if out.exists() else {}
        todo = [x for x in sets if f"{x[0]}|{x[2]}|F" not in have]
        if not todo and "R" in have:
            continue
        net = _load_net(cfg, v, s)
        if "R" not in have:
            have["R"] = np.stack([fingerprints(cfg, net, load_emb(cfg, cfg.trainpool_run, b)[0]).mean(0) for b in cfg.bases])
        for tag, run, name in todo:
            e, c = load_unseen_emb(name) if tag == "unseen" else load_emb(cfg, run, name)
            if e is None:
                print(f"[cache] no embeddings for {run}/{name}", flush=True)
                continue
            o = np.argsort(c, kind="stable")
            have[f"{tag}|{name}|F"] = fingerprints(cfg, net, e[o]).astype(np.float32)
            have[f"{tag}|{name}|conf"] = np.asarray(c)[o].astype(np.int64)
        np.savez(out, **have)
        print(f"[cache] {out.name}: {sum(k.endswith('|F') for k in have)} session sets", flush=True)


def load(nid):
    return dict(np.load(CACHE / f"{nid}.npz"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--unseen", nargs="*", default=[])
    a = ap.parse_args()
    build(a.ablation, a.unseen)
    json.dump({"bases": list(V1.bases), "parent": V1.parent}, open(CACHE / "meta.json", "w"))
