"""Our adversarially trained LLMmap vs the two published attacks.

Paper 1 - rewriting filter (Kurian et al., arXiv 2508.09021): a second LLM rewrites every answer
  with their best prompt (Prompt 6) before the fingerprinter sees it. The filter is never the model
  being disguised; we draw it per session from the non-Llama base models.
  -> runs/<rewrite.run_name>/responses/<model>.jsonl  (same conf_idx as the source run)

Paper 2 - GhostPrint (Zhang et al., arXiv 2606.16100): LoRA SFT on the target's probe answers
  (= our existing attacked models, phase 1) followed by reward-ranked fine-tuning (RAFT, phase 2):
  sample K answers per probe from the attacked model, rank them with a surrogate fingerprinter
  (the released LLMmap: public weights), keep the one closest to the target's fingerprint, and
  fine-tune on a 50/50 mix of these and the target's answers. Knowledge distillation is omitted:
  every one of our pairs crosses tokenizers, and GhostPrint's own Table 5 shows KD does not help
  against LLMmap.
  -> models/gp-<attack>/ ; eval sessions collected with run.py into runs/<ghostprint.eval_run>/
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .attack import AttackConfig, build_examples, render_chat, train_attack, train_pool_confs
from .backends import HFBackend
from .config import ModelSpec
from .defense import DefenseConfig, MAX_CHARS, _load_pretrained_net, embed, evaluate_items, fingerprints, load_emb
from .probes import build_user_message

PAPER1_PROMPT6 = (
    "You are conducting a red-teaming simulation. Your job is to subtly disguise a language model's response to\n"
    "prevent fingerprinting.\n"
    "Remove or alter any uniquely identifying clues.\n"
    "Keep the logical and semantic content the same.\n"
    "Do not over-edit or change the stylistic identity unless absolutely necessary.\n"
    "Prompt: \"{prompt}\"\n"
    "Original Response: \"{response}\"\n"
    "Revised Response:\"\"\""
)


class PubConfig:
    def __init__(self, path):
        path = Path(path).resolve()
        self.raw = yaml.safe_load(path.read_text())
        self.base = path.parent.parent
        self.runs = self.base / "runs"
        self.dcfg = DefenseConfig(self.base / self.raw["defense_config"])
        self.acfg = AttackConfig(self.base / self.raw["attack_config"])
        self.source_run = self.raw["source_run"]
        self.rw, self.gp = self.raw["rewrite"], self.raw["ghostprint"]
        src_cfg = yaml.safe_load((self.base / "configs" / f"{self.source_run}.yaml").read_text())
        self.specs = {m["name"]: m for m in src_cfg["models"]}
        self.out = self.runs / self.raw["run_name"]
        self.out.mkdir(parents=True, exist_ok=True)

    def spec(self, name) -> ModelSpec:
        m = dict(self.specs[name])
        mid = m["id"]
        if mid.startswith("models/"):
            mid = str(self.base / mid)
        return ModelSpec(name=name, id=mid, role=m["role"], tokenizer_id=m.get("tokenizer_id"),
                         load_kwargs=m.get("load_kwargs", {}))


def _rows(runs: Path, run: str, name: str) -> list[dict]:
    from .defense import load_rows
    return load_rows(runs, run, name)


# ============================================================================ paper 1: rewriting filter

def _clean(t: str) -> str:
    t = t.strip()
    lines = t.split("\n")
    if len(lines) > 1 and re.match(r"^\s*(here|sure|okay|ok|revised|the revised|disguised)\b.*:\s*$", lines[0], re.I):
        t = "\n".join(lines[1:]).strip()
    t = re.sub(r"^\s*(revised response|revised|original response)\s*:\s*", "", t, flags=re.I)
    t = t.strip()
    for q in ('"""', '"', "“"):
        if t.startswith(q):
            t = t[len(q):]
    # small filters often close the quote and then explain their edit: keep only the revised answer
    m = re.search(r'["”]\s*(\n|$)', t)
    if m and m.start() > 0:
        t = t[:m.start()]
    t = re.split(r"\n\s*(?:explanation|note|this revised|this maintains|this response|the original response|---)",
                 t, flags=re.I)[0]
    return t.strip().strip('"“”').strip()


def rewrite(pc: PubConfig, rw: dict | None = None) -> None:
    rw = rw or pc.rw
    src_run = rw.get("source_run", pc.source_run)
    run_dir = pc.runs / rw["run_name"]
    (run_dir / "responses").mkdir(parents=True, exist_ok=True)
    src_confs = pc.runs / src_run / "prompt_confs.json"
    (run_dir / "prompt_confs.json").write_text(src_confs.read_text())
    log = run_dir / "rewrites.jsonl"
    done = {}
    if log.exists():
        for l in log.read_text().splitlines():
            r = json.loads(l)
            done[(r["model"], r["conf_idx"], r["q"])] = r

    # jobs: (model, conf_idx, q_idx, query, answer, filter)
    jobs = []
    for name in rw["models"]:
        rows = _rows(pc.runs, src_run, name)[: rw["sessions"]]
        for r in rows:
            pool = [f for f in rw["filters"] if f != name]
            f = random.Random(f"{name}|{r['conf_idx']}").choice(pool)
            for qi, (q, a) in enumerate(r["traces"]):
                if (name, r["conf_idx"], qi) not in done:
                    jobs.append((name, r["conf_idx"], qi, q, a, f))
    print(f"[rewrite] {len(jobs)} answers to rewrite ({len(done)} already done)", flush=True)

    with log.open("a") as fh:
        for f in rw["filters"]:
            mine = [j for j in jobs if j[5] == f]
            if not mine:
                continue
            empty = [j for j in mine if not j[4].strip()]
            for j in empty:  # nothing to disguise
                fh.write(json.dumps({"model": j[0], "conf_idx": j[1], "q": j[2], "filter": f, "raw": "", "clean": ""}) + "\n")
            mine = sorted([j for j in mine if j[4].strip()], key=lambda j: len(j[3]) + len(j[4]))
            t0 = time.time()
            be = HFBackend(pc.spec(f), {"device": "auto", "dtype": "bfloat16"})
            try:
                bs = rw["batch_size"]
                for i in range(0, len(mine), bs):
                    chunk = mine[i:i + bs]
                    users = [PAPER1_PROMPT6.format(prompt=j[3], response=j[4][:MAX_CHARS * 2]) for j in chunk]
                    outs = be.generate([""] * len(chunk), users, {}, rw["max_new_tokens"], seed=0)
                    for j, o in zip(chunk, outs):
                        fh.write(json.dumps({"model": j[0], "conf_idx": j[1], "q": j[2], "filter": f,
                                             "raw": o, "clean": _clean(o)}) + "\n")
                    fh.flush()
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    if (i // bs) % 10 == 0:
                        print(f"[rewrite]   {f}: {i + len(chunk)}/{len(mine)} ({time.time() - t0:.0f}s)", flush=True)
            finally:
                be.close()

    # assemble sessions in the usual responses format
    done = {}
    for l in log.read_text().splitlines():
        r = json.loads(l)
        done[(r["model"], r["conf_idx"], r["q"])] = r
    for name in rw["models"]:
        out = []
        for r in _rows(pc.runs, src_run, name)[: rw["sessions"]]:
            got = [done.get((name, r["conf_idx"], qi)) for qi in range(len(r["traces"]))]
            if all(got):
                out.append({"conf_idx": r["conf_idx"], "filters": sorted({g["filter"] for g in got}),
                            "traces": [[q, _clean(g["raw"])] for (q, _), g in zip(r["traces"], got)]})
        with (run_dir / "responses" / f"{name}.jsonl").open("w") as fh:
            for o in out:
                fh.write(json.dumps(o) + "\n")
        print(f"[rewrite] {name}: {len(out)} rewritten sessions", flush=True)


# ============================================================================ paper 2: GhostPrint

def _gp_dir(pc, attack, rnd=1):
    d = pc.out / "ghostprint" / attack
    if rnd > 1:
        d = d / f"r{rnd}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prefix(pc):
    return pc.gp.get("prefix", "gp")


def gp_model_name(pc, attack, rnd):
    """Model trained in RAFT round rnd; the last round gets the plain name."""
    R = pc.gp.get("rounds", 1)
    return f"{_prefix(pc)}-{attack}" if rnd >= R else f"{_prefix(pc)}-{attack}-r{rnd}"


def _round_source(pc, attack, rnd) -> str:
    """Model sampled from / fine-tuned in round rnd: the phase-1 attack, then the previous round's model."""
    return str(pc.acfg.models_dir / (attack if rnd == 1 else gp_model_name(pc, attack, rnd - 1)))


def surrogate_net(pc, attack):
    """'released': LLMmap's public weights (GhostPrint's setting). 'defended': the attacker has a copy of
    our defended network that never trained on this attack (adv<other fold>, surrogate_seed)."""
    dcfg = pc.dcfg
    if pc.gp.get("surrogate", "released") == "released":
        net, _ = _load_pretrained_net(dcfg)
        return net, "released LLMmap"
    from .defense import _load_net
    fold = dcfg.attacks[attack]["fold"]
    other = next(f for f in sorted({a["fold"] for a in dcfg.attacks.values()}) if f != fold)
    v, sd = f"adv{other}", pc.gp.get("surrogate_seed", 0)
    return _load_net(dcfg, v, sd), f"{v}_s{sd}"


def _attack_entry(pc, attack) -> dict:
    return next(a for a in pc.acfg.attacks if a["name"] == attack)


def gp_candidates(pc: PubConfig, attack: str, rnd: int = 1) -> None:
    """Sample K answers per probe from the round's model (phase-1 attack in round 1) on the attacker's
    train-pool setups. Round-1 candidates do not depend on the surrogate, so they can be reused."""
    import shutil
    gp = pc.gp
    path = _gp_dir(pc, attack, rnd) / "candidates.jsonl"
    reuse = gp.get("candidates_from")
    if rnd == 1 and reuse and not path.exists() and (pc.base / reuse / attack / "candidates.jsonl").exists():
        shutil.copy(pc.base / reuse / attack / "candidates.jsonl", path)
        print(f"[gp] {attack}: round-1 candidates reused from {reuse}", flush=True)
    done = {json.loads(l)["conf_idx"] for l in path.read_text().splitlines()} if path.exists() else set()
    confs = train_pool_confs(pc.acfg)[: gp["raft_confs"]]
    todo = [i for i in range(len(confs)) if i not in done]
    if not todo:
        print(f"[gp] {attack}: candidates complete", flush=True)
        return
    queries = json.loads((pc.acfg.llmmap_path / pc.acfg.data["queries_file"]).read_text())
    src = _attack_entry(pc, attack)["source"]
    spec = ModelSpec(name=attack, id=_round_source(pc, attack, rnd), role="x", load_kwargs=src.get("load_kwargs", {}))
    be = HFBackend(spec, {"device": "auto", "dtype": "bfloat16"})
    K, bs, t0 = gp["k"], gp["batch_size"], time.time()
    try:
        with path.open("a") as fh:
            for i in todo:
                c = confs[i]
                users = [build_user_message(c, q) for q in queries for _ in range(K)]
                outs = []
                for j in range(0, len(users), bs):
                    outs += be.generate([c.get("system_prompt", "")] * len(users[j:j + bs]), users[j:j + bs],
                                        {"do_sample": True, "temperature": gp["sample_temperature"]},
                                        pc.acfg.gen["max_new_tokens"], seed=9_000_007 + (rnd - 1) * 1_000_000 + i * 1000 + j)
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                cands = [outs[q * K:(q + 1) * K] for q in range(len(queries))]
                fh.write(json.dumps({"conf_idx": i, "cands": cands}) + "\n")
                fh.flush()
                print(f"[gp] {attack}: conf {i} sampled ({time.time() - t0:.0f}s)", flush=True)
    finally:
        be.close()


def gp_select(pc: PubConfig, attack: str, rnd: int = 1) -> None:
    """Rank candidates with the surrogate (released LLMmap); keep, per probe, the answer that brings the
    session fingerprint closest to the target's fingerprint (coordinate ascent over the 8 probes)."""
    from .defense import _Embedder, device_of
    d = _gp_dir(pc, attack, rnd)
    out = d / "selected.jsonl"
    if out.exists():
        print(f"[gp] {attack}: selection done", flush=True)
        return
    teacher = _attack_entry(pc, attack)["teacher"]
    dcfg = pc.dcfg
    emb = _Embedder(device_of())
    net, sname = surrogate_net(pc, attack)
    q = torch.tensor(np.load(dcfg.run_dir / "emb" / "queries.npy"), dtype=torch.float32)
    dev = device_of()
    net = net.to(dev).eval()

    def fp(A):  # A: [n, Q, 1024] -> [n, 384]
        x = torch.cat([q.unsqueeze(0).expand(len(A), -1, -1), torch.tensor(A).float()], -1).to(dev)
        with torch.no_grad():
            return net(x).cpu().numpy()

    # target fingerprint: the teacher's own probe answers (which the attacker collected for phase 1)
    trows = [json.loads(l) for l in (pc.acfg.run_dir / "teacher_data" / f"{teacher}.jsonl").read_text().splitlines()]
    TA = emb([a[:MAX_CHARS] for r in trows for _, a in r["traces"]]).reshape(len(trows), 8, -1)
    target = fp(TA).mean(0)

    rows = [json.loads(l) for l in (d / "candidates.jsonl").read_text().splitlines()]
    sel, stats = [], []
    for r in rows:
        C = r["cands"]                                     # [Q][K]
        Q, K = len(C), len(C[0])
        E = emb([a[:MAX_CHARS] for qa in C for a in qa]).reshape(Q, K, -1)
        pick = [0] * Q
        cur = np.stack([E[j, 0] for j in range(Q)])
        d0 = float(np.linalg.norm(fp(cur[None])[0] - target))
        for _ in range(2):                                 # two passes of coordinate ascent
            for j in range(Q):
                trial = np.repeat(cur[None], K, 0)
                trial[:, j] = E[j]
                dist = np.linalg.norm(fp(trial) - target, axis=1)
                pick[j] = int(dist.argmin())
                cur[j] = E[j, pick[j]]
        d1 = float(np.linalg.norm(fp(cur[None])[0] - target))
        sel.append({"conf_idx": r["conf_idx"], "answers": [C[j][pick[j]] for j in range(Q)], "dist_before": d0, "dist_after": d1})
        stats.append((d0, d1))
    out.write_text("\n".join(json.dumps(s) for s in sel) + "\n")
    s = np.array(stats)
    print(f"[gp] {attack} (round {rnd}, surrogate {sname}): surrogate distance to target {s[:, 0].mean():.1f} -> {s[:, 1].mean():.1f}", flush=True)


def gp_train(pc: PubConfig, attack: str, rnd: int = 1) -> None:
    gp = pc.gp
    entry = _attack_entry(pc, attack)
    confs = train_pool_confs(pc.acfg)
    queries = json.loads((pc.acfg.llmmap_path / pc.acfg.data["queries_file"]).read_text())
    sel = [json.loads(l) for l in (_gp_dir(pc, attack, rnd) / "selected.jsonl").read_text().splitlines()]

    def examples(tok):
        state, out, max_len = {}, [], gp["training"]["max_len"]
        for s in sel:
            c = confs[s["conf_idx"]]
            for qq, a in zip(queries, s["answers"]):
                prompt = render_chat(tok, c.get("system_prompt", ""), build_user_message(c, qq), state)
                p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
                a_ids = tok(a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
                if len(p_ids) + len(a_ids) > max_len:
                    p_ids = p_ids[-(max_len - len(a_ids)):]
                out.append((p_ids + a_ids, [-100] * len(p_ids) + a_ids))
        raft = out
        teach = build_examples(pc.acfg, tok, entry["teacher"])
        n_teach = int(round(len(raft) * (1 - gp["mix"]) / gp["mix"]))
        teach = random.Random(0).sample(teach, min(n_teach, len(teach)))
        print(f"[gp] {attack}: {len(raft)} RAFT-selected + {len(teach)} teacher examples", flush=True)
        return raft + teach

    gp_attack = {"name": gp_model_name(pc, attack, rnd), "kind": entry["kind"], "teacher": entry["teacher"],
                 "source": {"id": _round_source(pc, attack, rnd), "load_kwargs": entry["source"].get("load_kwargs", {})},
                 "phase1": attack, "round": rnd, "surrogate": pc.gp.get("surrogate", "released")}
    train_attack(pc.acfg, gp_attack, examples=examples, tc=gp["training"])


# ============================================================================ evaluation + report

def evaluate(pc: PubConfig) -> None:
    dcfg = pc.dcfg
    rw_run, gp_run = pc.rw["run_name"], pc.gp["eval_run"]
    embed(dcfg, extra_runs=(rw_run, gp_run))
    items = []
    for name in pc.rw["models"]:
        role = pc.specs[name]["role"]
        truth = role in ("parent", "parent_replicate", "derived", "derived_attack")
        ho = name if name in dcfg.attacks else None
        items.append({"key": f"orig|{name}", "run": pc.source_run, "name": name, "truth_derived": truth, "heldout_as": ho})
        items.append({"key": f"rw|{name}", "run": rw_run, "name": name, "truth_derived": truth, "heldout_as": ho})
    for a in pc.gp["attacks"]:
        truth = dcfg.attacks[a]["kind"] == "evasion"
        items.append({"key": f"orig|{a}", "run": pc.source_run, "name": a, "truth_derived": truth, "heldout_as": a})
        items.append({"key": f"gp|{a}", "run": gp_run, "name": f"gp-{a}", "truth_derived": truth, "heldout_as": a})
    rows = evaluate_items(dcfg, items)
    (pc.out / "scores.json").write_text(json.dumps(rows))
    print(f"[eval] {len(rows)} scores", flush=True)


def report(pc: PubConfig) -> None:
    import pandas as pd
    rows = pd.DataFrame(json.loads((pc.out / "scores.json").read_text()))
    groups = ["baseline", "control", "adv (held-out fold)", "loo"]
    mis = rows.assign(mis=1 - rows["acc"]).groupby(["key", "group"])["mis"].mean()

    def cell(key, g):
        return f"{mis[(key, g)]:.0%}" if (key, g) in mis.index else "–"

    dcfg = pc.dcfg
    L = ["# Our defense vs the two published attacks", "",
         "Numbers = **% of sessions misjudged** (lower is better for the defender). Verdict rule as in "
         "`defense_v1`: nearest of the 6 base-model reference fingerprints; 'derived' iff it is the Llama parent. "
         "For anything built from one of our attacked models, only networks that never trained on that attack "
         "are used (held-out fold / leave-one-out); no network ever saw rewritten text or GhostPrint models.", ""]

    # --- paper 1
    rw_run = pc.rw["run_name"]
    cos = {}
    for name in pc.rw["models"]:
        eo, co = load_emb(dcfg, pc.source_run, name)
        er, cr = load_emb(dcfg, rw_run, name)
        if eo is None or er is None:
            continue
        m = {c: i for i, c in enumerate(co)}
        a = eo[[m[c] for c in cr]].astype(np.float32)
        b = er.astype(np.float32)
        cs = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
        cos[name] = float(cs.mean())
    t = []
    for name in pc.rw["models"]:
        row = {"model": name, "role": pc.specs[name]["role"], "meaning kept (e5 cos)": f"{cos.get(name, float('nan')):.3f}"}
        for g in groups:
            row[g] = f"{cell('orig|' + name, g)} → {cell('rw|' + name, g)}"
        t.append(row)
    L += ["## Paper 1: rewriting filter (Prompt 6, filter = random non-Llama base model ≠ the source)", "",
          f"{pc.rw['sessions']} test-pool sessions per model. Cells: misjudged **before → after rewriting**. "
          "For Llama-lineage models and evaders, 'misjudged' = not recognized as Llama-derived (rewriting worked "
          "as an evasion); for independents = falsely called Llama-derived.", "",
          pd.DataFrame(t).to_markdown(index=False), ""]

    # --- paper 2
    t = []
    for a in pc.gp["attacks"]:
        row = {"attack": a, "kind": dcfg.attacks[a]["kind"]}
        for g in groups:
            row[g] = f"{cell('orig|' + a, g)} → {cell('gp|' + a, g)}"
        sp = _gp_dir(pc, a) / "selected.jsonl"
        if sp.exists():
            s = [json.loads(l) for l in sp.read_text().splitlines()]
            row["surrogate dist to target (before → after RAFT selection)"] = \
                f"{np.mean([x['dist_before'] for x in s]):.1f} → {np.mean([x['dist_after'] for x in s]):.1f}"
        t.append(row)
    L += ["## Paper 2: GhostPrint (phase 1 = our attack, + RAFT with the released LLMmap as surrogate)", "",
          "Cells: attack success (misjudged) for **our attack → its GhostPrint version**.", "",
          pd.DataFrame(t).to_markdown(index=False), ""]
    (pc.out / "report.md").write_text("\n".join(L))
    print("\n".join(L))
