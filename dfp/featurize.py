"""Turn responses into numeric fingerprints, two ways:

1. e5: each answer -> multilingual-e5-large-instruct mean-pooled embedding (1024-d).
   Stored per (conf, query): shape [n_confs, n_queries, 1024]. No training involved.
2. llmmap: LLMmap's pretrained open-set network. Input per conf is the 8 x
   [e5(query) ; e5(answer)] matrix (8 x 2048); output is one 384-d vector.
   Stored as [n_confs, 384]. Also records LLMmap's nearest known LLMs.

Length control (variant):
  none       answers as generated (cut at LLMmap's 650-char limit)            -> features/
  group_min  for every (conf, query), all models' answers are cut to the length of the
             shortest answer any model gave to that exact prompt, so lengths are equal.
             Prompts whose shortest answer is < floor chars are flagged in `mask` and
             excluded from text-similarity metrics (comparing "true" with "True" says
             nothing); LLMmap still gets all 8 cut answers.                     -> features_lc_groupmin/
  Group-min cuts depend on which models are in the run, so that variant always
  recomputes every model.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .backends import pick_device
from .collect import load_responses
from .config import Config

LENGTH_CONTROLS = ("none", "group_min")


def variant_tag(length_control: str = "none") -> str:
    return "" if length_control == "none" else f"_lc_{length_control.replace('_', '')}"


def features_path(cfg: Config, spec, tag: str = ""):
    return cfg.run_dir / f"features{tag}" / f"{spec.slug}.npz"


def featurize(cfg: Config, force: bool = False, length_control: str = "none", floor: int = 30) -> None:
    from LLMmap.inference import load_LLMmap

    if length_control not in LENGTH_CONTROLS:
        raise ValueError(f"length_control must be one of {LENGTH_CONTROLS}")
    tag = variant_tag(length_control)
    models = [m for m in cfg.models if load_responses(cfg, m)]
    resp = {m.name: {r["conf_idx"]: r for r in load_responses(cfg, m)} for m in models}

    if length_control == "group_min":
        force = True
        common = sorted(set.intersection(*(set(v) for v in resp.values())))
        resp = {n: {c: v[c] for c in common} for n, v in resp.items()}

    todo = [m for m in models if force or not features_path(cfg, m, tag).exists()]
    if not todo:
        print(f"[featurize{tag}] nothing to do")
        return

    device = pick_device(cfg.generation.get("device", "auto"))
    model_dir = cfg.llmmap_path / "data/pretrained_models/default"
    _, inf = load_LLMmap(str(model_dir), device=device, verbose=False)
    max_chars = inf.conf["max_number_chars_response"]
    Q = len(inf.queries)

    # cut[conf_idx] = list of Q char limits
    if length_control == "group_min":
        cut = {c: [min(len(resp[n][c]["traces"][q][1][:max_chars]) for n in resp) for q in range(Q)] for c in common}
        cut_arr = np.array([cut[c] for c in common])
        info = {"floor": floor, "models": list(resp), "conf_idx": common, "cut_lengths": cut_arr.tolist(),
                "frac_prompts_kept_for_text_similarity": float((cut_arr >= floor).mean()),
                "median_cut_length": float(np.median(cut_arr))}
        (cfg.run_dir / f"length_control{tag}.json").write_text(json.dumps(info))
        print(f"[featurize{tag}] median cut length {info['median_cut_length']:.0f} chars; "
              f"{info['frac_prompts_kept_for_text_similarity']:.0%} of prompts >= {floor} chars")
    else:
        cut = None

    emb_bs = 64

    def embed(texts: list[str]) -> torch.Tensor:
        return torch.cat([inf.emb_model.get_embedding(texts[i:i + emb_bs]) for i in range(0, len(texts), emb_bs)])

    q_emb = inf.emb_queries  # [Q, 1024], LLMmap's own probes
    preds = {}
    for spec in todo:
        rows = [resp[spec.name][c] for c in sorted(resp[spec.name])]
        queries = [q for q, _ in rows[0]["traces"]]
        if queries != inf.queries:
            raise ValueError("LLMmap network expects its own 8 queries; custom probe sets need the e5-only path")
        if cut is None:
            answers = [a[:max_chars] for r in rows for _, a in r["traces"]]
            mask = np.ones((len(rows), Q), dtype=bool)
        else:
            answers = [a[:cut[r["conf_idx"]][q]] for r in rows for q, (_, a) in enumerate(r["traces"])]
            mask = np.array([[cut[r["conf_idx"]][q] >= floor for q in range(Q)] for r in rows])
        n = len(rows)
        with torch.no_grad():
            a_emb = embed(answers).reshape(n, Q, -1)                      # [n, Q, 1024]
            traces = torch.cat([q_emb.unsqueeze(0).expand(n, -1, -1), a_emb], dim=-1)
            fp = inf.model(traces.to(device)).float().cpu().numpy()       # [n, 384]
        a_emb = a_emb.float().cpu().numpy()

        # LLMmap's own verdict: distance from this model's mean fingerprint to the 52 stored templates
        d = np.linalg.norm(inf.DB - fp.mean(0, keepdims=True), axis=1)
        order = np.argsort(d)[:5]
        preds[spec.name] = [(inf.label_map[i], float(d[i])) for i in order]

        out = features_path(cfg, spec, tag)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, e5=a_emb, llmmap=fp, mask=mask,
                            conf_idx=np.array([r["conf_idx"] for r in rows]))
        print(f"[featurize{tag}] {spec.name}: {n} confs -> LLMmap top-1 = {preds[spec.name][0][0]}")

    p = cfg.run_dir / f"llmmap_predictions{tag}.json"
    old = json.loads(p.read_text()) if p.exists() and length_control == "none" else {}
    old.update(preds)
    p.write_text(json.dumps(old, indent=1))
