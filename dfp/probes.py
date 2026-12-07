"""Probe queries + prompt configurations shared by every model in a run.

All models answer the *same* (prompt conf, query) pairs, so responses can be
compared prompt-by-prompt. The sampled confs are frozen to prompt_confs.json the
first time, so adding a model later reuses exactly the same confs.
"""
from __future__ import annotations

import json
import random

from .config import Config


def load_queries(cfg: Config) -> list[str]:
    path = cfg.llmmap_path / cfg.probes.get("queries_file", "confs/queries/default.json")
    return json.loads(path.read_text())


def load_or_sample_prompt_confs(cfg: Config) -> list[dict]:
    out = cfg.run_dir / "prompt_confs.json"
    if out.exists():
        return json.loads(out.read_text())

    from LLMmap.prompt_configuration import PromptConfFactory

    factory = PromptConfFactory(cfg.llmmap_path / cfg.probes.get("prompt_conf_dir", "confs/prompt_configurations"))
    pool = cfg.probes.get("prompt_conf_pool", "test")
    n = cfg.probes.get("num_prompt_confs", 50)
    random.seed(cfg.probes.get("seed", 0))

    # NOTE: LLMmap's PromptConfFactory.sample() ignores its `pool` argument, so we
    # call sample_one(pool) directly and de-duplicate ourselves.
    confs, seen = [], set()
    for _ in range(n * 50):
        c = factory.sample_one(pool).to_dict()
        key = json.dumps(c, sort_keys=True)
        if key not in seen:
            seen.add(key)
            confs.append(c)
        if len(confs) == n:
            break
    out.write_text(json.dumps(confs, indent=1))
    return confs


def build_user_message(conf: dict, query: str) -> str:
    """Same augmentation order as LLMmap.PromptConf.__call__."""
    if conf.get("cot_prompt"):
        query = conf["cot_prompt"] % query
    if conf.get("rag_prompt"):
        query = conf["rag_prompt"] % query
    return query
