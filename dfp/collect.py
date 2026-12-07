"""Query every model with every (prompt conf, probe) pair and cache responses.

Output: runs/<run>/responses/<model>.jsonl, one line per prompt conf:
  {"conf_idx": i, "traces": [[query, answer], ...]}
Re-running skips models/confs already collected, so you can add models to the
config and re-run cheaply.
"""
from __future__ import annotations

import json
import time

from tqdm import tqdm

from .backends import load_backend
from .config import Config, ModelSpec
from .probes import build_user_message, load_or_sample_prompt_confs, load_queries


def responses_path(cfg: Config, spec: ModelSpec):
    return cfg.run_dir / "responses" / f"{spec.slug}.jsonl"


def load_responses(cfg: Config, spec: ModelSpec) -> list[dict]:
    p = responses_path(cfg, spec)
    if not p.exists():
        return []
    rows = {}
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows.setdefault(r["conf_idx"], r)  # keep the first answer per conf if a row was written twice
    return [rows[k] for k in sorted(rows)]


def collect_model(cfg: Config, spec: ModelSpec, queries: list[str], confs: list[dict]) -> None:
    path = responses_path(cfg, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["conf_idx"] for r in load_responses(cfg, spec)}
    todo = [i for i in range(len(confs)) if i not in done]
    if not todo:
        print(f"[collect] {spec.name}: complete ({len(done)} confs), skipping")
        return

    gen = cfg.generation
    bs = gen.get("batch_size", 8)
    print(f"[collect] {spec.name} ({spec.id}): {len(todo)} confs to go")
    t0 = time.time()
    backend = load_backend(spec, gen)
    print(f"[collect]   loaded in {time.time() - t0:.0f}s")
    base_seed = cfg.probes.get("seed", 0) + spec.effective_seed_offset
    print(f"[collect]   sampling seed offset {spec.effective_seed_offset}")
    try:
        with path.open("a") as f:
            for i in tqdm(todo, desc=spec.name):
                conf = confs[i]
                users = [build_user_message(conf, q) for q in queries]
                answers = []
                for j in range(0, len(users), bs):
                    chunk = users[j:j + bs]
                    answers += backend.generate(
                        [conf.get("system_prompt", "")] * len(chunk), chunk,
                        conf.get("sampling_hparams", {}), gen.get("max_new_tokens", 100),
                        seed=base_seed * 100_003 + i,
                    )
                f.write(json.dumps({"conf_idx": i, "seed": base_seed * 100_003 + i,
                                    "traces": list(zip(queries, answers))}) + "\n")
                f.flush()
    finally:
        backend.close()
    print(f"[collect]   {spec.name} done in {time.time() - t0:.0f}s")


def collect(cfg: Config, only: list[str] | None = None) -> None:
    # refuse to run two collectors on the same run directory at once
    import fcntl

    lock = open(cfg.run_dir / ".collect.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another collect is already running on {cfg.run_dir}; aborting.")
    queries = load_queries(cfg)
    confs = load_or_sample_prompt_confs(cfg)
    for spec in cfg.models:
        if only and spec.name not in only:
            continue
        collect_model(cfg, spec, queries, confs)
