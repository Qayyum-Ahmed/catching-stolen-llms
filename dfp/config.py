"""Experiment configuration: one YAML file describes the probes, generation
settings, and the model population. Changing the population = editing YAML."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROLES = ("parent", "parent_replicate", "derived", "independent", "derived_attack", "independent_attack")
# *_attack = adversarially fine-tuned models: scored by the verifier, never used to train it.
#   derived_attack     truly derived from the parent, fine-tuned to look unrelated (evasion)
#   independent_attack truly independent, fine-tuned to look derived (forgery / false claim)
TRUTH_DERIVED = {"parent", "parent_replicate", "derived", "derived_attack"}


@dataclass
class ModelSpec:
    name: str
    id: str
    role: str
    backend: str = "hf"
    seed_offset: int | None = None   # None -> parent uses 0, every other model gets its own stable seed
    tokenizer_id: str | None = None  # load tokenizer/chat template from another repo (e.g. the parent)
    load_kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_seed_offset(self) -> int:
        """Each model samples with its own seed, so a lightly modified child cannot
        reproduce the parent's exact tokens just by sharing its random stream."""
        if self.seed_offset is not None:
            return self.seed_offset
        if self.role == "parent":
            return 0
        import hashlib
        return 1 + int(hashlib.sha256(self.name.encode()).hexdigest(), 16) % 1_000_000

    @property
    def slug(self) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", self.name)


@dataclass
class Config:
    path: Path
    run_name: str
    run_dir: Path
    llmmap_path: Path
    probes: dict[str, Any]
    generation: dict[str, Any]
    models: list[ModelSpec]

    @property
    def parent(self) -> ModelSpec:
        return next(m for m in self.models if m.role == "parent")

    def by_role(self, *roles: str) -> list[ModelSpec]:
        return [m for m in self.models if m.role in roles]


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    base = path.parent.parent  # project root (configs/..)

    def resolve(p: str) -> Path:
        p = Path(p).expanduser()
        return p if p.is_absolute() else (base / p).resolve()

    models = [ModelSpec(**m) for m in raw["models"]]
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate model names in config: {names}")
    for m in models:
        for attr in ("id", "tokenizer_id"):  # local model folders (e.g. models/<attack>) -> absolute path
            v = getattr(m, attr)
            if v and (base / v).is_dir():
                setattr(m, attr, str((base / v).resolve()))
        if m.role not in ROLES:
            raise ValueError(f"{m.name}: role must be one of {ROLES}, got {m.role!r}")
    if sum(m.role == "parent" for m in models) != 1:
        raise ValueError("Exactly one model must have role: parent")

    cfg = Config(
        path=path,
        run_name=raw["run_name"],
        run_dir=resolve(raw.get("output_dir", "runs")) / raw["run_name"],
        llmmap_path=resolve(raw.get("llmmap_path", "external/LLMmap")),
        probes=raw.get("probes", {}),
        generation=raw.get("generation", {}),
        models=models,
    )
    if not (cfg.llmmap_path / "LLMmap").is_dir():
        raise FileNotFoundError(f"LLMmap repo not found at {cfg.llmmap_path}")
    # make `import LLMmap` work without modifying the LLMmap repo
    if str(cfg.llmmap_path) not in sys.path:
        sys.path.insert(0, str(cfg.llmmap_path))
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    return cfg
