"""Adversarial-training defense for LLMmap.

  python defense.py embed    --config configs/defense_v1.yaml
  python defense.py train    --config ... [--only control advA ...]
  python defense.py evaluate --config ...
  python defense.py report   --config ...
  python defense.py all      --config ...
All stages are resumable.
"""
import argparse

from dfp.defense import DefenseConfig, embed, evaluate_all, report, train_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["embed", "train", "evaluate", "report", "all"])
    ap.add_argument("--config", default="configs/defense_v1.yaml")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    cfg = DefenseConfig(a.config)
    if a.stage in ("embed", "all"):
        embed(cfg)
    if a.stage in ("train", "all"):
        train_all(cfg, a.only)
    if a.stage in ("evaluate", "all"):
        evaluate_all(cfg)
    if a.stage in ("report", "all"):
        report(cfg)


if __name__ == "__main__":
    main()
