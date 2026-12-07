"""Rewriting-aware defense + adaptive GhostPrint evaluation (see dfp/rwdefense.py).

  python rwdefense.py train     # adv<A|B>_rw<F1|F2> networks -> runs/defense_rw_v1/nets/
  python rwdefense.py evaluate  # score defense_v1 + defense_rw_v1 networks on all session sets
  python rwdefense.py report    # -> runs/defense_rw_v1/report.md
"""
import argparse

from dfp.published import PubConfig
from dfp.rwdefense import RWConfig, evaluate, report, train_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "evaluate", "report"])
    ap.add_argument("--config", default="configs/defense_rw_v1.yaml")
    ap.add_argument("--pub", default="configs/published_v2.yaml")
    a = ap.parse_args()
    rcfg = RWConfig(a.config)
    if a.stage == "train":
        from dfp.defense import embed
        embed(rcfg, extra_runs=tuple(fd["train_run"] for fd in rcfg.filter_folds.values()))
        train_all(rcfg)
    elif a.stage == "evaluate":
        evaluate(rcfg, PubConfig(a.pub))
    else:
        report(rcfg, PubConfig(a.pub))


if __name__ == "__main__":
    main()
