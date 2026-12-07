"""Defense vs published attacks (paper 1 rewriting filter, paper 2 GhostPrint).

  python published.py rewrite                  --config configs/published_attacks.yaml
  python published.py gp-candidates --only A   # sample K answers per probe from attacked model A
  python published.py gp-select     --only A   # rank with the released LLMmap (surrogate)
  python published.py gp-train      --only A   # LoRA on RAFT-selected + teacher answers -> models/gp-A
  python published.py evaluate                 # embed + score with every defense network
  python published.py report
"""
import argparse

from dfp.published import PubConfig, evaluate, gp_candidates, gp_select, gp_train, report, rewrite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rewrite", "rewrite-train", "gp-candidates", "gp-select", "gp-train", "evaluate", "report"])
    ap.add_argument("--config", default="configs/published_attacks.yaml")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    pc = PubConfig(a.config)
    attacks = a.only or pc.gp["attacks"]
    if a.stage == "rewrite":
        rewrite(pc)
    if a.stage == "rewrite-train":  # rewrite train-pool sessions (training data for the rewriting-aware defense)
        for sec in pc.raw["rewrite_train"]:
            rewrite(pc, sec)
    for fn, st in ((gp_candidates, "gp-candidates"), (gp_select, "gp-select"), (gp_train, "gp-train")):
        if a.stage == st:
            for x in attacks:
                fn(pc, x, a.round)
    if a.stage == "evaluate":
        evaluate(pc)
    if a.stage == "report":
        report(pc)


if __name__ == "__main__":
    main()
