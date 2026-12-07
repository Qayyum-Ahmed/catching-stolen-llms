"""Adversarial fine-tuning entry point.

  python attack.py data  --config configs/attacks_llama32_1b.yaml   # teachers answer the probes
  python attack.py train --config configs/attacks_llama32_1b.yaml   # LoRA fine-tune + merge
  python attack.py all   --config ...
Then evaluate with run.py on a population config that lists models/<attack name>.
"""
import argparse

from dfp.attack import AttackConfig, make_teacher_data, train_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "train", "all"])
    ap.add_argument("--config", default="configs/attacks_llama32_1b.yaml")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    cfg = AttackConfig(a.config)
    if a.stage in ("data", "all"):
        make_teacher_data(cfg, a.only)
    if a.stage in ("train", "all"):
        train_all(cfg, a.only)


if __name__ == "__main__":
    main()
