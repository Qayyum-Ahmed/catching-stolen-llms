"""Utility evaluation (WildBench WB-Score, judged by `claude -p`).

  python utility.py generate --config configs/utility_wildbench.yaml [--only name ...]
  python utility.py judge    --config ... [--only name ...] [--limit N]
  python utility.py report   --config ...
  python utility.py all      --config ...
All stages are resumable. `generate` runs each model in its own subprocess (`generate-one`).
"""
import argparse

from dfp.wildbench import WBConfig, generate_all, judge_all, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tasks", "generate", "generate-one", "judge", "report", "all"])
    ap.add_argument("--config", default="configs/utility_wildbench.yaml")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--limit", type=int, help="judge at most N answers per model (for a trial)")
    ap.add_argument("--max-tasks", type=int, help="generate-one: handle at most N tasks, then exit")
    a = ap.parse_args()
    cfg = WBConfig(a.config)
    if a.stage == "tasks":
        from dfp.wildbench import load_tasks
        load_tasks(cfg)
    if a.stage == "generate-one":  # one model, in this process (called by `generate`)
        generate_all(cfg, a.only, config_path=None, max_tasks=a.max_tasks)
    if a.stage in ("generate", "all"):
        generate_all(cfg, a.only, config_path=a.config)
    if a.stage in ("judge", "all"):
        judge_all(cfg, a.only, a.limit)
    if a.stage in ("report", "all"):
        report(cfg)


if __name__ == "__main__":
    main()
