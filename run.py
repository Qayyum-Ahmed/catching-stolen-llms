"""Entry point.

  python run.py all       --config configs/llama32_1b.yaml
  python run.py collect   --config ... [--only name1 name2]
  python run.py featurize --config ... [--force]
  python run.py analyze   --config ...
"""
import argparse

from dfp.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "featurize", "analyze", "visualize", "all"])
    ap.add_argument("--config", default="configs/llama32_1b.yaml")
    ap.add_argument("--only", nargs="*", help="collect only these model names")
    ap.add_argument("--force", action="store_true", help="recompute features")
    ap.add_argument("--length-control", default="none", choices=["none", "group_min"],
                    help="group_min: cut every answer to the shortest answer any model gave to that prompt")
    ap.add_argument("--floor", type=int, default=30, help="group_min: prompts cut below this many chars are excluded from text similarity")
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.stage in ("collect", "all"):
        from dfp.collect import collect
        collect(cfg, args.only)
    if args.stage in ("featurize", "all"):
        from dfp.featurize import featurize
        featurize(cfg, args.force, args.length_control, args.floor)
    if args.stage in ("analyze", "all"):
        from dfp.analyze import analyze
        from dfp.featurize import variant_tag
        analyze(cfg, variant_tag(args.length_control))
    if args.stage in ("visualize", "all"):
        from dfp.featurize import variant_tag
        from dfp.visualize import visualize
        visualize(cfg, variant_tag(args.length_control))


if __name__ == "__main__":
    main()
