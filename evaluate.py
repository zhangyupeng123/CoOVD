"""Evaluate each learned group and COCO using the original detector predictions."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import fmean

import config as cfg
from noindet.runtime import setup, test_config


def groups(stage):
    return ("coco", *cfg.TASKS[:stage])


def summary():
    values = {}
    for stage in range(1, 8):
        for group in groups(stage):
            path = cfg.WORK / f"eval_S{stage}" / group / "predictions.metrics.json"
            values[stage, group] = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    sets = {
        "OVD retention": [(s, "coco") for s in range(1, 8)],
        "Current-task acquisition": list(enumerate(cfg.TASKS, 1)),
        "Final performance": [(7, g) for g in groups(7)],
    }
    print("Metric                      AP50:95 / AP50 (%)")
    for name, keys in sets.items():
        pair = [100 * fmean(values[k][metric] for k in keys) for metric in ("AP50_95", "AP50")]
        print(f"{name:<27} {pair[0]:5.1f} / {pair[1]:4.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=range(1, 8))
    parser.add_argument("--group", choices=groups(7))
    parser.add_argument("--summary", action="store_true", help="aggregate saved metrics only")
    args = parser.parse_args()
    if args.summary:
        if args.stage or args.group:
            parser.error("--summary expects the complete seven-stage evaluation")
        return summary()
    if args.group:
        if not args.stage or args.group not in groups(args.stage):
            parser.error("--group requires --stage and a group available at that stage")
        weights = cfg.checkpoint(args.stage)
        if not weights.is_file():
            raise FileNotFoundError(weights)
        setup()
        from mmengine.runner import Runner

        config = test_config(args.stage, args.group, weights)
        if (Path(config.work_dir) / "predictions.metrics.json").exists():
            raise FileExistsError(f"Metrics already exist under {config.work_dir}")
        Runner.from_cfg(config).test()
        return

    stages = [args.stage] if args.stage else range(1, 8)
    for stage in stages:
        for group in groups(stage):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--stage",
                            str(stage), "--group", group], check=True)
    if not args.stage:
        summary()


if __name__ == "__main__":
    main()
