"""Train NoInDet sequentially or resume at a stage boundary."""

import argparse
import subprocess
import sys
from pathlib import Path

import config as cfg
from noindet.data import canonical, common_names, vocabulary
from noindet.runtime import setup, train_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--stage", type=int, choices=range(1, 8), help="train just this stage")
    parser.add_argument("--start", type=int, choices=range(1, 8), default=1)
    args = parser.parse_args()
    if args.stage and args.start != 1:
        parser.error("use --start or --stage separately")

    names = {canonical(s) for s in common_names()}
    if any(canonical(s) in names for group in vocabulary() for s in group):
        raise ValueError("Common-100 must exclude all Novel-114 categories.")
    if not args.stage:
        # Each process starts with a fresh optimizer, RNG and MMEngine registry.
        for stage in range(args.start, len(cfg.TASKS) + 1):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--stage",
                            str(stage), "--seed", str(args.seed)], check=True)
        return

    stage = args.stage
    parent = cfg.checkpoint(stage - 1)
    if not parent.is_file():
        raise FileNotFoundError(f"Missing initialization {parent}")
    if cfg.stage_dir(stage).exists():
        raise FileExistsError("Stage directory exists. Choose a fresh WORK_DIR or use --start.")
    setup()
    from mmengine.runner import Runner

    runner = Runner.from_cfg(train_config(stage, args.seed))
    runner.train()
    if not cfg.checkpoint(stage).is_file():
        raise RuntimeError(f"Stage {stage} did not save its endpoint.")


if __name__ == "__main__":
    main()
