"""Paths and defaults shared by the NoInDet command-line tools."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def location(key, default):
    return Path(os.environ.get(key, default)).expanduser().resolve()


LLMDET = location("LLMDET_ROOT", ROOT.parent / "LLMDet")
NOVEL = location("NOVEL114_ROOT", ROOT / "data" / "Novel-114")
COCO = location("COCO_ROOT", ROOT / "data" / "coco")
BERT = location("BERT_ROOT", ROOT / "weights" / "bert-base-uncased")
TINY = location("LLMDET_TINY", ROOT / "weights" / "tiny.pth")
BASE = location("DETECTOR_INIT", ROOT / "weights" / "detector.pth")
COMMON = location("COMMON_100", ROOT / "configs" / "common_100.txt")
WORK = location("WORK_DIR", ROOT / "work_dirs" / "noindet")

TASKS = (
    "animals_25", "clothes_6", "cold_weapons_4", "foods_24",
    "instruments_12", "plants_25", "vessels_18",
)
TEXT_LAYERS = 4
KEEP_RATIO = 0.5
LR = 5e-5
WEIGHT_DECAY = 1e-4
EPOCHS = 24
MILESTONES = [11, 20]
BATCH_SIZE = 2
ACCUMULATION = 8
SEED = 624982218
COMMON_SEED = 624982218


def stage_dir(stage):
    return WORK / f"S{stage}_{TASKS[stage - 1]}"


def checkpoint(stage):
    if stage == 0:
        return BASE
    return stage_dir(stage) / f"epoch_{EPOCHS}.pth"
