"""Novel-114 and COCO prompts follow the category order in the annotations."""

import json

import config as cfg


def canonical(name):
    return name.replace("_", " ").strip().lower()


def annotation(group, split):
    if group == "coco":
        if split != "val":
            raise ValueError("COCO is used only for evaluation.")
        return cfg.COCO / "annotations" / "instances_val2017.json"
    return cfg.NOVEL / f"{group}_{split}.json"


def classes(group, split):
    path = annotation(group, split)
    if not path.is_file():
        raise FileNotFoundError(f"Missing annotation {path}. Check the dataset root and split.")
    categories = json.loads(path.read_text(encoding="utf-8-sig"))["categories"]
    names = tuple(c["name"] for c in categories)
    count = 80 if group == "coco" else int(group.rsplit("_", 1)[1])
    if (len(names) != count or len({c["id"] for c in categories}) != count
            or len({canonical(n) for n in names}) != count):
        raise ValueError(f"Expected {count} distinct categories in {path}")
    return names


def vocabulary():
    groups = [classes(group, "train") for group in cfg.TASKS]
    unique = {canonical(name) for group in groups for name in group}
    if len(unique) != 114:
        raise ValueError("Expected seven disjoint groups covering 114 categories.")
    return groups


def common_names():
    if not cfg.COMMON.is_file():
        raise FileNotFoundError("Run 'python prepare.py common' or provide COMMON_100.")
    names = [s.strip() for s in cfg.COMMON.read_text(encoding="utf-8-sig").splitlines()
             if s.strip()]
    if len(names) != 100 or len({canonical(s) for s in names}) != 100:
        raise ValueError("Common-100 needs exactly 100 distinct nonempty lines. "
                         "Run 'python prepare.py common' to fill the empty template.")
    return names


def dataset(group, names, training, pipeline):
    ann = annotation(group, "train" if training else "val")
    root, images = (cfg.COCO, "val2017/") if group == "coco" else (cfg.NOVEL, "image/")
    if not (root / images).is_dir():
        raise FileNotFoundError(root / images)
    ds = dict(type="CocoDataset", data_root=str(root), ann_file=str(ann.relative_to(root)),
              data_prefix=dict(img=images), metainfo=dict(classes=tuple(names)),
              return_classes=True, test_mode=not training, pipeline=pipeline)
    if training:
        ds["filter_cfg"] = dict(filter_empty_gt=True)
    return ds
