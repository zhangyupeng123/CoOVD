"""Prepare the text vocabulary and detection-only LLMDet initialization."""

import argparse
import ast
import hashlib
import random
import urllib.request
from pathlib import Path

import config as cfg
from noindet.data import canonical, vocabulary


OPENCLIP = ("https://raw.githubusercontent.com/mlfoundations/open_clip/"
            "7d8fd0dac57c45b099a6bbf2190ff2abff9f003a/src/open_clip/zero_shot_metadata.py")
TINY_SHA256 = "9f0eb4de246c9c8df7194a921a335f8c3f24c95d3c0dcb1afd22cf3db4cad042"


def sample_names(imagenet, objects, groups):
    if len(imagenet) != 1000 or len(objects) != 365:
        raise ValueError("Expected the ImageNet-1K and Objects365-v2 class lists.")
    excluded = {canonical(s) for group in groups for s in group}
    candidates = {canonical(s) for s in [*imagenet, *objects]}
    return random.Random(cfg.COMMON_SEED).sample(sorted(candidates - excluded), 100)


def prepare_common(metadata):
    if cfg.COMMON.exists() and cfg.COMMON.read_text(encoding="utf-8-sig").strip():
        raise FileExistsError(f"Retaining the nonempty vocabulary at {cfg.COMMON}.")
    groups = vocabulary()
    obj_path = cfg.LLMDET / "mmdet/evaluation/functional/class_names.py"
    if not obj_path.is_file():
        raise FileNotFoundError(f"{obj_path} not found. Set LLMDET_ROOT.")
    # Read only the two literal lists. Never import or execute downloaded code.
    obj_tree = ast.parse(obj_path.read_text(encoding="utf-8"))
    func = next(n for n in obj_tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "objects365v2_classes")
    objects = ast.literal_eval(next(n.value for n in func.body if isinstance(n, ast.Return)))
    if metadata is None:
        with urllib.request.urlopen(OPENCLIP, timeout=30) as response:
            source = response.read().decode("utf-8")
    else:
        source = metadata.read_text(encoding="utf-8")
    imagenet = ast.literal_eval(next(n.value for n in ast.parse(source).body
                                     if isinstance(n, ast.Assign)
                                     and getattr(n.targets[0], "id", "") == "IMAGENET_CLASSNAMES"))
    names = sample_names(imagenet, objects, groups)
    cfg.COMMON.parent.mkdir(parents=True, exist_ok=True)
    cfg.COMMON.write_text("\n".join(names) + "\n", encoding="utf-8")
    print(f"Created {cfg.COMMON}")


def prepare_weights():
    import torch

    if cfg.BASE.exists():
        raise FileExistsError(f"Retaining existing file {cfg.BASE}")
    with cfg.TINY.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != TINY_SHA256:
            raise ValueError("Expected the official LLMDet tiny.pth (Swin-T).")
        f.seek(0)
        state = torch.load(f, map_location="cpu")["state_dict"]
    caption_heads = ("lmm.", "connector.", "region_connector.",
                     "image_seperate.", "ref_point_head.")
    detector = {k: v for k, v in state.items() if not k.startswith(caption_heads)}
    if len(detector) != 908 or len(state) - len(detector) != 722:
        raise RuntimeError("Unexpected LLMDet checkpoint layout.")
    cfg.BASE.parent.mkdir(parents=True, exist_ok=True)
    with cfg.BASE.open("xb") as f:
        torch.save(dict(state_dict=detector), f)
    print(f"Created {cfg.BASE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    common = commands.add_parser("common", help="populate the empty Common-100 file")
    common.add_argument("--imagenet", type=Path, help="local OpenCLIP zero_shot_metadata.py")
    commands.add_parser("weights", help="extract detector weights from tiny.pth")
    args = parser.parse_args()
    if args.action == "common":
        prepare_common(args.imagenet)
    else:
        prepare_weights()
