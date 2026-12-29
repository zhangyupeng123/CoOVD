"""MMEngine configuration for one training stage or one evaluation group."""

import sys
from pathlib import Path

import config as cfg
from .data import annotation, canonical, classes, common_names, dataset


def setup():
    if not (cfg.LLMDET / "mmdet").is_dir():
        raise FileNotFoundError("Set LLMDET_ROOT to the official LLMDet checkout.")
    if not (cfg.BERT / "config.json").is_file():
        raise FileNotFoundError(f"Missing local BERT model at {cfg.BERT}")
    sys.path.insert(0, str(cfg.LLMDET))
    import torch
    import mmdet
    from mmdet.utils import register_all_modules

    if Path(mmdet.__file__).resolve().parent != cfg.LLMDET / "mmdet":
        raise ImportError("The active mmdet module is not from the selected LLMDet checkout.")
    register_all_modules()
    from . import kpd, metric, model, optimizer, transforms  # noqa: F401

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def base_config(training, weights, output, seed):
    from mmengine.config import Config

    base = Config.fromfile(str(cfg.LLMDET / "configs" / "grounding_dino_swin_t.py"))
    # Use only the detector architecture. No upstream pretraining data or optimizer.
    model = base.model.to_dict()
    model.update(lmm=None, lmm_connector=None, use_autocast=False,
                 freeze_backbone=True, freeze_lm=not training,
                 test_cfg=dict(max_per_img=300, chunked_size=-1))
    model["language_model"].update(name=str(cfg.BERT), use_checkpoint=True)
    hooks = dict(logger=dict(type="LoggerHook", interval=20),
                 timer=dict(type="IterTimerHook"),
                 sampler_seed=dict(type="DistSamplerSeedHook"),
                 param_scheduler=dict(type="ParamSchedulerHook"),
                 visualization=dict(type="GroundingVisualizationHook", draw=False),
                 checkpoint=dict(type="CheckpointHook", by_epoch=True, interval=cfg.EPOCHS,
                                 save_last=True, max_keep_ckpts=1, save_optimizer=False))
    return Config(dict(
        model=model, default_scope="mmdet", default_hooks=hooks,
        env_cfg=dict(cudnn_benchmark=False, dist_cfg=dict(backend="nccl", timeout=36000),
                     mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0)),
        log_processor=dict(type="LogProcessor", by_epoch=True, window_size=50),
        visualizer=dict(type="DetLocalVisualizer", name="visualizer",
                        vis_backends=[dict(type="LocalVisBackend")]),
        randomness=dict(seed=seed, diff_rank_seed=False), load_from=str(weights),
        work_dir=str(output), resume=False))


def train_config(stage, seed):
    common = common_names()
    task = cfg.TASKS[stage - 1]
    current = classes(task, "train")
    history = tuple(name for g in cfg.TASKS[:stage - 1] for name in classes(g, "train"))
    if {canonical(x) for x in common} & {canonical(x) for x in history + current}:
        raise ValueError("Common-100 overlaps a Novel-114 concept.")
    parent = cfg.checkpoint(stage - 1)
    c = base_config(True, parent, cfg.stage_dir(stage), seed)
    c.model.type = "NoInDet"
    c.model.noindet = dict(text_unfreeze_layers=cfg.TEXT_LAYERS, common_classes=common,
                           historical_classes=history, teacher_checkpoint=str(parent),
                           concept_batch_size=16)
    pipeline = [
        dict(type="LoadImageFromFile"),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(type="RandomFlip", prob=0.5),
        dict(type="RandomChoiceResize", keep_ratio=True,
             scales=[(s, 1333) for s in range(480, 801, 32)]),
        dict(type="FilterAnnotations", min_gt_bbox_wh=(0.01, 0.01)),
        dict(type="NoInDetPrompt", tokenizer_name=str(cfg.BERT), common_classes=common,
             historical_classes=history, max_tokens=256, max_old_negatives=32),
        dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape",
             "scale_factor", "flip", "flip_direction", "text", "custom_entities")),
    ]
    c.train_dataloader = dict(
        batch_size=cfg.BATCH_SIZE, num_workers=4, persistent_workers=True, drop_last=False,
        sampler=dict(type="DefaultSampler", shuffle=True),
        dataset=dataset(task, current, True, pipeline))
    c.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=cfg.EPOCHS, val_interval=cfg.EPOCHS)
    c.optim_wrapper = dict(
        type="NoInDetOptimWrapper", accumulative_counts=cfg.ACCUMULATION,
        optimizer=dict(type="AdamW", lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY),
        clip_grad=dict(max_norm=0.1, norm_type=2))
    c.auto_scale_lr = dict(enable=False, base_batch_size=16)
    c.param_scheduler = [dict(type="MultiStepLR", by_epoch=True, begin=0, end=cfg.EPOCHS,
                              milestones=cfg.MILESTONES, gamma=0.1)]
    c.custom_hooks = [dict(type="NoInDetHook", keep_ratio=cfg.KEEP_RATIO,
                           refresh_optimizer_steps=1, first_update_unmasked=True)]
    return c


def test_config(stage, group, weights):
    output = cfg.WORK / f"eval_S{stage}" / group
    c = base_config(False, weights, output, cfg.SEED)
    pipeline = [
        dict(type="LoadImageFromFile", imdecode_backend="pillow"),
        dict(type="FixScaleResize", scale=(800, 1333), keep_ratio=True, backend="pillow"),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape",
             "img_shape", "scale_factor", "text", "custom_entities")),
    ]
    c.test_dataloader = dict(
        batch_size=1, num_workers=2, persistent_workers=False,
        sampler=dict(type="DefaultSampler", shuffle=False),
        dataset=dataset(group, classes(group, "val"), False, pipeline))
    c.test_cfg = dict(type="TestLoop")
    c.test_evaluator = dict(type="StandardCocoMetric", ann_file=str(annotation(group, "val")),
                            outfile_prefix=str(output / "predictions"), prefix=group)
    return c
