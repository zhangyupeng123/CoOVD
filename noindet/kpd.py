"""Exact global-quantile KPD, aligned with optimizer rather than micro steps."""
import math
import torch
from mmengine.hooks import Hook
from mmdet.registry import HOOKS
from .optimizer import NoInDetOptimWrapper


def exact_masks(named_params, gradients, ratio):
    if not 0 < ratio <= 1:
        raise ValueError('KPD ratio must be in (0, 1].')
    values = []
    for (name, param), grad in zip(named_params.items(), gradients):
        if grad is not None and not torch.isfinite(grad).all():
            raise FloatingPointError('Non-finite probe gradient: ' + name)
        values.append((torch.zeros_like(param) if grad is None
                       else grad.detach().abs()).reshape(-1).float())
    flat = torch.cat(values)
    n = flat.numel()
    # torch.quantile rejects inputs with > 2**24 elements. Two order statistics
    # implement its exact default linear quantile without subsampling gradients.
    position = ratio * (n - 1)
    lower, upper = math.floor(position), math.ceil(position)
    lo = torch.kthvalue(flat, lower + 1).values
    hi = lo if lower == upper else torch.kthvalue(flat, upper + 1).values
    threshold = lo + (hi - lo) * (position - lower)
    masks = {}
    kept = 0
    for (name, param), grad in zip(named_params.items(), gradients):
        mask = (torch.ones_like(param, dtype=torch.bool) if grad is None
                else grad.detach().abs() <= threshold)
        masks[name] = mask
        kept += int(mask.sum())
    return masks, dict(elements=n, threshold=float(threshold),
                       kept_fraction=kept / n, probe_max=float(flat.max()),
                       zero_probe=bool(flat.max() == 0), exact_quantile=True)


@HOOKS.register_module()
class NoInDetHook(Hook):
    priority = 'NORMAL'

    def __init__(self, keep_ratio=0.5, refresh_optimizer_steps=1,
                 first_update_unmasked=True):
        self.ratio = float(keep_ratio)
        self.interval = int(refresh_optimizer_steps)
        self.first_update_unmasked = bool(first_update_unmasked)
        if not 0 < self.ratio <= 1 or self.interval < 1:
            raise ValueError('Invalid KPD protocol.')
        self.refreshes = 0
        self.last_step = -1

    @staticmethod
    def model(runner):
        return runner.model.module if hasattr(runner.model, 'module') else runner.model

    def before_train(self, runner):
        model = self.model(runner)
        wrapper = runner.optim_wrapper
        if not isinstance(wrapper, NoInDetOptimWrapper):
            raise TypeError('NoInDet needs its protected optimizer wrapper.')
        wrapper.bind_model(model)
        model.noindet_regularizer.initialize(model)
        self.last_step = wrapper.mask_refresh_iter
        runner.logger.info('[NoInDet] teacher=%s, common=%s, history=%s',
                           model.noindet_cfg['teacher_checkpoint'],
                           len(model.noindet_cfg['common_classes']),
                           len(model.noindet_cfg.get('historical_classes', ())))

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        wrapper = runner.optim_wrapper
        accumulation = int(wrapper._accumulative_counts)
        if wrapper._inner_count % accumulation:
            return
        step = wrapper._inner_count // accumulation
        if self.first_update_unmasked and step == 0:
            return
        if self.ratio == 1 or (self.last_step >= 0 and
                               step - self.last_step < self.interval):
            return
        model = self.model(runner)
        with torch.enable_grad(), torch.autocast(
                device_type=next(model.parameters()).device.type, enabled=False):
            probe = model.noindet_regularizer.probe(model)
            gradients = torch.autograd.grad(
                probe, tuple(wrapper.named_params.values()), allow_unused=True)
        masks, stats = exact_masks(wrapper.named_params, gradients, self.ratio)
        wrapper.set_masks(masks)
        wrapper.mask_refresh_iter = step
        self.last_step = step
        self.refreshes += 1
        if self.refreshes <= 2 or self.refreshes % 20 == 0:
            runner.logger.info('[NoInDet/KPD] optimizer_step=%s stats=%s', step, stats)

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        for name, value in (outputs or {}).items():
            if 'loss' in name and not torch.isfinite(torch.as_tensor(value)).all():
                raise FloatingPointError('Non-finite training loss: ' + name)

    def before_save_checkpoint(self, runner, checkpoint):
        checkpoint.setdefault('meta', {})['noindet'] = dict(
            text_unfreeze_layers=self.model(runner).noindet_cfg["text_unfreeze_layers"],
            keep_ratio=self.ratio,
            mask_refresh_optimizer_steps=self.interval,
            first_update_unmasked=self.first_update_unmasked,
            exact_global_quantile=True,
            protected_adamw_momentum_and_decay=True)

    def after_train(self, runner):
        if self.ratio < 1 and self.refreshes == 0:
            raise RuntimeError('KPD never refreshed during training.')
        model = self.model(runner)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        unexpected = [n for n in trainable if not (
            n.startswith('language_model.') or n.startswith('text_feat_map.'))]
        if unexpected:
            raise RuntimeError('Non-text parameters unexpectedly trainable: ' + str(unexpected))
