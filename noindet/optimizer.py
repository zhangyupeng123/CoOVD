"""Element-wise KPD that also blocks AdamW momentum and weight decay."""

import torch
from mmengine.optim import OptimWrapper
from mmengine.registry import OPTIM_WRAPPERS


@OPTIM_WRAPPERS.register_module()
class NoInDetOptimWrapper(OptimWrapper):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.named_params = {}
        self.masks = {}
        self.pending_masks = None
        self.mask_refresh_iter = -1

    def bind_model(self, model):
        self.named_params = {name: param for name, param in model.named_parameters()
                             if param.requires_grad}
        if self.pending_masks is not None:
            self.set_masks(self.pending_masks)
            self.pending_masks = None

    def set_masks(self, masks):
        if set(masks) != set(self.named_params):
            raise ValueError('KPD masks must cover every trainable text parameter.')
        for name, mask in masks.items():
            if mask.shape != self.named_params[name].shape:
                raise ValueError(f'KPD mask shape mismatch for {name}.')
        self.masks = {name: value.to(device=self.named_params[name].device,
                                    dtype=torch.bool)
                      for name, value in masks.items()}
        self._clear_masked_momentum()

    @torch.no_grad()
    def _clear_masked_momentum(self):
        for name, mask in self.masks.items():
            param = self.named_params[name]
            for value in self.optimizer.state.get(param, {}).values():
                if torch.is_tensor(value) and value.shape == param.shape:
                    value.masked_fill_(~mask, 0)

    def step(self, **kwargs):
        snapshots = {}
        with torch.no_grad():
            for name, mask in self.masks.items():
                param = self.named_params[name]
                if param.grad is not None:
                    param.grad.mul_(mask)
                    snapshots[name] = param.detach().clone()
            self._clear_masked_momentum()
        super().step(**kwargs)
        with torch.no_grad():
            for name, previous in snapshots.items():
                param = self.named_params[name]
                param.copy_(torch.where(self.masks[name], param, previous))
            self._clear_masked_momentum()

    def state_dict(self):
        state = super().state_dict()
        state['coovd_masks'] = {name: mask.cpu() for name, mask in self.masks.items()}
        state['coovd_mask_refresh_iter'] = self.mask_refresh_iter
        return state

    def load_state_dict(self, state_dict):
        state = dict(state_dict)
        self.pending_masks = state.pop('coovd_masks', {}) or None
        self.mask_refresh_iter = state.pop('coovd_mask_refresh_iter', -1)
        super().load_state_dict(state)
