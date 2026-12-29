"""NoInDet with the original GroundingDINO detector state layout."""
from mmdet.models.detectors.grounding_dino import GroundingDINO
from mmdet.registry import MODELS
from .rssd import CoOVDRegularizer


@MODELS.register_module()
class NoInDet(GroundingDINO):
    def __init__(self, noindet, **kwargs):
        super().__init__(**kwargs)
        self.noindet_cfg = dict(noindet)
        self.requires_grad_(False)
        self.freeze_backbone = True
        self.freeze_lm = False
        layers = self.language_model.language_backbone.body.model.encoder.layer
        count = int(self.noindet_cfg.get('text_unfreeze_layers', 4))
        if not 1 <= count <= len(layers):
            raise ValueError('Invalid number of trainable BERT layers.')
        layers[-count:].requires_grad_(True)
        self.text_feat_map.requires_grad_(True)
        common = self.noindet_cfg['common_classes']
        if len(common) != 100 or len(set(common)) != 100:
            raise ValueError('Provide 100 distinct common concepts.')
        self.noindet_regularizer = CoOVDRegularizer(
            common_classes=common,
            historical_classes=self.noindet_cfg.get('historical_classes', ()),
            teacher_checkpoint=self.noindet_cfg['teacher_checkpoint'],
            concept_batch_size=self.noindet_cfg.get('concept_batch_size', 16))
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        # Frozen visual statistics and deterministic text-space preservation.
        # eval() changes dropout behavior but does not turn off student autograd.
        self.backbone.eval()
        self.neck.eval()
        self.language_model.eval()
        return self

    def loss(self, batch_inputs, batch_data_samples):
        losses = super().loss(batch_inputs, batch_data_samples)
        losses.update(self.noindet_regularizer.loss(self))
        return losses
