"""RSSD: absolute semantics and concept-relation stability."""

import copy
from pathlib import Path

import torch
import torch.nn.functional as F

from mmdet.models.detectors.grounding_dino import clean_label_name


def encode_concepts(language_model, projector, names, batch_size=32):
    """Pool concept words at encoder and deployable projector levels.

    Each concept is an independent subsentence. Special/punctuation tokens
    are excluded, and the same cleaned names are used by detection prompts.
    Eval mode disables dropout but DOES NOT disable student autograd.
    """
    encoder_rows, projected_rows = [], []
    tokenizer = language_model.tokenizer
    device = next(language_model.parameters()).device
    for start in range(0, len(names), batch_size):
        captions = [clean_label_name(n).strip() + '. '
                    for n in names[start:start + batch_size]]
        tokens = tokenizer.batch_encode_plus(
            captions, max_length=language_model.max_tokens,
            padding='max_length' if language_model.pad_to_max else 'longest',
            truncation=True, return_tensors='pt').to(device)
        embedded = language_model(captions)['embedded']
        mask = tokens.attention_mask.bool()
        special_ids = set(tokenizer.all_special_ids)
        special_ids.update(tokenizer.convert_tokens_to_ids(['.', '?']))
        for token_id in special_ids:
            mask = mask & tokens.input_ids.ne(token_id)
        if not mask.any(dim=-1).all():
            raise ValueError('A CoOVD concept contains no valid word tokens.')
        weights = mask.unsqueeze(-1).to(embedded.dtype)
        denom = weights.sum(dim=1).clamp_min(1)
        encoder_rows.append((embedded * weights).sum(dim=1) / denom)
        projected_rows.append((projector(embedded) * weights).sum(dim=1) / denom)
    return torch.cat(encoder_rows), torch.cat(projected_rows)


def rssd_terms(student_encoder, student_projected, teacher_encoder,
               teacher_projected):
    """Concept-level cosine anchors plus pairwise cosine relation matrices."""
    student_encoder = F.normalize(student_encoder.float(), dim=-1)
    student_projected = F.normalize(student_projected.float(), dim=-1)
    teacher_encoder = F.normalize(teacher_encoder.float(), dim=-1)
    teacher_projected = F.normalize(teacher_projected.float(), dim=-1)
    return {
        'encoder_abs': (1 - (student_encoder * teacher_encoder).sum(-1)
                        .clamp(-1, 1)).mean(),
        'projector_abs': (1 - (student_projected * teacher_projected).sum(-1)
                          .clamp(-1, 1)).mean(),
        'encoder_rel': F.smooth_l1_loss(
            student_encoder @ student_encoder.t(),
            teacher_encoder @ teacher_encoder.t()),
        'projector_rel': F.smooth_l1_loss(
            student_projected @ student_projected.t(),
            teacher_projected @ teacher_projected.t()),
    }


class CoOVDRegularizer:
    """A training-only helper; never registered in model.state_dict().

    The previous task's frozen text teacher is encoded once and discarded.
    Its cached representations are mathematically equivalent for this
    fixed Common-100 + history vocabulary and add no inference model parameters.
    """

    def __init__(self, common_classes, historical_classes,
                 teacher_checkpoint, concept_batch_size=32,
                 rssd_weight=1.0, absolute_weight=1.0, relation_weight=1.0):
        self.names = tuple(dict.fromkeys(
            list(common_classes) + list(historical_classes)))
        if not self.names:
            raise ValueError('CoOVD requires an old-knowledge text vocabulary.')
        self.teacher_checkpoint = str(teacher_checkpoint)
        self.batch_size = int(concept_batch_size)
        self.rssd_weight = float(rssd_weight)
        self.absolute_weight = float(absolute_weight)
        self.relation_weight = float(relation_weight)
        self.teacher_encoder = None
        self.teacher_projected = None

    @torch.no_grad()
    def initialize(self, model):
        path = Path(self.teacher_checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f'Previous-task text teacher missing: {path}')
        checkpoint = torch.load(str(path), map_location='cpu')
        full_state = checkpoint.get('state_dict', checkpoint)
        full_state = {key.removeprefix('module.'): value
                      for key, value in full_state.items()}
        device = next(model.parameters()).device
        teacher_lm = copy.deepcopy(model.language_model).to(device).eval()
        teacher_map = copy.deepcopy(model.text_feat_map).to(device).eval()
        for prefix, module in [('language_model.', teacher_lm),
                               ('text_feat_map.', teacher_map)]:
            state = {key[len(prefix):]: value for key, value in full_state.items()
                     if key.startswith(prefix)}
            if not state:
                raise ValueError(f'Teacher checkpoint has no {prefix} parameters.')
            module.load_state_dict(state, strict=True)
            module.requires_grad_(False)
        del checkpoint, full_state, state
        self.teacher_encoder, self.teacher_projected = encode_concepts(
            teacher_lm, teacher_map, self.names, self.batch_size)
        self.teacher_encoder = self.teacher_encoder.detach()
        self.teacher_projected = self.teacher_projected.detach()

    def terms(self, model):
        if self.teacher_encoder is None:
            raise RuntimeError('NoInDetHook must initialize the teacher after loading weights.')
        enc, projected = encode_concepts(
            model.language_model, model.text_feat_map, self.names, self.batch_size)
        return rssd_terms(enc, projected, self.teacher_encoder,
                          self.teacher_projected)

    def loss(self, model):
        if self.rssd_weight == 0:
            return {}
        terms = self.terms(model)
        return {f'loss_coovd_{key}': value * self.rssd_weight *
                (self.absolute_weight if key.endswith('_abs')
                 else self.relation_weight)
                for key, value in terms.items()}

    def probe(self, model):
        terms = self.terms(model)
        return terms['encoder_abs'] + terms['projector_abs']
