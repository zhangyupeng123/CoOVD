"""Token-budgeted old-class negatives with exact GT label remapping."""

import numpy as np
from mmcv.transforms import BaseTransform
from transformers import AutoTokenizer
from mmdet.models.detectors.grounding_dino import clean_label_name
from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class NoInDetPrompt(BaseTransform):
    def __init__(self, tokenizer_name, common_classes, historical_classes=(),
                 max_tokens=256, max_old_negatives=32):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.common = tuple(common_classes)
        self.history = tuple(historical_classes)
        self.max_tokens = int(max_tokens)
        self.max_old_negatives = int(max_old_negatives)
        if self.max_old_negatives < 1:
            raise ValueError('At least one old-class negative is required.')

    def _fits(self, names):
        caption = ''.join(clean_label_name(name).strip() + '. ' for name in names)
        return len(self.tokenizer.encode(caption, add_special_tokens=True)) <= self.max_tokens

    def transform(self, results):
        classes = tuple(results['text'])
        labels = results['gt_bboxes_labels']
        positives = sorted(set(int(x) for x in labels))
        names = [classes[i] for i in positives]
        if not names or not self._fits(names):
            raise ValueError('Current positive concepts exceed the text token budget.')
        seen = {clean_label_name(n).strip().lower() for n in names}
        history = [n for n in self.history
                   if clean_label_name(n).strip().lower() not in seen]
        common = [n for n in self.common
                  if clean_label_name(n).strip().lower() not in seen]
        # Alternating shuffled history/common pools provides both negative types.
        history = [history[i] for i in np.random.permutation(len(history))]
        common = [common[i] for i in np.random.permutation(len(common))]
        candidates = []
        for i in range(max(len(history), len(common))):
            if i < len(history):
                candidates.append(history[i])
            if i < len(common):
                candidates.append(common[i])
        old_count = 0
        for name in candidates:
            key = clean_label_name(name).strip().lower()
            if key not in seen and self._fits(names + [name]):
                names.append(name)
                seen.add(key)
                old_count += 1
                if old_count >= self.max_old_negatives:
                    break
        if old_count == 0:
            raise ValueError('No token budget remains for old-class negatives.')
        # Other current-task classes remain negatives when space permits.
        for i, name in enumerate(classes):
            if i not in positives and self._fits(names + [name]):
                names.append(name)
        remap = {old: new for new, old in enumerate(positives)}
        results['gt_bboxes_labels'] = np.asarray(
            [remap[int(label)] for label in labels], dtype=labels.dtype)
        results['text'] = tuple(names)
        results['custom_entities'] = True
        return results
