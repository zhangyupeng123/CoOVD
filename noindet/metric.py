"""Unfiltered detector predictions, evaluated by unmodified pycocotools."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from mmengine.evaluator import BaseMetric
from mmdet.registry import METRICS
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

NAMES = ('AP50_95', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large',
         'AR1', 'AR10', 'AR100', 'AR_small', 'AR_medium', 'AR_large')


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def official_coco_evaluate(annotation, predictions, image_ids):
    """COCO defaults: IoU .50:.05:.95, 101 recalls, maxDets [1,10,100]."""
    gt = COCO(str(annotation))
    expected = set(gt.getImgIds())
    if len(image_ids) != len(set(image_ids)) or set(image_ids) != expected:
        raise RuntimeError('Incomplete or duplicate evaluation-image coverage.')
    categories = set(gt.getCatIds())
    for pred in predictions:
        if pred['image_id'] not in expected or pred['category_id'] not in categories:
            raise ValueError('Prediction ID absent from evaluation annotation.')
        if not np.isfinite([pred['score'], *pred['bbox']]).all():
            raise FloatingPointError('Non-finite prediction.')
        if not 0 <= pred['score'] <= 1 or min(pred['bbox'][2:]) < 0:
            raise ValueError('Invalid score or COCO xywh box.')
    if predictions:
        dt = gt.loadRes(copy.deepcopy(predictions))
    else:
        dt = COCO()
        dt.dataset = dict(images=copy.deepcopy(gt.dataset['images']),
                          categories=copy.deepcopy(gt.dataset['categories']),
                          annotations=[])
        dt.createIndex()
    evaluator = COCOeval(gt, dt, 'bbox')
    evaluator.params.imgIds = sorted(expected)
    evaluator.params.catIds = sorted(categories)
    assert evaluator.params.maxDets == [1, 10, 100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {name: float(v) for name, v in zip(NAMES, evaluator.stats)}


def array(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)


@METRICS.register_module()
class StandardCocoMetric(BaseMetric):
    default_prefix = 'coco'

    def __init__(self, ann_file, outfile_prefix, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.ann_file = str(ann_file)
        self.outfile_prefix = str(outfile_prefix)
        annotation = json.loads(Path(ann_file).read_text())
        self.classes = tuple(c['name'] for c in annotation['categories'])
        self.cat_ids = [c['id'] for c in annotation['categories']]

    def process(self, data_batch, data_samples):
        if tuple(self.dataset_meta['classes']) != self.classes:
            raise RuntimeError('Prediction label order differs from annotation category order.')
        for sample in data_samples:
            if hasattr(sample, 'to_dict'):
                sample = sample.to_dict()
            image_id = int(sample['img_id'])
            instance = sample['pred_instances']
            boxes, scores, labels = (array(instance[k]) for k in ('bboxes', 'scores', 'labels'))
            if not len(boxes) == len(scores) == len(labels):
                raise RuntimeError('Prediction tensor lengths differ.')
            rows = []
            for box, score, label in zip(boxes, scores, labels):
                label = int(label)
                if not 0 <= label < len(self.cat_ids):
                    raise ValueError('Prediction label is outside the task vocabulary.')
                x1, y1, x2, y2 = map(float, box)
                rows.append(dict(image_id=image_id, category_id=self.cat_ids[label],
                                 score=float(score), bbox=[x1, y1, x2 - x1, y2 - y1]))
            # Retain all rows: no NMS, confidence filtering, label argmax,
            # top-k changes, ground-truth pruning, or duplicate-box removal.
            self.results.append((image_id, rows))

    def compute_metrics(self, results):
        images = [image for image, _ in results]
        rows = [row for _, predictions in results for row in predictions]
        metrics = official_coco_evaluate(self.ann_file, rows, images)
        prefix = Path(self.outfile_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prediction_path = Path(str(prefix) + '.bbox.json')
        prediction_path.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False))
        record = dict(metrics=metrics, image_count=len(images), prediction_count=len(rows),
                      image_ids=images, no_extra_nms=True, score_threshold=None,
                      max_dets=[1, 10, 100], annotation_sha256=sha(self.ann_file),
                      predictions_sha256=sha(prediction_path),
                      predictions_bytes=prediction_path.stat().st_size,
                      main_report_pair=['AP50_95', 'AP50'])
        Path(str(prefix) + '.metrics.json').write_text(json.dumps(record, indent=2) + '\n')
        return metrics
