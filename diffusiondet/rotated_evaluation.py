import contextlib
import copy
import io
import itertools
import json
import os
from collections import OrderedDict
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from detectron2.data import MetadataCatalog
from detectron2.evaluation import DatasetEvaluator
from detectron2.structures.rotated_geometry import canonicalize_rboxes, rotated_iou
from detectron2.utils import comm
from detectron2.utils.file_io import PathManager


class RotatedCOCOeval(COCOeval):
    def computeIoU(self, image_id, category_id):
        gt = self._gts[image_id, category_id]
        dt = self._dts[image_id, category_id]
        order = np.argsort([-d['score'] for d in dt], kind='mergesort')[:self.params.maxDets[-1]]
        dt = [dt[i] for i in order]
        if not dt or not gt:
            return np.zeros((len(dt), len(gt)))
        d = torch.tensor([a['rbbox'] for a in dt], dtype=torch.float64)
        g = torch.tensor([a['rbbox'] for a in gt], dtype=torch.float64)
        ious = rotated_iou(d, g)

        crowd = torch.tensor([bool(a.get('iscrowd', 0)) for a in gt])
        if crowd.any():
            da, ga = d[:, 2:4].prod(-1)[:, None], g[:, 2:4].prod(-1)[None, :]
            intersection = ious * (da + ga) / (1 + ious)
            ious[:, crowd] = (intersection / da.clamp_min(1e-8))[:, crowd]
        return ious.numpy()


class RotatedEvaluator(DatasetEvaluator):
    def __init__(self, dataset_name, distributed=True, output_dir=None):
        self.metadata = MetadataCatalog.get(dataset_name)
        self.distributed, self.output_dir = distributed, output_dir
        with PathManager.open(self.metadata.json_file, 'r') as stream:
            self.dataset = json.load(stream)
        for annotation in self.dataset['annotations']:
            box = annotation.get('rbbox', annotation.get('bbox'))
            if box is None or len(box) != 5:
                raise ValueError('Rotated evaluation requires five-coordinate OBB ground truth.')
            box = torch.tensor([box], dtype=torch.float64)
            if not torch.isfinite(box).all() or not (box[:, 2:4] > 0).all():
                raise ValueError('OBB ground truth must be finite with positive width and height.')
            box = canonicalize_rboxes(box)[0].tolist()
            annotation['rbbox'] = box
            annotation['area'] = box[2] * box[3]
            annotation['iscrowd'] = annotation.get('iscrowd', 0)
            annotation['bbox'] = [box[0] - box[2] / 2, box[1] - box[3] / 2, box[2], box[3]]
        self.predictions = []

    def reset(self):
        self.predictions = []

    def process(self, inputs, outputs):
        reverse = {v: k for k, v in self.metadata.thing_dataset_id_to_contiguous_id.items()}
        for sample, output in zip(inputs, outputs):
            instances = output['instances'].to('cpu')
            for box, score, label in zip(instances.pred_rboxes.tolist(), instances.scores.tolist(), instances.pred_classes.tolist()):
                self.predictions.append({'image_id': sample['image_id'], 'category_id': reverse[label],
                                         'rbbox': box, 'score': score})

    def evaluate(self):
        predictions = self.predictions
        if self.distributed:
            comm.synchronize()
            predictions = list(itertools.chain.from_iterable(comm.gather(predictions, dst=0)))
            if not comm.is_main_process():
                return {}
        if self.output_dir:
            PathManager.mkdirs(self.output_dir)
            with PathManager.open(os.path.join(self.output_dir, 'rotated_instances_results.json'), 'w') as stream:
                json.dump(predictions, stream)
        names = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl']
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = copy.deepcopy(self.dataset)
            gt.createIndex()
            dt = COCO()
            dt.dataset = {'images': copy.deepcopy(self.dataset['images']),
                          'categories': copy.deepcopy(self.dataset['categories']), 'annotations': []}
            for index, prediction in enumerate(predictions):
                box = prediction['rbbox']
                dt.dataset['annotations'].append(dict(prediction, id=index + 1, iscrowd=0,
                    area=box[2] * box[3], bbox=[box[0] - box[2] / 2, box[1] - box[3] / 2, box[2], box[3]]))
            dt.createIndex()
        evaluator = RotatedCOCOeval(gt, dt, 'bbox')
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        return OrderedDict(rbbox={name: float(evaluator.stats[i] * 100) if evaluator.stats[i] >= 0 else float('nan')
                                  for i, name in enumerate(names)})
