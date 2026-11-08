import contextlib
import copy
import io
import itertools
import json
import os
from collections import OrderedDict
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from detectron2.data import MetadataCatalog
from detectron2.structures import BoxMode
from detectron2.utils import comm
from detectron2.utils.file_io import PathManager
from .evaluator import DatasetEvaluator

def instances_to_coco_json(instances, image_id):
    boxes = BoxMode.convert(instances.pred_boxes.tensor.numpy(), BoxMode.XYXY_ABS, BoxMode.XYWH_ABS).tolist()
    return [{'image_id': image_id, 'category_id': int(label), 'bbox': box, 'score': float(score)} for box, label, score in zip(boxes, instances.pred_classes.tolist(), instances.scores.tolist())]

class COCOEvaluator(DatasetEvaluator):

    def __init__(self, dataset_name, distributed=True, output_dir=None, *, use_fast_impl=False):
        if use_fast_impl:
            raise ValueError('This framework uses standard pycocotools evaluation.')
        self._distributed = distributed
        self._output_dir = output_dir
        self._metadata = MetadataCatalog.get(dataset_name)
        with contextlib.redirect_stdout(io.StringIO()):
            self._coco_api = COCO(PathManager.get_local_path(self._metadata.json_file))
        self._predictions = []

    def reset(self):
        self._predictions = []

    def process(self, inputs, outputs):
        for sample, output in zip(inputs, outputs):
            instances = output['instances'].to(torch.device('cpu'))
            self._predictions.append({'image_id': sample['image_id'], 'instances': instances_to_coco_json(instances, sample['image_id'])})

    def evaluate(self):
        predictions = self._predictions
        if self._distributed:
            comm.synchronize()
            predictions = list(itertools.chain.from_iterable(comm.gather(predictions, dst=0)))
            if not comm.is_main_process():
                return {}
        if not predictions:
            return {}
        predictions = copy.deepcopy(predictions)
        results = list(itertools.chain.from_iterable((p['instances'] for p in predictions)))
        reverse_ids = {v: k for k, v in self._metadata.thing_dataset_id_to_contiguous_id.items()}
        for result in results:
            result['category_id'] = reverse_ids[result['category_id']]
        if self._output_dir:
            PathManager.mkdirs(self._output_dir)
            with PathManager.open(os.path.join(self._output_dir, 'instances_predictions.pth'), 'wb') as stream:
                torch.save(predictions, stream)
            with PathManager.open(os.path.join(self._output_dir, 'coco_instances_results.json'), 'w') as stream:
                json.dump(results, stream)
        metrics = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl']
        if not results:
            return OrderedDict(bbox={name: float('nan') for name in metrics})
        evaluator = COCOeval(self._coco_api, self._coco_api.loadRes(results), 'bbox')
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        values = {key: float(evaluator.stats[i] * 100) if evaluator.stats[i] >= 0 else float('nan') for i, key in enumerate(metrics)}
        if len(self._metadata.thing_classes) > 1:
            precision = evaluator.eval['precision']
            for i, name in enumerate(self._metadata.thing_classes):
                valid = precision[:, :, i, 0, -1]
                valid = valid[valid > -1]
                values['AP-' + name] = float(valid.mean() * 100) if valid.size else float('nan')
        return OrderedDict(bbox=values)
