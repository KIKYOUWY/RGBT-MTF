import copy
import os
from pathlib import Path
import numpy as np
import torch
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.structures import Boxes, Instances
from detectron2.structures.rotated_geometry import canonicalize_rboxes, resize_rboxes, rboxes_to_xyxy
from detectron2.data.datasets.coco import load_coco_json

def add_paired_data_config(cfg):
    cfg.DATASETS.ROOT = os.environ.get('VID_AMTF_DATASET_ROOT', 'datasets/DroneVehicle')
    for key in ('TRAIN_JSON', 'TRAIN_IR', 'TRAIN_RGB', 'TEST_JSON', 'TEST_IR', 'TEST_RGB'):
        setattr(cfg.DATASETS, key, '')

def _load_pair(json_file, ir_root, rgb_root, name, box_type="hbb"):
    records = load_coco_json(json_file, ir_root, name, box_type=box_type)
    for record in records:
        relative = Path(record['file_name']).relative_to(ir_root)
        record['visible_file_name'] = str(Path(rgb_root) / relative)
        if not Path(record['visible_file_name']).is_file():
            raise FileNotFoundError(record['visible_file_name'])
    return records

def register_paired_datasets(cfg):
    root = Path(cfg.DATASETS.ROOT).expanduser().resolve()
    for split, names in (('TRAIN', cfg.DATASETS.TRAIN), ('TEST', cfg.DATASETS.TEST)):
        paths = [str(root / getattr(cfg.DATASETS, f'{split}_{suffix}')) for suffix in ('JSON', 'IR', 'RGB')]
        for name in names:
            if name in DatasetCatalog.list():
                raise ValueError(f'Dataset {name!r} was already registered.')
            DatasetCatalog.register(name, lambda p=paths, n=name, b=cfg.MODEL.VID_AMTF.BOX_TYPE: _load_pair(*p, n, b))
            MetadataCatalog.get(name).set(json_file=paths[0], image_root=paths[1], visible_root=paths[2], evaluator_type='coco')

class PairedDatasetMapper:

    def __init__(self, cfg, is_train):
        self.is_train = is_train
        self.box_type = cfg.MODEL.VID_AMTF.BOX_TYPE
        sizes = cfg.INPUT.MIN_SIZE_TRAIN if is_train else (cfg.INPUT.MIN_SIZE_TEST,)
        max_size = cfg.INPUT.MAX_SIZE_TRAIN if is_train else cfg.INPUT.MAX_SIZE_TEST
        self.resize = T.ResizeShortestEdge(sizes, max_size, 'choice', fixed_seed=42)

    def __call__(self, record):
        record = copy.deepcopy(record)
        infrared = utils.read_image(record['file_name'], format='RGB')
        visible = utils.read_image(record['visible_file_name'], format='RGB')
        utils.check_image_size(record, infrared)
        if infrared.shape != visible.shape:
            raise ValueError(f"Paired RGB/IR sizes differ for {record['file_name']}")
        original_h, original_w = infrared.shape[:2]
        transform = self.resize.get_transform(infrared)
        infrared = transform.apply_image(infrared)
        visible = transform.apply_image(visible)
        for key, image in (('image', infrared), ('visible_image', visible)):
            record[key] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        annotations = record.pop('annotations', [])
        if self.is_train:
            annotations = [a for a in annotations if not a.get('iscrowd', 0)]
            if self.box_type == 'obb':
                boxes = torch.as_tensor([a['bbox'] for a in annotations], dtype=torch.float32).reshape(-1, 5)
                boxes = canonicalize_rboxes(boxes)
                boxes = resize_rboxes(boxes, infrared.shape[1] / original_w, infrared.shape[0] / original_h)
                instances = Instances(infrared.shape[:2])
                instances.gt_rboxes = boxes
                instances.gt_boxes = Boxes(rboxes_to_xyxy(boxes))
                instances.gt_classes = torch.tensor([a['category_id'] for a in annotations], dtype=torch.int64)
                record['instances'] = instances[(boxes[:, 2:4] > 1e-5).all(-1)]
            else:
                annotations = [utils.transform_instance_annotations(a, transform, infrared.shape[:2]) for a in annotations]
                record['instances'] = utils.filter_empty_instances(utils.annotations_to_instances(annotations, infrared.shape[:2]))
        return record
