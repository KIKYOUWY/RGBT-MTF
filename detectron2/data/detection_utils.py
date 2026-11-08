import numpy as np
import torch
from PIL import Image
from detectron2.structures import Boxes, BoxMode, Instances
from detectron2.utils.file_io import PathManager
from . import transforms as T
_EXIF_ORIENT = 274
_M_RGB2YUV = [[0.299, 0.587, 0.114], [-0.14713, -0.28886, 0.436], [0.615, -0.51499, -0.10001]]

class SizeMismatchError(ValueError):
    pass

def convert_PIL_to_numpy(image, format):

    if format is not None:
        conversion_format = format
        if format in ['BGR', 'YUV-BT.601']:
            conversion_format = 'RGB'
        image = image.convert(conversion_format)
    image = np.asarray(image)
    if format == 'L':
        image = np.expand_dims(image, -1)
    elif format == 'BGR':
        image = image[:, :, ::-1]
    elif format == 'YUV-BT.601':
        image = image / 255.0
        image = np.dot(image, np.array(_M_RGB2YUV).T)
    return image

def _apply_exif_orientation(image):

    if not hasattr(image, 'getexif'):
        return image
    try:
        exif = image.getexif()
    except Exception:
        exif = None
    if exif is None:
        return image
    orientation = exif.get(_EXIF_ORIENT)
    method = {2: Image.FLIP_LEFT_RIGHT, 3: Image.ROTATE_180, 4: Image.FLIP_TOP_BOTTOM, 5: Image.TRANSPOSE, 6: Image.ROTATE_270, 7: Image.TRANSVERSE, 8: Image.ROTATE_90}.get(orientation)
    if method is not None:
        return image.transpose(method)
    return image

def read_image(file_name, format=None):

    with PathManager.open(file_name, 'rb') as f:
        image = Image.open(f)
        image = _apply_exif_orientation(image)
        return convert_PIL_to_numpy(image, format)

def check_image_size(dataset_dict, image):

    if 'width' in dataset_dict or 'height' in dataset_dict:
        image_wh = (image.shape[1], image.shape[0])
        expected_wh = (dataset_dict['width'], dataset_dict['height'])
        if not image_wh == expected_wh:
            raise SizeMismatchError('Mismatched image shape{}, got {}, expect {}.'.format(' for image ' + dataset_dict['file_name'] if 'file_name' in dataset_dict else '', image_wh, expected_wh) + ' Please check the width/height in your annotation.')
    if 'width' not in dataset_dict:
        dataset_dict['width'] = image.shape[1]
    if 'height' not in dataset_dict:
        dataset_dict['height'] = image.shape[0]

def transform_instance_annotations(annotation, transforms, image_size):
    if isinstance(transforms, (tuple, list)):
        transforms = T.TransformList(transforms)
    bbox = BoxMode.convert(annotation['bbox'], annotation['bbox_mode'], BoxMode.XYXY_ABS)
    bbox = transforms.apply_box(np.array([bbox]))[0].clip(min=0)
    annotation['bbox'] = np.minimum(bbox, list(image_size + image_size)[::-1])
    annotation['bbox_mode'] = BoxMode.XYXY_ABS
    return annotation

def annotations_to_instances(annos, image_size):
    boxes = np.stack([BoxMode.convert(a['bbox'], a['bbox_mode'], BoxMode.XYXY_ABS) for a in annos]) if annos else np.zeros((0, 4))
    target = Instances(image_size)
    target.gt_boxes = Boxes(boxes)
    target.gt_classes = torch.tensor([int(a['category_id']) for a in annos], dtype=torch.int64)
    return target

def filter_empty_instances(instances, box_threshold=1e-05):
    return instances[instances.gt_boxes.nonempty(threshold=box_threshold)]
