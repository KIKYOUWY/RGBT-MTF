from detectron2.layers import ShapeSpec
from detectron2.utils.registry import Registry
from .backbone import Backbone
BACKBONE_REGISTRY = Registry('BACKBONE')
BACKBONE_REGISTRY.__doc__ = '\nRegistry for backbones, which extract feature maps from images\n\nThe registered object must be a callable that accepts two arguments:\n\n1. A :class:`detectron2.config.CfgNode`\n2. A :class:`detectron2.layers.ShapeSpec`, which contains the input shape specification.\n\nRegistered object must return instance of :class:`Backbone`.\n'

def build_backbone(cfg, input_shape=None):

    if input_shape is None:
        input_shape = ShapeSpec(channels=len(cfg.MODEL.PIXEL_MEAN))
    backbone_name = cfg.MODEL.BACKBONE.NAME
    backbone = BACKBONE_REGISTRY.get(backbone_name)(cfg, input_shape)
    assert isinstance(backbone, Backbone)
    return backbone
