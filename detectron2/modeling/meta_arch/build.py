import torch
from detectron2.utils.logger import _log_api_usage
from detectron2.utils.registry import Registry
META_ARCH_REGISTRY = Registry('META_ARCH')
META_ARCH_REGISTRY.__doc__ = '\nRegistry for meta-architectures, i.e. the whole model.\n\nThe registered object will be called with `obj(cfg)`\nand expected to return a `nn.Module` object.\n'

def build_model(cfg):

    meta_arch = cfg.MODEL.META_ARCHITECTURE
    model = META_ARCH_REGISTRY.get(meta_arch)(cfg)
    model.to(torch.device(cfg.MODEL.DEVICE))
    _log_api_usage('modeling.meta_arch.' + meta_arch)
    return model
