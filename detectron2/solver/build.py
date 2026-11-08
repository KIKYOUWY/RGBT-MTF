import copy
import itertools
from enum import Enum
from typing import Callable, Iterable, Optional, Type, Union
import torch
from fvcore.common.param_scheduler import MultiStepParamScheduler
from detectron2.config import CfgNode
from .lr_scheduler import LRMultiplier, WarmupParamScheduler
_GradientClipperInput = Union[torch.Tensor, Iterable[torch.Tensor]]
_GradientClipper = Callable[[_GradientClipperInput], None]

class GradientClipType(Enum):
    VALUE = 'value'
    NORM = 'norm'

def _create_gradient_clipper(cfg: CfgNode) -> _GradientClipper:

    cfg = copy.deepcopy(cfg)

    def clip_grad_norm(p: _GradientClipperInput):
        torch.nn.utils.clip_grad_norm_(p, cfg.CLIP_VALUE, cfg.NORM_TYPE)

    def clip_grad_value(p: _GradientClipperInput):
        torch.nn.utils.clip_grad_value_(p, cfg.CLIP_VALUE)
    _GRADIENT_CLIP_TYPE_TO_CLIPPER = {GradientClipType.VALUE: clip_grad_value, GradientClipType.NORM: clip_grad_norm}
    return _GRADIENT_CLIP_TYPE_TO_CLIPPER[GradientClipType(cfg.CLIP_TYPE)]

def _generate_optimizer_class_with_gradient_clipping(optimizer: Type[torch.optim.Optimizer], *, per_param_clipper: Optional[_GradientClipper]=None, global_clipper: Optional[_GradientClipper]=None) -> Type[torch.optim.Optimizer]:

    assert per_param_clipper is None or global_clipper is None, 'Not allowed to use both per-parameter clipping and global clipping'

    def optimizer_wgc_step(self, closure=None):
        if per_param_clipper is not None:
            for group in self.param_groups:
                for p in group['params']:
                    per_param_clipper(p)
        else:
            all_params = itertools.chain(*[g['params'] for g in self.param_groups])
            global_clipper(all_params)
        super(type(self), self).step(closure)
    OptimizerWithGradientClip = type(optimizer.__name__ + 'WithGradientClip', (optimizer,), {'step': optimizer_wgc_step})
    return OptimizerWithGradientClip

def maybe_add_gradient_clipping(cfg: CfgNode, optimizer: Type[torch.optim.Optimizer]) -> Type[torch.optim.Optimizer]:

    if not cfg.SOLVER.CLIP_GRADIENTS.ENABLED:
        return optimizer
    if isinstance(optimizer, torch.optim.Optimizer):
        optimizer_type = type(optimizer)
    else:
        assert issubclass(optimizer, torch.optim.Optimizer), optimizer
        optimizer_type = optimizer
    grad_clipper = _create_gradient_clipper(cfg.SOLVER.CLIP_GRADIENTS)
    OptimizerWithGradientClip = _generate_optimizer_class_with_gradient_clipping(optimizer_type, per_param_clipper=grad_clipper)
    if isinstance(optimizer, torch.optim.Optimizer):
        optimizer.__class__ = OptimizerWithGradientClip
        return optimizer
    else:
        return OptimizerWithGradientClip

def build_lr_scheduler(cfg, optimizer):

    if cfg.SOLVER.LR_SCHEDULER_NAME != 'WarmupMultiStepLR':
        raise ValueError('The paper configuration uses WarmupMultiStepLR.')
    steps = [s for s in cfg.SOLVER.STEPS if s <= cfg.SOLVER.MAX_ITER]
    sched = MultiStepParamScheduler(values=[cfg.SOLVER.GAMMA ** k for k in range(len(steps) + 1)], milestones=steps, num_updates=cfg.SOLVER.MAX_ITER)
    sched = WarmupParamScheduler(sched, cfg.SOLVER.WARMUP_FACTOR, min(cfg.SOLVER.WARMUP_ITERS / cfg.SOLVER.MAX_ITER, 1.0), cfg.SOLVER.WARMUP_METHOD, cfg.SOLVER.RESCALE_INTERVAL)
    return LRMultiplier(optimizer, multiplier=sched, max_iter=cfg.SOLVER.MAX_ITER)
