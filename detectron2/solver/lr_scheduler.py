import logging
from typing import List
import torch
from fvcore.common.param_scheduler import CompositeParamScheduler, ConstantParamScheduler, LinearParamScheduler, ParamScheduler
try:
    from torch.optim.lr_scheduler import LRScheduler
except ImportError:
    from torch.optim.lr_scheduler import _LRScheduler as LRScheduler
logger = logging.getLogger(__name__)

class WarmupParamScheduler(CompositeParamScheduler):


    def __init__(self, scheduler: ParamScheduler, warmup_factor: float, warmup_length: float, warmup_method: str='linear', rescale_interval: bool=False):

        end_value = scheduler(0.0) if rescale_interval else scheduler(warmup_length)
        start_value = warmup_factor * scheduler(0.0)
        if warmup_method == 'constant':
            warmup = ConstantParamScheduler(start_value)
        elif warmup_method == 'linear':
            warmup = LinearParamScheduler(start_value, end_value)
        else:
            raise ValueError('Unknown warmup method: {}'.format(warmup_method))
        super().__init__([warmup, scheduler], interval_scaling=['rescaled', 'rescaled' if rescale_interval else 'fixed'], lengths=[warmup_length, 1 - warmup_length])

class LRMultiplier(LRScheduler):


    def __init__(self, optimizer: torch.optim.Optimizer, multiplier: ParamScheduler, max_iter: int, last_iter: int=-1):

        if not isinstance(multiplier, ParamScheduler):
            raise ValueError(f'_LRMultiplier(multiplier=) must be an instance of fvcore ParamScheduler. Got {multiplier} instead.')
        self._multiplier = multiplier
        self._max_iter = max_iter
        super().__init__(optimizer, last_epoch=last_iter)

    def state_dict(self):
        return {'base_lrs': self.base_lrs, 'last_epoch': self.last_epoch}

    def get_lr(self) -> List[float]:
        multiplier = self._multiplier(self.last_epoch / self._max_iter)
        return [base_lr * multiplier for base_lr in self.base_lrs]
'\nContent below is no longer needed!\n'
