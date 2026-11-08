from abc import ABCMeta, abstractmethod
from typing import Dict
import torch.nn as nn
from detectron2.layers import ShapeSpec
__all__ = ['Backbone']

class Backbone(nn.Module, metaclass=ABCMeta):


    def __init__(self):

        super().__init__()

    @abstractmethod
    def forward(self):

        pass

    @property
    def size_divisibility(self) -> int:

        return 0

    @property
    def padding_constraints(self) -> Dict[str, int]:

        return {}

    def output_shape(self):

        return {name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name]) for name in self._out_features}
