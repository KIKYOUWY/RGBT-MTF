import numpy as np
import sys
from typing import Tuple
import torch
from fvcore.transforms.transform import NoOpTransform
from PIL import Image
from .transform import ResizeTransform

class ResizeShortestEdge:


    @torch.jit.unused
    def __init__(self, short_edge_length, max_size=sys.maxsize, sample_style='range', interp=Image.BILINEAR, fixed_seed=None):

        assert sample_style in ['range', 'choice'], sample_style
        self.is_range = sample_style == 'range'
        if isinstance(short_edge_length, int):
            short_edge_length = (short_edge_length, short_edge_length)
        if self.is_range:
            assert len(short_edge_length) == 2, f"short_edge_length must be two values using 'range' sample style. Got {short_edge_length}!"
        if fixed_seed is not None:
            np.random.seed(fixed_seed)
        self.fixed_seed = fixed_seed
        self.short_edge_length = short_edge_length
        self.max_size = max_size
        self.interp = interp

    @torch.jit.unused
    def get_transform(self, image):
        if self.fixed_seed is not None and (not hasattr(self, '_fixed_seed_set')):
            np.random.seed(self.fixed_seed)
            self._fixed_seed_set = True
        h, w = image.shape[:2]
        if self.is_range:
            size = np.random.randint(self.short_edge_length[0], self.short_edge_length[1] + 1)
        else:
            size = np.random.choice(self.short_edge_length)
        if size == 0:
            return NoOpTransform()
        newh, neww = ResizeShortestEdge.get_output_shape(h, w, size, self.max_size)
        return ResizeTransform(h, w, newh, neww, self.interp)

    @staticmethod
    def get_output_shape(oldh: int, oldw: int, short_edge_length: int, max_size: int) -> Tuple[int, int]:

        h, w = (oldh, oldw)
        size = short_edge_length * 1.0
        scale = size / min(h, w)
        if h < w:
            newh, neww = (size, scale * w)
        else:
            newh, neww = (scale * h, size)
        if max(newh, neww) > max_size:
            scale = max_size * 1.0 / max(newh, neww)
            newh = newh * scale
            neww = neww * scale
        neww = int(neww + 0.5)
        newh = int(newh + 0.5)
        return (newh, neww)
