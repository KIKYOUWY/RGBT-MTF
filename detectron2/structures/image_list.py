from __future__ import division
from typing import Any, Dict, List, Optional, Tuple
import torch
from torch import device
from torch.nn import functional as F
from detectron2.layers.wrappers import move_device_like, shapes_to_tensor

class ImageList:


    def __init__(self, tensor: torch.Tensor, image_sizes: List[Tuple[int, int]]):

        self.tensor = tensor
        self.image_sizes = image_sizes

    def __len__(self) -> int:
        return len(self.image_sizes)

    def __getitem__(self, idx) -> torch.Tensor:

        size = self.image_sizes[idx]
        return self.tensor[idx, ..., :size[0], :size[1]]

    @torch.jit.unused
    def to(self, *args: Any, **kwargs: Any) -> 'ImageList':
        cast_tensor = self.tensor.to(*args, **kwargs)
        return ImageList(cast_tensor, self.image_sizes)

    @property
    def device(self) -> device:
        return self.tensor.device

    def pad_tensor_to_divisibility(tensor: torch.Tensor, size_divisibility: int=0, pad_value: float=0.0, padding_constraints: Optional[Dict[str, int]]=None) -> torch.Tensor:

        assert isinstance(tensor, torch.Tensor), type(tensor)
        assert tensor.dim() == 3, 'Tensor must be of shape (C, H, W)'
        _, h, w = tensor.shape
        if padding_constraints is not None:
            if 'size_divisibility' in padding_constraints:
                size_divisibility = padding_constraints['size_divisibility']
            square_size = padding_constraints.get('square_size', 0)
            if square_size > 0:
                max_size = [square_size, square_size]
            else:
                max_size = [h, w]
                if size_divisibility > 1:
                    stride = size_divisibility
                    max_size[0] = (max_size[0] + (stride - 1)) // stride * stride
                    max_size[1] = (max_size[1] + (stride - 1)) // stride * stride
        else:
            max_size = [h, w]
            if size_divisibility > 1:
                stride = size_divisibility
                max_size[0] = (max_size[0] + (stride - 1)) // stride * stride
                max_size[1] = (max_size[1] + (stride - 1)) // stride * stride
        pad_h = max_size[0] - h
        pad_w = max_size[1] - w
        padded_tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), value=pad_value)
        return padded_tensor

    @staticmethod
    def from_tensors(tensors: List[torch.Tensor], size_divisibility: int=0, pad_value: float=0.0, padding_constraints: Optional[Dict[str, int]]=None) -> 'ImageList':

        assert len(tensors) > 0
        assert isinstance(tensors, (tuple, list))
        for t in tensors:
            assert isinstance(t, torch.Tensor), type(t)
            assert t.shape[:-2] == tensors[0].shape[:-2], t.shape
        image_sizes = [(im.shape[-2], im.shape[-1]) for im in tensors]
        image_sizes_tensor = [shapes_to_tensor(x) for x in image_sizes]
        max_size = torch.stack(image_sizes_tensor).max(0).values
        if padding_constraints is not None:
            square_size = padding_constraints.get('square_size', 0)
            if square_size > 0:
                max_size[0] = max_size[1] = square_size
            if 'size_divisibility' in padding_constraints:
                size_divisibility = padding_constraints['size_divisibility']
        if size_divisibility > 1:
            stride = size_divisibility
            max_size = (max_size + (stride - 1)).div(stride, rounding_mode='floor') * stride
        if torch.jit.is_scripting():
            max_size: List[int] = max_size.to(dtype=torch.long).tolist()
        elif torch.jit.is_tracing():
            image_sizes = image_sizes_tensor
        if len(tensors) == 1:
            image_size = image_sizes[0]
            padding_size = [0, max_size[-1] - image_size[1], 0, max_size[-2] - image_size[0]]
            batched_imgs = F.pad(tensors[0], padding_size, value=pad_value).unsqueeze_(0)
        else:
            batch_shape = [len(tensors)] + list(tensors[0].shape[:-2]) + list(max_size)
            device = None if torch.jit.is_scripting() else 'cpu' if torch.jit.is_tracing() else None
            batched_imgs = tensors[0].new_full(batch_shape, pad_value, device=device)
            batched_imgs = move_device_like(batched_imgs, tensors[0])
            for i, img in enumerate(tensors):
                batched_imgs[i, ..., :img.shape[-2], :img.shape[-1]].copy_(img)
        return ImageList(batched_imgs.contiguous(), image_sizes)
