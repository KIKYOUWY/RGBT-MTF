import math
import torch
from .diffusion_detection_head import DynamicHead, RCNNHead
from detectron2.structures.rotated_geometry import canonicalize_rboxes, rboxes_to_xyxy, xyxy_to_rboxes


class RotatedRCNNHead(RCNNHead):
    box_dim = 5

    def pooling_boxes(self, boxes):
        return rboxes_to_xyxy(boxes)

    def apply_deltas(self, deltas, boxes):
        boxes = boxes.to(deltas.dtype)
        cx, cy, w, h, angle = boxes.unbind(-1)
        w, h = w.clamp_min(1e-4), h.clamp_min(1e-4)
        wx, wy, ww, wh = self.bbox_weights
        dx, dy = deltas[:, 0] / wx * w, deltas[:, 1] / wy * h
        radians = angle * (math.pi / 180.0)
        pred_x = cx + dx * radians.cos() - dy * radians.sin()
        pred_y = cy + dx * radians.sin() + dy * radians.cos()
        pred_w = (deltas[:, 2] / ww).clamp(max=self.scale_clamp).exp() * w
        pred_h = (deltas[:, 3] / wh).clamp(max=self.scale_clamp).exp() * h
        pred_angle = angle + deltas[:, 4].tanh() * 90.0
        return canonicalize_rboxes(torch.stack((pred_x, pred_y, pred_w, pred_h, pred_angle), -1))


class RotatedDynamicHead(DynamicHead):
    rcnn_head_type = RotatedRCNNHead

    def _reset_parameters(self):
        super()._reset_parameters()


        for head in self.head_series:
            torch.nn.init.xavier_uniform_(head.bboxes_delta.weight)
            torch.nn.init.zeros_(head.bboxes_delta.bias)

    def forward(self, features, init_bboxes, t, init_features):
        if init_bboxes.shape[-1] == 4:
            init_bboxes = xyxy_to_rboxes(init_bboxes)
        return super().forward(features, init_bboxes, t, init_features)
