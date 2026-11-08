import torch
import torch.nn.functional as F
from .detection_loss import SetCriterionDynamicK, HungarianMatcherDynamicK
from detectron2.structures.rotated_geometry import rotated_iou, wrap_angle


def angle_distance(a, b):

    return wrap_angle(a - b).abs() / 90.0


class RotatedMatcherDynamicK(HungarianMatcherDynamicK):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.angle_weight = cfg.MODEL.VID_AMTF.ANGLE_WEIGHT

    @torch.no_grad()
    def forward(self, outputs, targets):
        indices, matched = [], []
        for logits, boxes, target in zip(outputs['pred_logits'], outputs['pred_boxes'], targets):
            gt = target['rboxes']
            if len(gt) > len(boxes):
                raise ValueError('OBB training requires NUM_PROPOSALS >= the number of targets per image.')
            if not len(gt):
                indices.append((torch.zeros(len(boxes), dtype=torch.bool, device=boxes.device),
                                torch.empty(0, dtype=torch.long, device=boxes.device)))
                matched.append(torch.empty(0, dtype=torch.long, device=boxes.device))
                continue
            probability = logits.sigmoid()
            alpha, gamma = self.focal_loss_alpha, self.focal_loss_gamma
            negative = (1 - alpha) * probability ** gamma * -(1 - probability + 1e-8).log()
            positive = alpha * (1 - probability) ** gamma * -(probability + 1e-8).log()
            cost_class = (positive - negative)[:, target['labels']]
            norm = target['image_size_xyxy']
            cost_box = torch.cdist(boxes[:, :4] / norm, gt[:, :4] / norm, p=1)
            cost_angle = angle_distance(boxes[:, None, 4], gt[None, :, 4])
            iou = rotated_iou(boxes, gt)
            cost = self.cost_class * cost_class + self.cost_bbox * cost_box + self.cost_giou * (1 - iou) + self.angle_weight * cost_angle

            delta = boxes[:, None, :2] - gt[None, :, :2]
            radians = gt[:, 4] * (torch.pi / 180.0)
            dx = delta[..., 0] * radians.cos() + delta[..., 1] * radians.sin()
            dy = -delta[..., 0] * radians.sin() + delta[..., 1] * radians.cos()
            inside = (dx.abs() < gt[None, :, 2] / 2) & (dy.abs() < gt[None, :, 3] / 2)
            cost = cost + 100 * (~inside)
            index, ids = self.dynamic_k_matching(cost, iou, len(gt))
            indices.append(index)
            matched.append(ids)
        return indices, matched

    def dynamic_k_matching(self, cost, pair_wise_ious, num_gt):


        matrix = torch.zeros_like(cost, dtype=torch.bool)
        available = torch.ones(cost.shape[0], dtype=torch.bool, device=cost.device)
        for gt in cost.amin(0).argsort():
            query = cost[:, gt].masked_fill(~available, float('inf')).argmin()
            matrix[query, gt] = True
            available[query] = False
        k = min(self.ota_k, cost.shape[0])
        counts = pair_wise_ious.topk(k, dim=0).values.sum(0).int().clamp_min(1)
        for gt in range(num_gt):
            count = min(int(counts[gt]) - 1, int(available.sum()))
            if count > 0:
                queries = cost[:, gt].masked_fill(~available, float('inf')).topk(count, largest=False).indices
                matrix[queries, gt] = True
                available[queries] = False
        selected = matrix.any(1)
        gt_indices = matrix[selected].to(torch.int64).argmax(1)
        matched = cost.masked_fill(~matrix, float('inf')).argmin(0)
        return (selected, gt_indices), matched


class RotatedSetCriterion(SetCriterionDynamicK):
    def loss_boxes(self, outputs, targets, indices, num_boxes):
        predictions, truth, scales = [], [], []
        for boxes, target, (selected, ids) in zip(outputs['pred_boxes'], targets, indices):
            if len(ids):
                predictions.append(boxes[selected])
                truth.append(target['rboxes'][ids])
                scales.append(target['image_size_xyxy'].expand(len(ids), 4))
        if not predictions:
            zero = outputs['pred_boxes'].sum() * 0
            return {'loss_bbox': zero, 'loss_angle': zero, 'loss_riou': zero}
        pred, gt, scale = torch.cat(predictions), torch.cat(truth), torch.cat(scales)
        return {
            'loss_bbox': F.l1_loss(pred[:, :4] / scale, gt[:, :4] / scale, reduction='sum') / len(pred),
            'loss_angle': angle_distance(pred[:, 4], gt[:, 4]).mean(),
            'loss_riou': (1 - rotated_iou(pred, gt, aligned=True)).mean(),
        }
