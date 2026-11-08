import torch
from detectron2.modeling import META_ARCH_REGISTRY
from detectron2.structures import Boxes, Instances
from detectron2.structures.rotated_geometry import rotated_nms, rboxes_to_xyxy, resize_rboxes
from .vid_amtf import VIDAMTF, ModelPrediction
from .rotated_detection_head import RotatedDynamicHead
from .rotated_detection_loss import RotatedMatcherDynamicK, RotatedSetCriterion
from .util.box_ops import box_xyxy_to_cxcywh


@META_ARCH_REGISTRY.register()
class VIDAMTFOBB(VIDAMTF):
    rotated = True
    head_type = RotatedDynamicHead
    matcher_type = RotatedMatcherDynamicK
    criterion_type = RotatedSetCriterion
    nms = staticmethod(rotated_nms)

    def __init__(self, cfg):
        super().__init__(cfg)
        self.use_ensemble = False

    @torch.no_grad()
    def ddim_sample(self, batched_inputs, backbone_feats, images_whwh, images, **kwargs):
        if self.sampling_timesteps > 1 and len(batched_inputs) != 1:
            raise ValueError('Multi-step OBB sampling requires inference batch size 1.')
        return super().ddim_sample(batched_inputs, backbone_feats, images_whwh, images, **kwargs)

    def prepare_targets(self, targets):
        prepared, boxes, noises, times = super().prepare_targets(targets)
        for target, instances in zip(prepared, targets):
            target['rboxes'] = instances.gt_rboxes.to(self.device)
        return prepared, boxes, noises, times

    def model_predictions(self, backbone_feats, images_whwh, x, t, x_self_cond=None, clip_x_start=False):
        normalized = (x.clamp(-self.scale, self.scale) / self.scale + 1) / 2
        from .util.box_ops import box_cxcywh_to_xyxy
        proposals = box_cxcywh_to_xyxy(normalized) * images_whwh[:, None, :]
        classes, coordinates = self.head(backbone_feats, proposals, t, None)
        enclosing = rboxes_to_xyxy(coordinates[-1]) / images_whwh[:, None, :]
        start = (box_xyxy_to_cxcywh(enclosing) * 2 - 1) * self.scale
        start = start.clamp(-self.scale, self.scale)
        noise = self.predict_noise_from_start(x, t, start)
        return ModelPrediction(noise, start), classes, coordinates

    def set_prediction_boxes(self, result, boxes):
        result.pred_rboxes = boxes
        result.pred_boxes = Boxes(rboxes_to_xyxy(boxes))

    def inference(self, box_cls, box_pred, image_sizes):
        results = []
        for logits, boxes, image_size in zip(box_cls, box_pred, image_sizes):
            scores, top = logits.sigmoid().flatten().topk(self.num_proposals, sorted=False)
            labels = top % self.num_classes
            boxes = boxes[top // self.num_classes]
            if self.use_ensemble and self.sampling_timesteps > 1:
                return boxes, scores, labels
            if self.use_nms:
                keep = self.nms(boxes, scores, labels, 0.5)
                boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            result = Instances(image_size)
            self.set_prediction_boxes(result, boxes)
            result.scores, result.pred_classes = scores, labels
            results.append(result)
        return results

    @staticmethod
    def postprocess(result, height, width):
        sx, sy = width / result.image_size[1], height / result.image_size[0]
        boxes = resize_rboxes(result.pred_rboxes, sx, sy)
        valid = torch.isfinite(boxes).all(-1) & (boxes[:, 2:4] > 0).all(-1)
        result = result[valid]
        output = Instances((height, width), **result.get_fields())
        output.pred_rboxes = boxes[valid]
        output.pred_boxes = Boxes(rboxes_to_xyxy(boxes[valid]))
        return output
