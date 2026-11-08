import math
import random
from collections import namedtuple
import torch
import torch.nn.functional as F
from torch import nn
from detectron2.layers import batched_nms
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, detector_postprocess
from detectron2.structures import Boxes, ImageList, Instances
from .detection_loss import SetCriterionDynamicK, HungarianMatcherDynamicK
from .diffusion_detection_head import DynamicHead
from detectron2.modeling.losses.sdofl import SDOFL
from .util.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
__all__ = ['VIDAMTF']
ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

def extract(a, t, x_shape):

    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *(1,) * (len(x_shape) - 1))

def cosine_beta_schedule(timesteps, s=0.008):

    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos((x / timesteps + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return torch.clip(betas, 0, 0.999)

@META_ARCH_REGISTRY.register()
class VIDAMTF(nn.Module):


    def __init__(self, cfg):
        super().__init__()
        self.device = torch.device(cfg.MODEL.DEVICE)
        self.sdofl = SDOFL()
        self.in_features = cfg.MODEL.VID_AMTF.IN_FEATURES
        self.num_classes = cfg.MODEL.VID_AMTF.NUM_CLASSES
        self.num_proposals = cfg.MODEL.VID_AMTF.NUM_PROPOSALS
        self.hidden_dim = cfg.MODEL.VID_AMTF.HIDDEN_DIM
        self.num_heads = cfg.MODEL.VID_AMTF.NUM_HEADS
        self.backbone = build_backbone(cfg)
        self.size_divisibility = self.backbone.size_divisibility
        timesteps = 1000
        sampling_timesteps = cfg.MODEL.VID_AMTF.SAMPLE_STEP
        self.objective = 'pred_x0'
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.sampling_timesteps = default(sampling_timesteps, timesteps)
        assert self.sampling_timesteps <= timesteps
        self.is_ddim_sampling = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta = 1.0
        self.self_condition = False
        self.scale = cfg.MODEL.VID_AMTF.SNR_SCALE
        self.box_renewal = True
        self.use_ensemble = True
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1.0 - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod - 1))
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2', (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))
        head_type = getattr(type(self), "head_type", DynamicHead)
        self.head = head_type(cfg=cfg, roi_input_shape=self.backbone.output_shape())
        class_weight = cfg.MODEL.VID_AMTF.CLASS_WEIGHT
        giou_weight = cfg.MODEL.VID_AMTF.GIOU_WEIGHT
        l1_weight = cfg.MODEL.VID_AMTF.L1_WEIGHT
        self.deep_supervision = cfg.MODEL.VID_AMTF.DEEP_SUPERVISION
        self.use_nms = cfg.MODEL.VID_AMTF.USE_NMS
        matcher_type = getattr(type(self), "matcher_type", HungarianMatcherDynamicK)
        matcher = matcher_type(cfg=cfg, cost_class=class_weight, cost_bbox=l1_weight, cost_giou=giou_weight)
        weight_dict = {'loss_ce': class_weight, 'loss_bbox': l1_weight, 'loss_giou': giou_weight}
        if getattr(type(self), 'rotated', False):
            weight_dict['loss_riou'] = weight_dict.pop('loss_giou')
            weight_dict['loss_angle'] = cfg.MODEL.VID_AMTF.ANGLE_WEIGHT
        if self.deep_supervision:
            aux_weight_dict = {}
            for i in range(self.num_heads - 1):
                aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
            weight_dict.update(aux_weight_dict)
        losses = ['labels', 'boxes']
        criterion_type = getattr(type(self), "criterion_type", SetCriterionDynamicK)
        self.criterion = criterion_type(cfg=cfg, num_classes=self.num_classes, matcher=matcher, weight_dict=weight_dict, losses=losses)
        pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).to(self.device).view(3, 1, 1)
        pixel_std = torch.Tensor(cfg.MODEL.PIXEL_STD).to(self.device).view(3, 1, 1)
        self.normalizer = lambda x: (x - pixel_mean) / pixel_std
        self.to(self.device)

    def predict_noise_from_start(self, x_t, t, x0):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def model_predictions(self, backbone_feats, images_whwh, x, t, x_self_cond=None, clip_x_start=False):
        x_boxes = torch.clamp(x, min=-1 * self.scale, max=self.scale)
        x_boxes = (x_boxes / self.scale + 1) / 2
        x_boxes = box_cxcywh_to_xyxy(x_boxes)
        x_boxes = x_boxes * images_whwh[:, None, :]
        outputs_class, outputs_coord = self.head(backbone_feats, x_boxes, t, None)
        x_start = outputs_coord[-1]
        x_start = x_start / images_whwh[:, None, :]
        x_start = box_xyxy_to_cxcywh(x_start)
        x_start = (x_start * 2 - 1.0) * self.scale
        x_start = torch.clamp(x_start, min=-1 * self.scale, max=self.scale)
        pred_noise = self.predict_noise_from_start(x, t, x_start)
        return (ModelPrediction(pred_noise, x_start), outputs_class, outputs_coord)

    @torch.no_grad()
    def ddim_sample(self, batched_inputs, backbone_feats, images_whwh, images, clip_denoised=True, do_postprocess=True):
        batch = images_whwh.shape[0]
        shape = (batch, self.num_proposals, 4)
        total_timesteps, sampling_timesteps, eta, objective = (self.num_timesteps, self.sampling_timesteps, self.ddim_sampling_eta, self.objective)
        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))
        img = torch.randn(shape, device=self.device)
        ensemble_score, ensemble_label, ensemble_coord = ([], [], [])
        x_start = None
        for time, time_next in time_pairs:
            time_cond = torch.full((batch,), time, device=self.device, dtype=torch.long)
            self_cond = x_start if self.self_condition else None
            preds, outputs_class, outputs_coord = self.model_predictions(backbone_feats, images_whwh, img, time_cond, self_cond, clip_x_start=clip_denoised)
            pred_noise, x_start = (preds.pred_noise, preds.pred_x_start)
            if self.box_renewal:
                score_per_image, box_per_image = (outputs_class[-1][0], outputs_coord[-1][0])
                threshold = 0.5
                score_per_image = torch.sigmoid(score_per_image)
                value, _ = torch.max(score_per_image, -1, keepdim=False)
                keep_idx = value > threshold
                num_remain = torch.sum(keep_idx)
                pred_noise = pred_noise[:, keep_idx, :]
                x_start = x_start[:, keep_idx, :]
                img = img[:, keep_idx, :]
            if time_next < 0:
                img = x_start
                continue
            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()
            noise = torch.randn_like(img)
            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise
            if self.box_renewal:
                img = torch.cat((img, torch.randn(1, self.num_proposals - num_remain, 4, device=img.device)), dim=1)
            if self.use_ensemble and self.sampling_timesteps > 1:
                box_pred_per_image, scores_per_image, labels_per_image = self.inference(outputs_class[-1], outputs_coord[-1], images.image_sizes)
                ensemble_score.append(scores_per_image)
                ensemble_label.append(labels_per_image)
                ensemble_coord.append(box_pred_per_image)
        if self.use_ensemble and self.sampling_timesteps > 1:
            box_pred_per_image = torch.cat(ensemble_coord, dim=0)
            scores_per_image = torch.cat(ensemble_score, dim=0)
            labels_per_image = torch.cat(ensemble_label, dim=0)
            if self.use_nms:
                keep = self.nms(box_pred_per_image, scores_per_image, labels_per_image, 0.5)
                box_pred_per_image = box_pred_per_image[keep]
                scores_per_image = scores_per_image[keep]
                labels_per_image = labels_per_image[keep]
            result = Instances(images.image_sizes[0])
            self.set_prediction_boxes(result, box_pred_per_image)
            result.scores = scores_per_image
            result.pred_classes = labels_per_image
            results = [result]
        else:
            output = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}
            box_cls = output['pred_logits']
            box_pred = output['pred_boxes']
            results = self.inference(box_cls, box_pred, images.image_sizes)
        if do_postprocess:
            processed_results = []
            for results_per_image, input_per_image, image_size in zip(results, batched_inputs, images.image_sizes):
                height = input_per_image.get('height', image_size[0])
                width = input_per_image.get('width', image_size[1])
                r = self.postprocess(results_per_image, height, width)
                processed_results.append({'instances': r})
            return processed_results

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def forward(self, batched_inputs, do_postprocess=True):

        images, images_whwh = self.preprocess_image(batched_inputs)
        if any(('visible_image' not in sample for sample in batched_inputs)):
            raise ValueError('Each IR sample must include its paired visible_image tensor.')
        visible_tensors = []
        for sample in batched_inputs:
            visible = sample['visible_image'].to(self.device)
            if visible.shape != sample['image'].shape:
                raise ValueError('Paired RGB/IR tensors must have identical shapes.')
            visible_tensors.append(self.normalizer(visible))
        visible_image = ImageList.from_tensors(visible_tensors, self.size_divisibility).tensor
        src, loss_mal, fusion = self.backbone(images.tensor, visible_image)
        features = list()
        for f in self.in_features:
            feature = src[f]
            features.append(feature)
        if not self.training:
            results = self.ddim_sample(batched_inputs, features, images_whwh, images)
            return results
        if self.training:
            gt_instances = [x['instances'].to(self.device) for x in batched_inputs]
            targets, x_boxes, noises, t = self.prepare_targets(gt_instances)
            t = t.squeeze(-1)
            x_boxes = x_boxes * images_whwh[:, None, :]
            outputs_class, outputs_coord = self.head(features, x_boxes, t, None)
            output = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}
            if self.deep_supervision:
                output['aux_outputs'] = [{'pred_logits': a, 'pred_boxes': b} for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]
            loss_sdofl = self.sdofl(fusion, images.tensor, visible_image, targets)
            loss_dict = self.criterion(output, targets)
            for key in loss_dict:
                loss_dict[key] = loss_dict[key]
            loss_dict['loss_mal'] = loss_mal
            loss_dict['loss_sdofl'] = loss_sdofl
            weight_dict = self.criterion.weight_dict
            for k in loss_dict.keys():
                if k in weight_dict:
                    loss_dict[k] *= weight_dict[k]
            return loss_dict

    def prepare_diffusion_concat(self, gt_boxes):

        t = torch.randint(0, self.num_timesteps, (1,), device=self.device).long()
        noise = torch.randn(self.num_proposals, 4, device=self.device)
        num_gt = gt_boxes.shape[0]
        if not num_gt:
            gt_boxes = torch.as_tensor([[0.5, 0.5, 1.0, 1.0]], dtype=torch.float, device=self.device)
            num_gt = 1
        if num_gt < self.num_proposals:
            box_placeholder = torch.randn(self.num_proposals - num_gt, 4, device=self.device) / 6.0 + 0.5
            box_placeholder[:, 2:] = torch.clip(box_placeholder[:, 2:], min=0.0001)
            x_start = torch.cat((gt_boxes, box_placeholder), dim=0)
        elif num_gt > self.num_proposals:
            select_mask = [True] * self.num_proposals + [False] * (num_gt - self.num_proposals)
            random.shuffle(select_mask)
            x_start = gt_boxes[select_mask]
        else:
            x_start = gt_boxes
        x_start = (x_start * 2.0 - 1.0) * self.scale
        x = self.q_sample(x_start=x_start, t=t, noise=noise)
        x = torch.clamp(x, min=-1 * self.scale, max=self.scale)
        x = (x / self.scale + 1) / 2.0
        diff_boxes = box_cxcywh_to_xyxy(x)
        return (diff_boxes, noise, t)

    def prepare_targets(self, targets):
        new_targets = []
        diffused_boxes = []
        noises = []
        ts = []
        for targets_per_image in targets:
            target = {}
            h, w = targets_per_image.image_size
            image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=self.device)
            gt_classes = targets_per_image.gt_classes
            gt_boxes = targets_per_image.gt_boxes.tensor / image_size_xyxy
            gt_boxes = box_xyxy_to_cxcywh(gt_boxes)
            d_boxes, d_noise, d_t = self.prepare_diffusion_concat(gt_boxes)
            diffused_boxes.append(d_boxes)
            noises.append(d_noise)
            ts.append(d_t)
            target['labels'] = gt_classes.to(self.device)
            target['boxes'] = gt_boxes.to(self.device)
            target['boxes_xyxy'] = targets_per_image.gt_boxes.tensor.to(self.device)
            target['image_size_xyxy'] = image_size_xyxy.to(self.device)
            image_size_xyxy_tgt = image_size_xyxy.unsqueeze(0).repeat(len(gt_boxes), 1)
            target['image_size_xyxy_tgt'] = image_size_xyxy_tgt.to(self.device)
            target['area'] = targets_per_image.gt_boxes.area().to(self.device)
            new_targets.append(target)
        return (new_targets, torch.stack(diffused_boxes), torch.stack(noises), torch.stack(ts))

    nms = staticmethod(batched_nms)
    postprocess = staticmethod(detector_postprocess)

    def set_prediction_boxes(self, result, boxes):
        result.pred_boxes = Boxes(boxes)

    def inference(self, box_cls, box_pred, image_sizes):

        assert len(box_cls) == len(image_sizes)
        results = []
        scores = torch.sigmoid(box_cls)
        labels = torch.arange(self.num_classes, device=self.device).unsqueeze(0).repeat(self.num_proposals, 1).flatten(0, 1)
        for i, (scores_per_image, box_pred_per_image, image_size) in enumerate(zip(scores, box_pred, image_sizes)):
            result = Instances(image_size)
            scores_per_image, topk_indices = scores_per_image.flatten(0, 1).topk(self.num_proposals, sorted=False)
            labels_per_image = labels[topk_indices]
            box_pred_per_image = box_pred_per_image.view(-1, 1, 4).repeat(1, self.num_classes, 1).view(-1, 4)
            box_pred_per_image = box_pred_per_image[topk_indices]
            if self.use_ensemble and self.sampling_timesteps > 1:
                return (box_pred_per_image, scores_per_image, labels_per_image)
            if self.use_nms:
                keep = self.nms(box_pred_per_image, scores_per_image, labels_per_image, 0.5)
                box_pred_per_image = box_pred_per_image[keep]
                scores_per_image = scores_per_image[keep]
                labels_per_image = labels_per_image[keep]
            self.set_prediction_boxes(result, box_pred_per_image)
            result.scores = scores_per_image
            result.pred_classes = labels_per_image
            results.append(result)
        return results

    def preprocess_image(self, batched_inputs):

        images = [self.normalizer(x['image'].to(self.device)) for x in batched_inputs]
        images = ImageList.from_tensors(images, self.size_divisibility)
        images_whwh = list()
        for bi in batched_inputs:
            h, w = bi['image'].shape[-2:]
            images_whwh.append(torch.tensor([w, h, w, h], dtype=torch.float32, device=self.device))
        images_whwh = torch.stack(images_whwh)
        return (images, images_whwh)
