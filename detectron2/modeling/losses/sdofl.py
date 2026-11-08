import torch
from torch import nn

def build_gaussian_soft_box_mask(boxes_xyxy, height, width, device, sigma_scale=0.35):
    if boxes_xyxy.numel() == 0:
        return torch.zeros((1, height, width), device=device)
    boxes = boxes_xyxy.to(device).float()
    ys = torch.arange(height, device=device, dtype=torch.float32).view(1, height, 1)
    xs = torch.arange(width, device=device, dtype=torch.float32).view(1, 1, width)
    x1, y1, x2, y2 = boxes.unbind(dim=1)
    cx = ((x1 + x2) * 0.5).view(-1, 1, 1)
    cy = ((y1 + y2) * 0.5).view(-1, 1, 1)
    sigma_x = ((x2 - x1).clamp(min=1.0) * sigma_scale).view(-1, 1, 1)
    sigma_y = ((y2 - y1).clamp(min=1.0) * sigma_scale).view(-1, 1, 1)
    gaussian = torch.exp(-0.5 * (((xs - cx) / sigma_x) ** 2 + ((ys - cy) / sigma_y) ** 2))
    return gaussian.max(dim=0, keepdim=True).values.clamp(0.0, 1.0)

class SDOFL(nn.Module):


    def forward(self, fusion, infrared, visible, targets):
        if fusion is None:
            return infrared.new_tensor(0.0)
        image_h, image_w = infrared.shape[-2:]
        mask = torch.stack([build_gaussian_soft_box_mask(target['boxes_xyxy'], image_h, image_w, infrared.device) for target in targets], dim=0)
        ir_weight = mask
        rgb_weight = 1.0 - mask
        eps = 1e-06
        ir_diff = torch.abs(fusion - infrared)
        rgb_diff = torch.abs(fusion - visible)
        L1loss_IR = (ir_diff * ir_weight).sum() / (ir_weight.sum() * ir_diff.shape[1] + eps)
        L1loss_v = (rgb_diff * rgb_weight).sum() / (rgb_weight.sum() * rgb_diff.shape[1] + eps)
        return L1loss_IR + L1loss_v
