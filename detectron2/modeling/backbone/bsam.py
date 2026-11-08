import torch
import torch.nn as nn
from torchvision.ops import deform_conv2d

class CrossGuidedOffsetPredictor(nn.Module):


    def __init__(self, channels, K=9):
        super().__init__()
        self.K = K
        self.offset_conv = nn.Sequential(nn.Conv2d(channels * 2, channels * 2, kernel_size=3, padding=1, groups=channels * 2, bias=False), nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(channels, 2 * K, kernel_size=1, bias=True))
        self.mask_conv = nn.Sequential(nn.Conv2d(channels * 2, channels * 2, kernel_size=3, padding=1, groups=channels * 2, bias=False), nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(channels, K, kernel_size=1, bias=True))
        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.offset_conv[-1].weight, 0)
        nn.init.constant_(self.offset_conv[-1].bias, 0)
        nn.init.constant_(self.mask_conv[-1].weight, 0)
        nn.init.constant_(self.mask_conv[-1].bias, 0)

    def forward(self, f_main, f_guide):
        x = torch.cat([f_main, f_guide], dim=1)
        offset = self.offset_conv(x)
        mask = torch.sigmoid(self.mask_conv(x))
        return (offset, mask)

class DeformableAlignLayer(nn.Module):


    def __init__(self, channels, K=9):
        super().__init__()
        self.kernel_size = int(K ** 0.5)
        self.padding = self.kernel_size // 2
        self.weight = nn.Parameter(torch.empty(channels, 1, self.kernel_size, self.kernel_size))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.kaiming_uniform_(self.weight, a=1)
        self.channels = channels

    def forward(self, f_main, offset, mask):
        w = self.weight.expand(self.channels, 1, self.kernel_size, self.kernel_size)
        return deform_conv2d(f_main, offset, w, bias=self.bias, stride=1, padding=self.padding, mask=mask)

class IRPrimaryResidualFusion(nn.Module):


    def __init__(self, channels):
        super().__init__()
        self.delta_conv = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        self.gate_conv = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)
        nn.init.constant_(self.gate_conv.bias, -2.0)

    def forward(self, ir_aligned, rgb_aligned):
        cat = torch.cat([ir_aligned, rgb_aligned], dim=1)
        delta = self.delta_conv(cat)
        alpha = torch.sigmoid(self.gate_conv(cat))
        return ir_aligned + alpha * delta

class BSAM(nn.Module):


    def __init__(self, channels):
        super().__init__()
        K = 9
        self.offset_pred_ir = CrossGuidedOffsetPredictor(channels, K)
        self.offset_pred_rgb = CrossGuidedOffsetPredictor(channels, K)
        self.align_ir = DeformableAlignLayer(channels, K)
        self.align_rgb = DeformableAlignLayer(channels, K)
        self.fusion = IRPrimaryResidualFusion(channels)

    def forward(self, f_ir, f_rgb):
        offset_ir, mask_ir = self.offset_pred_ir(f_ir, f_rgb)
        offset_rgb, mask_rgb = self.offset_pred_rgb(f_rgb, f_ir)
        ir_aligned = self.align_ir(f_ir, offset_ir, mask_ir)
        rgb_aligned = self.align_rgb(f_rgb, offset_rgb, mask_rgb)
        return self.fusion(ir_aligned, rgb_aligned)
