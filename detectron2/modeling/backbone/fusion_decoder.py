import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):

    def __init__(self, num_channels, size1, size2):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1)
        self.ln1 = nn.LayerNorm([num_channels, size1, size2])
        self.ln2 = nn.LayerNorm([num_channels, size1, size2])

    def forward(self, x):
        identity = x
        out_1 = self.conv1(x)
        out_1 = self.ln1(out_1)
        out_1 = F.relu(out_1)
        out_2 = self.conv2(out_1)
        out_2 = self.ln2(out_2)
        out_2 = F.relu(out_2)
        out = out_2 + identity
        return out

class Upsample(nn.Module):

    def __init__(self, input_feat, out_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(input_feat, input_feat, kernel_size=3, stride=1, padding=1, groups=input_feat, bias=False), nn.Conv2d(input_feat, out_feat * 4, 1, 1, 0, bias=False), nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)

class FusionDecoder(nn.Module):

    def __init__(self):
        super(FusionDecoder, self).__init__()
        self.res1 = ResidualBlock(64, 128, 160)
        self.up1 = Upsample(64, 32)
        self.res2 = ResidualBlock(32, 256, 320)
        self.up2 = Upsample(32, 16)
        self.conv_last = nn.Conv2d(in_channels=16, out_channels=3, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, stem):
        if stem.shape[-2:] != (128, 160):
            raise ValueError('The original decoder requires a 128x160 stem (512x640 padded input). Its original spatial LayerNorm parameters are preserved.')
        x = self.res1(stem)
        x = self.up1(x)
        x = self.res2(x)
        x = self.up2(x)
        return self.conv_last(x)
