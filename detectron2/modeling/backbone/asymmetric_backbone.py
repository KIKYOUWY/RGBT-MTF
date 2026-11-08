from detectron2.layers import ShapeSpec
from detectron2.modeling.losses.mal import MAL
from .build import BACKBONE_REGISTRY
from .resnet import build_resnet_backbone
from .bsam import BSAM
from .fusion_decoder import FusionDecoder
from .fpm import FPM, LastLevelMaxPool

class AsymmetricFeatureExtractionBackbone(FPM):

    def __init__(self, bottom_up, bottom_up_e, **kwargs):
        super().__init__(bottom_up=bottom_up, **kwargs)
        self.bottom_up = bottom_up
        self.bottom_up_e = bottom_up_e
        self.fusion_decoder = FusionDecoder()
        self.fusion1 = BSAM(channels=64)
        self.fusion2 = BSAM(channels=256)
        self.fusion3 = BSAM(channels=512)
        self.fusion4 = BSAM(channels=1024)
        self.mal1 = MAL()
        self.mal2 = MAL()
        self.mal3 = MAL()
        self.mal4 = MAL()

    def forward(self, x, y):
        bottom_up_features = self.bottom_up(x)
        bottom_up_features_e = self.bottom_up_e(y)
        mal1 = self.mal1(bottom_up_features['stem'], bottom_up_features_e['stem'])
        bottom_up_features['stem'] = self.fusion1(bottom_up_features['stem'], bottom_up_features_e['stem'])
        mal2 = self.mal2(bottom_up_features['res2'], bottom_up_features_e['res2'])
        bottom_up_features['res2'] = self.fusion2(bottom_up_features['res2'], bottom_up_features_e['res2'])
        mal3 = self.mal3(bottom_up_features['res3'], bottom_up_features_e['res3'])
        bottom_up_features['res3'] = self.fusion3(bottom_up_features['res3'], bottom_up_features_e['res3'])
        mal4 = self.mal4(bottom_up_features['res4'], bottom_up_features_e['res4'])
        bottom_up_features['res4'] = self.fusion4(bottom_up_features['res4'], bottom_up_features_e['res4'])
        loss_mal = mal1 + mal2 + mal3 + mal4
        fusion_result = self.fusion_decoder(bottom_up_features['stem']) if self.training else None
        return (super().forward(bottom_up_features), loss_mal, fusion_result)

@BACKBONE_REGISTRY.register()
def build_resnet_fpm_backbone(cfg, input_shape: ShapeSpec):

    bottom_up = build_resnet_backbone(cfg, input_shape)
    rgb_out_features = ['stem', 'res2', 'res3', 'res4']
    orig_out = cfg.MODEL.RESNETS.OUT_FEATURES
    cfg.defrost()
    cfg.MODEL.RESNETS.OUT_FEATURES = rgb_out_features
    cfg.freeze()
    bottom_up_e = build_resnet_backbone(cfg, input_shape)
    cfg.defrost()
    cfg.MODEL.RESNETS.OUT_FEATURES = orig_out
    cfg.freeze()
    in_features = cfg.MODEL.FPM.IN_FEATURES
    out_channels = cfg.MODEL.FPM.OUT_CHANNELS
    backbone = AsymmetricFeatureExtractionBackbone(bottom_up=bottom_up, bottom_up_e=bottom_up_e, in_features=in_features, out_channels=out_channels, norm=cfg.MODEL.FPM.NORM, top_block=LastLevelMaxPool(), fuse_type=cfg.MODEL.FPM.FUSE_TYPE)
    return backbone
