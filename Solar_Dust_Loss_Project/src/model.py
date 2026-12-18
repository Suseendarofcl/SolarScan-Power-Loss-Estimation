"""Models: a from-scratch baseline CNN and pretrained lightweight backbones.

All models share the same head:
    image -> CNN features -> global average pool --+
                                                    +--> concat -> MLP -> power loss
    irradiance -> small MLP (1 -> 16) -------------+
"""
import torch
import torch.nn as nn
from torchvision import models


def _conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SoilingRegressor(nn.Module):
    def __init__(self, arch="efficientnet_b0", pretrained=True, use_irradiance=True, dropout=0.3):
        super().__init__()
        self.arch = arch
        self.use_irradiance = use_irradiance

        if arch == "baseline":
            self.features = nn.Sequential(_conv_block(3, 32), _conv_block(32, 64),
                                          _conv_block(64, 128), _conv_block(128, 256))
            feat_dim = 256
        elif arch == "efficientnet_b0":
            w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.features = models.efficientnet_b0(weights=w).features
            feat_dim = 1280
        elif arch == "mobilenet_v3":
            w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
            self.features = models.mobilenet_v3_large(weights=w).features
            feat_dim = 960
        else:
            raise ValueError(f"Unknown arch '{arch}'")

        self.pool = nn.AdaptiveAvgPool2d(1)
        irr_dim = 16 if use_irradiance else 0
        if use_irradiance:
            self.irr_mlp = nn.Sequential(nn.Linear(1, 16), nn.ReLU())
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(feat_dim + irr_dim, 128), nn.ReLU(),
            nn.Dropout(dropout / 2), nn.Linear(128, 1),
        )

    @property
    def gradcam_layer(self):
        """Last convolutional stage - used for Grad-CAM heatmaps."""
        return self.features[-1]

    def forward(self, x, irr=None):
        f = self.pool(self.features(x)).flatten(1)
        if self.use_irradiance:
            if irr is None:  # unknown irradiance -> training mean (0 after standardising)
                irr = torch.zeros(x.size(0), 1, device=x.device)
            f = torch.cat([f, self.irr_mlp(irr)], dim=1)
        return self.head(f)  # predicted loss as a fraction (0-1)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
