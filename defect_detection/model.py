"""Frozen ImageNet ResNet18 feature extractor + small decoders that learn to reconstruct its features.

Trained on good images only, the decoders reconstruct normal features well and defective regions
badly; the per-location reconstruction error is the anomaly map.
"""
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class FrozenResNet18Features(nn.Module):
    """Returns (layer2, layer3) features. Always in eval mode: BatchNorm keeps ImageNet statistics,
    and no parameter is trainable."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1, self.layer2, self.layer3 = backbone.layer1, backbone.layer2, backbone.layer3
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f2 = self.layer2(self.layer1(self.stem(x)))
        return f2, self.layer3(f2)


class BottleneckDecoder(nn.Module):
    """1x1 compress -> 3x3 -> 1x1 restore. Halving the channels stops the decoder from learning a
    near-identity map, which would reconstruct defects as well as normal regions."""

    def __init__(self, channels: int):
        super().__init__()
        mid = channels // 2
        self.net = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeatureReconstructor(nn.Module):
    """One decoder per feature level (layer2: 128 channels, layer3: 256)."""

    def __init__(self):
        super().__init__()
        self.decoder_l2 = BottleneckDecoder(128)
        self.decoder_l3 = BottleneckDecoder(256)

    def forward(self, f2: torch.Tensor, f3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.decoder_l2(f2), self.decoder_l3(f3)
