from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ShuffleNetV2CIFAR(nn.Module):
    """CIFAR / Tiny-ImageNet adapted ShuffleNetV2 1.0x (~1.3M-1.4M params)."""

    def __init__(self, num_classes: int = 100, image_size: int = 32) -> None:
        super().__init__()
        net = tv_models.shufflenet_v2_x1_0(weights=None, num_classes=num_classes)
        stem_stride = 1 if image_size <= 32 else 2

        net.conv1 = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=stem_stride, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        net.maxpool = nn.Identity()

        self.net = net
        self.feature_dim = net.fc.in_features

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.net.conv1(x)
        x = self.net.maxpool(x)
        x = self.net.stage2(x)
        x = self.net.stage3(x)
        x = self.net.stage4(x)
        x = self.net.conv5(x)
        feat = x.mean([2, 3])
        logits = self.net.fc(feat)
        if return_features:
            return feat, logits
        return logits

    def get_head_parameters(self) -> List[nn.Parameter]:
        """Return stage4, conv5, and classifier parameters for head-only GCR."""
        return (
            list(self.net.stage4.parameters())
            + list(self.net.conv5.parameters())
            + list(self.net.fc.parameters())
        )


def shufflenetv2_cifar(num_classes: int = 100, image_size: int = 32) -> ShuffleNetV2CIFAR:
    return ShuffleNetV2CIFAR(num_classes=num_classes, image_size=image_size)
