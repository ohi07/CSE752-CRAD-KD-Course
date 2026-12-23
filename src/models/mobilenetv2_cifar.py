from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn


class InvertedResidual(nn.Module):
    """MobileNetV2 inverted residual bottleneck block."""

    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        self.stride = stride
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers: List[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(inp, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(oup),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2CIFAR(nn.Module):
    """CIFAR / Tiny-ImageNet adapted MobileNetV2 (~2.25M-2.37M params)."""

    def __init__(self, num_classes: int = 100, image_size: int = 32, width_mult: float = 1.0) -> None:
        super().__init__()
        input_channel = int(32 * width_mult)
        last_channel = int(1280 * max(1.0, width_mult))
        self.feature_dim = last_channel

        stem_stride = 1 if image_size <= 32 else 2
        s2_stride = 1 if image_size <= 32 else 2

        inverted_residual_setting = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, s2_stride],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        features: List[nn.Module] = [
            nn.Sequential(
                nn.Conv2d(3, input_channel, kernel_size=3, stride=stem_stride, padding=1, bias=False),
                nn.BatchNorm2d(input_channel),
                nn.ReLU6(inplace=True),
            )
        ]

        for t, c, n, s in inverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(input_channel, output_channel, stride, expand_ratio=t))
                input_channel = output_channel

        features.append(
            nn.Sequential(
                nn.Conv2d(input_channel, last_channel, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(last_channel),
                nn.ReLU6(inplace=True),
            )
        )
        self.features = nn.Sequential(*features)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(last_channel, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.features(x)
        feat = torch.flatten(self.avgpool(x), 1)
        logits = self.classifier(feat)
        if return_features:
            return feat, logits
        return logits

    def get_head_parameters(self) -> List[nn.Parameter]:
        """Return final bottleneck, 1x1 expansion conv, and linear classifier for head-only GCR."""
        head_layers = list(self.features[-2:].parameters()) + list(self.classifier.parameters())
        return head_layers


def mobilenetv2_cifar(num_classes: int = 100, image_size: int = 32) -> MobileNetV2CIFAR:
    return MobileNetV2CIFAR(num_classes=num_classes, image_size=image_size)
