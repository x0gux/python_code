# -*- coding: utf-8 -*-
"""
경량화 분류 모델 모듈
=====================
1단계 탐구 - '알고리즘 설계' 및 2단계 구현 담당.

Backbone: MobileNetV3-Small (ImageNet 사전학습)
  · EfficientNet-B0(5.3M) → MobileNetV3-Small(2.5M params) 로 경량화
  · 추론 속도 약 2배 향상, 정확도 소폭 감소
    (Top-1 ImageNet: 75.6% vs 77.7%)

전이학습 핵심 원리:
  사전학습된 백본의 일반 특징(에지·질감) 추출 능력은 보존하고,
  마지막 분류 Head 만 도메인(음식)에 맞게 교체·재학습한다.
"""

import torch.nn as nn
import torchvision

import config


class LightFoodClassifier(nn.Module):
    """경량화 음식 분류 모델.

    Head: Dropout → Linear(576→256) → Hardswish → Dropout → Linear(256→C)
    """

    def __init__(self, num_classes=101, dropout=config.DROPOUT):
        super().__init__()
        base = torchvision.models.mobilenet_v3_small(
            weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )
        in_features = base.classifier[0].in_features  # 576

        # 마지막 classifier 를 제거한 부분을 백본으로 사용(avgpool 포함)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.Hardswish(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        feat = self.backbone(x)   # (B, 576, 1, 1)
        return self.head(feat)    # (B, num_classes)


def count_params(model):
    """학습 가능한 파라미터 수를 센다."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
