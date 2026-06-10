# -*- coding: utf-8 -*-
"""
INT8 동적 양자화 모듈
=====================
2단계 구현 - 성능 최적화 / 1단계 탐구 - 현장 적용(엣지 배포) 근거.

CPU 추론 시 Linear 레이어를 INT8 로 동적 양자화하여
모델 크기 약 75% 감소, 추론 속도 1.5~2배 향상을 노린다.
(모바일·엣지 기기 온디바이스 배포를 고려한 경량화)
"""

import os

import torch
import torch.nn as nn

import config


def quantize_and_save(model):
    """모델을 INT8 동적 양자화 후 저장하고, 크기 비교를 출력한다.

    Returns:
        양자화된 모델 객체
    """
    print("\n⚙️  INT8 동적 양자화 적용 중...")

    model_cpu = model.cpu()  # 양자화는 CPU 에서만 지원
    quantized_model = torch.quantization.quantize_dynamic(
        model_cpu,
        {nn.Linear},          # Linear 레이어만 양자화
        dtype=torch.qint8,
    )
    torch.save(quantized_model.state_dict(), config.QUANTIZED_PATH)

    # 모델 크기 비교(원본 best 모델이 있을 때만)
    if os.path.exists(config.BEST_MODEL_PATH):
        original_mb = os.path.getsize(config.BEST_MODEL_PATH) / (1024 * 1024)
        quantized_mb = os.path.getsize(config.QUANTIZED_PATH) / (1024 * 1024)
        print(f"  원본 모델 크기:   {original_mb:.2f} MB")
        print(f"  양자화 모델 크기: {quantized_mb:.2f} MB")
        if original_mb > 0:
            ratio = (1 - quantized_mb / original_mb) * 100
            print(f"  압축률: {ratio:.1f}% 감소")

    return quantized_model
