# -*- coding: utf-8 -*-
"""
혈당 위험도 예측 모듈
=====================
분류 모델의 출력(음식 라벨) → 혈당 스파이크 위험도로 변환한다.
이미지(텐서/파일/URL) 입력을 모두 지원하는 추론 인터페이스.

위험도 공식(R):
    R = 0.5 × GL
      + 0.3 × (당류 / 50  × 100)
      + 0.2 × (탄수화물 / 130 × 100)

  · GL(혈당부하지수)에 가장 큰 가중치를 두고,
    당류·탄수화물 비중을 보조 지표로 합산한다.
  · R ≥ 60 → 고위험 / 30 ≤ R < 60 → 중위험 / R < 30 → 저위험
"""

import io
import urllib.request

import torch
from PIL import Image

from nutrition import NUTRITION_TABLE, DEFAULT_NUTRITION


def compute_risk_score(nutrition):
    """영양 정보 dict → 혈당 위험 점수(float)."""
    return (
        0.5 * nutrition["GL"]
        + 0.3 * (nutrition["sugar"] / 50) * 100
        + 0.2 * (nutrition["carb"] / 130) * 100
    )


def risk_level(score):
    """위험 점수 → 위험 등급 라벨."""
    if score >= 60:
        return "🔴 고위험"
    if score >= 30:
        return "🟡 중위험"
    return "🟢 저위험"


def predict_glucose_risk(image_tensor, model, device, idx_to_name,
                         nutrition_table=NUTRITION_TABLE):
    """음식 이미지 텐서 → 혈당 위험도 결과 dict 반환."""
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor.to(device))
        probs = torch.softmax(logits, dim=1)[0]
        cls_idx = probs.argmax().item()
        cls_name = idx_to_name.get(cls_idx, f"unknown_{cls_idx}")
        confidence = probs[cls_idx].item()

    nutrition = nutrition_table.get(cls_name, DEFAULT_NUTRITION)
    score = compute_risk_score(nutrition)

    return {
        "food": cls_name,
        "confidence": round(confidence, 4),
        "risk_score": round(score, 1),
        "level": risk_level(score),
        "nutrition": nutrition,
    }


def predict_from_file(image_path, model, device, idx_to_name, preprocess):
    """파일 경로에서 이미지를 로드하여 예측."""
    try:
        image = Image.open(image_path).convert("RGB")
        tensor = preprocess(image).unsqueeze(0)  # (1, 3, 224, 224)
        return predict_glucose_risk(tensor, model, device, idx_to_name)
    except FileNotFoundError:
        print(f"⚠️  이미지 파일 없음: {image_path}")
        return None
    except Exception as e:
        print(f"⚠️  이미지 처리 오류: {e}")
        return None


def predict_from_url(url, model, device, idx_to_name, preprocess):
    """URL 에서 이미지를 다운로드하여 예측."""
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            image = Image.open(io.BytesIO(resp.read())).convert("RGB")
        tensor = preprocess(image).unsqueeze(0)
        return predict_glucose_risk(tensor, model, device, idx_to_name)
    except Exception as e:
        print(f"⚠️  URL 이미지 로드 실패: {e}")
        return None
