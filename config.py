# -*- coding: utf-8 -*-
"""
전역 설정 모듈
================
모든 하이퍼파라미터·경로·디바이스 설정을 한 곳에 모아
실험 재현성과 가독성을 확보한다.
(2단계 구현 - 하이퍼파라미터 튜닝 시 이 파일만 수정하면 됨)
"""

import torch

# ── 디바이스 ───────────────────────────────────────
# (버그 수정 포인트) device 는 다른 모듈보다 먼저 선언되어야 함
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── 데이터 파이프라인 ──────────────────────────────
DATA_DIR = "./food101_data"
SAMPLES_PER_CLASS_TRAIN = 50   # 빠른 데모용 서브샘플링
SAMPLES_PER_CLASS_VAL = 10
BATCH_SIZE = 32
NUM_WORKERS = 2
DUMMY_NUM_CLASSES = 30         # Food-101 다운로드 실패 시 fallback 클래스 수

# True  → 영양 테이블(nutrition.py)에 있는 음식만 학습(클래스 25개, 빠름)
#         · 모델 출력과 혈당 위험도 테이블이 1:1로 정렬됨
# False → Food-101 전체 101개 클래스 사용
# ※ 참고: torchvision Food-101 은 항상 전체(약 5GB)를 내려받은 뒤 필터링한다.
#         (다운로드 용량 자체는 줄지 않음 — Colab 권장)
USE_TABLE_CLASSES_ONLY = True

# ── 학습 하이퍼파라미터 ────────────────────────────
DROPOUT = 0.3
LABEL_SMOOTHING = 0.1          # 과적합 방지
WEIGHT_DECAY = 1e-4

# Stage 1: Head 만 학습 (백본 동결)
NUM_EPOCHS_S1 = 5
LR_S1 = 1e-3

# Stage 2: 전체 파인튜닝 (백본 해제)
NUM_EPOCHS_S2 = 10
LR_S2 = 1e-5

# ── 산출물 저장 경로 ───────────────────────────────
NUTRITION_JSON = "nutrition_table.json"
BEST_MODEL_PATH = "best_light_food_classifier.pth"
QUANTIZED_PATH = "quantized_food_classifier.pth"

# ── 데모용 이미지 URL (Wikipedia 비빔밥) ───────────
DEMO_URL = (
    "https://upload.wikimedia.org/wikipedia/"
    "commons/e/ee/Bibimbap_korean_dish.jpg"
)
