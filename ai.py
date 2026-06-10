# -*- coding: utf-8 -*-
"""
==================================================================
 음식 사진 기반 '혈당 스파이크(Blood Sugar Spike)' 위험 알림 시스템
 [유형B] 딥러닝 기반 전이 학습 — 팀별 프로젝트
==================================================================

────────────────────────────────────────────────────────────────
[1단계] 탐구 주제 및 이론적 배경
────────────────────────────────────────────────────────────────
■ 주제 선정 이유 / 기대 효과
  - 페인 포인트: 당뇨·전당뇨 인구가 매 끼니 음식의 혈당 영향을 일일이
    계산하기 어렵다. 사진 한 장으로 식후 혈당 급상승 위험을 즉시
    알려주면 식습관 관리와 합병증 예방에 기여할 수 있다.
  - 기대 효과: 음식 인식(분류) → 영양 도메인 지식(GI/GL) 결합으로
    '먹기 전 의사결정'을 돕는 헬스케어 보조 서비스.

■ 가) 알고리즘 설계 (구조적 특징 / 핵심 수식·원리)
  - 모델: MobileNetV3-Small 백본의 전이학습(Transfer Learning).
    · 사전학습된 합성곱 백본의 일반 특징 추출 능력은 보존하고,
      분류 Head 만 음식 도메인에 맞게 재학습한다.
  - 2-Stage 파인튜닝:
      Stage 1) 백본 동결 → Head 학습(빠른 적응)
      Stage 2) 백본 해제 → 전체 미세조정(낮은 LR 로 안정적 수렴)
  - 핵심 수식:
      · CrossEntropy(+Label Smoothing) 로 분류 학습
      · 혈당 위험 점수 R = 0.5·GL + 0.3·(당류/50·100) + 0.2·(탄수화물/130·100)
  - 경량화: EfficientNet-B0 → MobileNetV3-Small(파라미터 약 1/2),
    INT8 동적 양자화로 추론 속도·모델 크기 추가 최적화.

■ 나) 현장 적용 제안
  - 모바일 온디바이스 추론(양자화 모델)으로 오프라인·저지연 동작.
  - 영양 테이블(nutrition.py)을 지역·식단별로 확장 → 도메인 커버리지 확대.
  - 의료 면책·전문가 검수 등 헬스케어 서비스화 시 신뢰성 고려.

────────────────────────────────────────────────────────────────
[2단계] 알고리즘 설계 및 프로그램 구현
────────────────────────────────────────────────────────────────
가독성을 위해 책임별로 모듈을 분리했다(본 파일은 오케스트레이션 담당).

  config.py         전역 설정·하이퍼파라미터·경로
  nutrition.py      혈당 위험도 영양 도메인 지식(테이블·매핑)
  data_pipeline.py  Food-101 수집/정제/증강/서브샘플링/Loader
  model.py          MobileNetV3-Small 전이학습 모델
  train.py          2-Stage 파인튜닝(공통 epoch 루프)
  risk.py           음식 → 혈당 위험도 추론(텐서/파일/URL)
  quantize.py       INT8 동적 양자화(성능 최적화)
  ai.py             ← (현재 파일) 전체 파이프라인 실행

실행:  python ai.py
"""

import torch

import config
import nutrition
import data_pipeline as dp
import risk
import quantize
from model import LightFoodClassifier, count_params
from train import finetune


def run_demo(model, idx_to_name, data, device):
    """[2단계] 실제 음식 이미지 예측 데모."""
    print("\n" + "=" * 55)
    print("  📸 실제 음식 이미지 예측 데모")
    print("=" * 55)

    result = risk.predict_from_url(
        config.DEMO_URL, model, device, idx_to_name, dp.preprocess)

    if result:
        print(f"\n  음식:     {result['food']}")
        print(f"  신뢰도:   {result['confidence'] * 100:.1f}%")
        print(f"  위험도:   {result['level']} (점수: {result['risk_score']})")
        print(f"  영양정보: {result['nutrition']}")
        return

    # URL 접근 불가 시 Food-101 검증셋 이미지로 대체
    print("  URL 접근 불가 → Food-101 검증 이미지로 대체 테스트")
    if data["using_real_data"]:
        sample_img, sample_label = data["val_dataset"][0]
        # 검증셋 이미지는 이미 val_transforms 가 적용된 텐서 상태
        tensor = (sample_img if isinstance(sample_img, torch.Tensor)
                  else dp.preprocess(sample_img)).unsqueeze(0)
        result = risk.predict_glucose_risk(
            tensor, model, device, idx_to_name)
        print(f"\n  음식:       {result['food']}")
        print(f"  실제 클래스: {data['classes'][sample_label]}")
        print(f"  신뢰도:     {result['confidence'] * 100:.1f}%")
        print(f"  위험도:     {result['level']} (점수: {result['risk_score']})")


def launch_upload_widget(model, idx_to_name, device):
    """[2단계] Colab 업로드 위젯(대화형 예측). 비 Colab 환경에선 자동 skip."""
    try:
        import io
        import ipywidgets as widgets
        from IPython.display import display
        from PIL import Image

        uploader = widgets.FileUpload(
            accept=".jpg,.jpeg,.png", multiple=False)

        def on_upload(change):
            if not uploader.value:
                return
            fname = list(uploader.value.keys())[0]
            content = uploader.value[fname]["content"]
            try:
                img = Image.open(io.BytesIO(content)).convert("RGB")
                tensor = dp.preprocess(img).unsqueeze(0)
                result = risk.predict_glucose_risk(
                    tensor, model, device, idx_to_name)
                print(f"\n📸 업로드 이미지: {fname}")
                print(f"  음식:     {result['food']}")
                print(f"  신뢰도:   {result['confidence'] * 100:.1f}%")
                print(f"  위험도:   {result['level']} (점수: {result['risk_score']})")
                print(f"  영양정보: {result['nutrition']}")
            except Exception as e:
                print(f"오류: {e}")

        print("\n📤 음식 사진을 업로드하여 혈당 위험도를 확인하세요:")
        display(uploader)
        uploader.observe(on_upload, names="value")
    except ImportError:
        print("\n(ipywidgets 미설치 — Colab 외 환경에서는 "
              "risk.predict_from_file() 사용)")


def main():
    print(f"✅ 사용 디바이스: {config.device}")

    # ── 1. 데이터 파이프라인 ───────────────────────
    data = dp.load_datasets()
    train_loader, val_loader = dp.make_loaders(
        data["train_dataset"], data["val_dataset"])

    # ── 2. 도메인 지식(영양 테이블) 준비 ───────────
    idx_to_name = nutrition.build_idx_to_name(data["classes"])
    nutrition.save_nutrition_table(config.NUTRITION_JSON)

    # ── 3. 모델 구성 ───────────────────────────────
    model = LightFoodClassifier(
        num_classes=data["num_classes"]).to(config.device)
    print(f"\n🔢 모델 파라미터 수: {count_params(model):,} "
          f"(MobileNetV3-Small 기반)")
    print("   ※ 기존 EfficientNet-B0 대비 약 50% 감소")

    # ── 4. 2-Stage 전이학습(파인튜닝) ──────────────
    finetune(model, train_loader, val_loader, config.device)

    # ── 5. INT8 동적 양자화(성능 최적화) ───────────
    #     주의: 양자화는 모델을 CPU 로 이동시키므로, 이후 추론은
    #     모델이 실제 올라간 디바이스를 사용한다(GPU/CPU 불일치 방지).
    quantize.quantize_and_save(model)
    infer_device = next(model.parameters()).device

    # ── 6. 추론 데모 & 대화형 위젯 ─────────────────
    run_demo(model, idx_to_name, data, infer_device)
    launch_upload_widget(model, idx_to_name, infer_device)

    print("\n✅ 모든 과정 완료!")
    print(f"   저장된 모델: {config.BEST_MODEL_PATH} / {config.QUANTIZED_PATH}")


if __name__ == "__main__":
    main()
