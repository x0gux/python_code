# -*- coding: utf-8 -*-
"""
데이터 파이프라인 모듈
======================
2단계 구현 - '데이터 수집 및 정제' 담당.
  · Food-101 실제 음식 사진 데이터셋 자동 다운로드(약 5GB)
  · 전처리(Resize/Crop/정규화) 및 데이터 증강(Augmentation)
  · 클래스당 N장 서브샘플링(빠른 데모)
  · 다운로드 실패 시 더미 데이터로 graceful fallback
"""

import torch
import torchvision.transforms as transforms
from torchvision.datasets import Food101
from torch.utils.data import DataLoader, Dataset, TensorDataset

import config
from nutrition import NUTRITION_TABLE

# ImageNet 사전학습 통계값 (전이학습 시 동일하게 정규화)
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]

# ── 학습용 전처리(데이터 증강 포함) ────────────────
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=_MEAN, std=_STD),
])

# ── 검증/추론용 전처리(증강 없음) ──────────────────
val_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=_MEAN, std=_STD),
])

# 단일 이미지 추론 파이프라인(검증 전처리와 동일)
preprocess = val_transforms


class _RemappedSubset(Dataset):
    """원본 데이터셋의 일부 인덱스만 사용하고 라벨을 0..N-1 로 재매핑한다.

    클래스를 솎아내면(예: 101→25) 원본 라벨이 듬성듬성해지므로,
    모델이 쓸 수 있게 연속된 새 인덱스로 변환한다.
    """

    def __init__(self, dataset, indices, label_map):
        self.dataset = dataset
        self.indices = indices
        self.label_map = label_map  # 원본 라벨 → 새 라벨

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image, old_label = self.dataset[self.indices[i]]
        return image, self.label_map[old_label]


def _select_indices(labels, keep_old_labels, n_per_class):
    """라벨 배열만 보고(이미지 디코드 X) 클래스별 n_per_class 개 인덱스를 추린다.

    기존엔 dataset 을 순회하며 transform 까지 돌려 매우 느렸으나,
    Food-101 의 내부 라벨 리스트(_labels)만 읽어 빠르게 처리한다.
    """
    counts = {c: 0 for c in keep_old_labels}
    indices = []
    for idx, lab in enumerate(labels):
        if lab in counts and counts[lab] < n_per_class:
            indices.append(idx)
            counts[lab] += 1
        if all(v >= n_per_class for v in counts.values()):
            break
    return indices


def load_datasets():
    """Food-101 데이터셋을 로드한다.

    config.USE_TABLE_CLASSES_ONLY 가 True 면 영양 테이블에 있는
    클래스(25개)만 추려 라벨을 0..N-1 로 재매핑한다.

    Returns:
        dict 형태의 데이터 번들:
          train_dataset, val_dataset, num_classes,
          classes(영문 클래스명 리스트 or None), using_real_data(bool)
    """
    print("📦 Food-101 데이터셋 다운로드 중 (최초 1회, 약 5GB)...")
    try:
        full_train = Food101(root=config.DATA_DIR, split="train",
                             transform=train_transforms, download=True)
        full_val = Food101(root=config.DATA_DIR, split="test",
                           transform=val_transforms, download=True)

        all_classes = full_train.classes  # 101개 영문 클래스 이름

        # ── 사용할 클래스 결정 ──
        if config.USE_TABLE_CLASSES_ONLY:
            selected = [c for c in all_classes if c in NUTRITION_TABLE]
            print(f"   영양 테이블 기준 {len(selected)}개 클래스만 사용")
        else:
            selected = list(all_classes)

        # 원본 라벨 → 새 라벨(0..N-1) 매핑
        name_to_old = {name: i for i, name in enumerate(all_classes)}
        old_to_new = {name_to_old[name]: new_i
                      for new_i, name in enumerate(selected)}
        keep_old = set(old_to_new)

        train_idx = _select_indices(
            full_train._labels, keep_old, config.SAMPLES_PER_CLASS_TRAIN)
        val_idx = _select_indices(
            full_val._labels, keep_old, config.SAMPLES_PER_CLASS_VAL)

        train_dataset = _RemappedSubset(full_train, train_idx, old_to_new)
        val_dataset = _RemappedSubset(full_val, val_idx, old_to_new)

        print(f"✅ 훈련 샘플: {len(train_dataset)}장 | "
              f"검증 샘플: {len(val_dataset)}장")

        return {
            "train_dataset": train_dataset,
            "val_dataset": val_dataset,
            "num_classes": len(selected),
            "classes": selected,          # 새 인덱스 순서의 클래스명
            "using_real_data": True,
        }

    except Exception as e:
        print(f"⚠️  Food-101 다운로드 실패: {e}")
        print("   → 더미 데이터로 대체하여 계속 진행합니다.")

        num_classes = config.DUMMY_NUM_CLASSES
        dummy_x = torch.randn(200, 3, 224, 224)
        dummy_y = torch.randint(0, num_classes, (200,))

        return {
            "train_dataset": TensorDataset(dummy_x[:160], dummy_y[:160]),
            "val_dataset": TensorDataset(dummy_x[160:], dummy_y[160:]),
            "num_classes": num_classes,
            "classes": None,
            "using_real_data": False,
        }


def make_loaders(train_dataset, val_dataset):
    """DataLoader 한 쌍을 생성한다."""
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE,
        shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True)
    return train_loader, val_loader
