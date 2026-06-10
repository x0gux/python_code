# -*- coding: utf-8 -*-
"""
학습(파인튜닝) 모듈
===================
2단계 구현 - 2-Stage 전이학습 전략.

  · Stage 1: 백본 동결 → Head 만 학습(빠르게 분류기 적응)
  · Stage 2: 백본 해제 → 전체 미세조정(low LR 로 안정적 수렴)

공통 학습 루프(run_epoch)를 분리해 Train/Val·Stage 간
코드 중복을 제거하고 Mixed Precision(AMP)을 지원한다.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

import config


def freeze_backbone(model, freeze=True):
    """백본 파라미터의 학습 여부를 일괄 설정."""
    for param in model.backbone.parameters():
        param.requires_grad = not freeze


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """1 epoch 실행. optimizer 가 주어지면 학습, 아니면 평가.

    Returns:
        (평균 loss, 정확도)
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    use_amp = (device.type == "cuda")

    total_loss, correct, total = 0.0, 0, 0
    grad_context = torch.enable_grad() if is_train else torch.no_grad()

    with grad_context:
        for batch in loader:
            # (image, label) 형태가 아닌 배치는 건너뜀(방어적 처리)
            if not (isinstance(batch, (list, tuple)) and len(batch) == 2):
                continue
            inputs, labels = batch[0].to(device), batch[1].to(device)

            if is_train:
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            total_loss += loss.item() * inputs.size(0)
            _, pred = outputs.max(1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total if total else 0.0
    acc = correct / total if total else 0.0
    return avg_loss, acc


def fit(model, train_loader, val_loader, *, optimizer, scheduler, scaler,
        criterion, epochs, device, save_best=False, best_model_path=None):
    """주어진 epoch 수만큼 학습하고 최고 검증 정확도를 반환."""
    best_val_acc = 0.0
    for epoch in range(epochs):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer, scaler)
        scheduler.step()
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        print(f"  Epoch {epoch + 1:02d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if save_best and val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"  ⭐ Best 모델 저장 (Val Acc: {best_val_acc:.4f})")

    return best_val_acc


def finetune(model, train_loader, val_loader, device):
    """2-Stage 전이학습을 실행하고 최고 검증 정확도를 반환."""
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # ── Stage 1: Head 만 학습(백본 동결) ──────────────
    freeze_backbone(model, freeze=True)
    optimizer_s1 = optim.AdamW(model.head.parameters(),
                               lr=config.LR_S1, weight_decay=config.WEIGHT_DECAY)
    scheduler_s1 = CosineAnnealingLR(optimizer_s1, T_max=config.NUM_EPOCHS_S1)

    print(f"\n{'=' * 55}")
    print(f"  Stage 1: Head 학습 ({config.NUM_EPOCHS_S1} epochs) — 백본 동결")
    print(f"{'=' * 55}")
    fit(model, train_loader, val_loader,
        optimizer=optimizer_s1, scheduler=scheduler_s1, scaler=scaler,
        criterion=criterion, epochs=config.NUM_EPOCHS_S1, device=device)
    print("✅ Stage 1 완료\n")

    # ── Stage 2: 전체 파인튜닝(백본 해제) ─────────────
    freeze_backbone(model, freeze=False)
    optimizer_s2 = optim.AdamW(model.parameters(),
                               lr=config.LR_S2, weight_decay=config.WEIGHT_DECAY)
    scheduler_s2 = CosineAnnealingLR(optimizer_s2, T_max=config.NUM_EPOCHS_S2)

    print(f"{'=' * 55}")
    print(f"  Stage 2: 전체 파인튜닝 ({config.NUM_EPOCHS_S2} epochs) — 백본 해제")
    print(f"{'=' * 55}")
    best_val_acc = fit(
        model, train_loader, val_loader,
        optimizer=optimizer_s2, scheduler=scheduler_s2, scaler=scaler,
        criterion=criterion, epochs=config.NUM_EPOCHS_S2, device=device,
        save_best=True, best_model_path=config.BEST_MODEL_PATH)

    print(f"\n✅ Stage 2 완료 | 최고 검증 정확도: {best_val_acc:.4f}")
    return best_val_acc
