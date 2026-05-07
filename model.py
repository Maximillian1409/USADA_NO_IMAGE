"""
model.py
=========
Arsitektur model hybrid — builder untuk 3 model yang dibandingkan.

Penjelasan cara setiap model berjalan di CUDA GPU:
──────────────────────────────────────────────────────────────
ResNet50 (CNN + Residual):
  Setiap Conv layer → cuDNN memilih kernel CUDA optimal
  (Winograd untuk 3x3, FFT untuk filter besar, atau direct conv)
  Semua output feature map dihitung PARALEL oleh CUDA cores
  Residual connection = tensor addition → sangat cepat di GPU

MobileNetV2 (Depthwise Separable Conv):
  Depthwise: 1 filter per channel → bukan cross-channel
  Pointwise: 1x1 conv untuk mix channel
  FLOPs sangat rendah → inference paling cepat
  Memory footprint terkecil → cocok VRAM terbatas

ViT-B/16 (Vision Transformer):
  Image → patch 16x16 pixel → setiap patch = 1 "token"
  Untuk 224x224: (224/16)² = 196 token paralel
  Multi-head attention: matrix multiply NxN per head
  Semua token diproses PARALEL dalam 1 batched GEMM di GPU
  Parameter terbanyak → memory paling besar
──────────────────────────────────────────────────────────────
"""

import logging
import torch
import torch.nn as nn
from torchvision.models import (
    resnet50,    ResNet50_Weights,
    mobilenet_v2, MobileNet_V2_Weights,
    vit_b_16,    ViT_B_16_Weights,
)

import config as cfg

logger = logging.getLogger(__name__)


def build_resnet50() -> nn.Module:
    """
    ResNet-50 dengan pretrained ImageNet weights.
    Head diganti untuk NUM_CLASSES kelas tanaman obat Bali.

    Params  : 25.6M
    FLOPs   : ~4.1G (224x224)
    Cocok   : Baseline CNN, performa seimbang
    """
    model   = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    in_feat = model.fc.in_features          # 2048
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_feat, cfg.NUM_CLASSES),
    )
    logger.info(f"[ResNet50]    head: 2048 → {cfg.NUM_CLASSES} | params: ~25.6M")
    return model


def build_mobilenetv2() -> nn.Module:
    """
    MobileNetV2 dengan pretrained ImageNet weights.
    Depthwise Separable Conv → paling ringan dan cepat.

    Params  : 3.4M
    FLOPs   : ~300M (224x224)
    Cocok   : Inference real-time, deployment edge device
    """
    model   = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
    in_feat = model.classifier[1].in_features   # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_feat, cfg.NUM_CLASSES),
    )
    logger.info(f"[MobileNetV2] head: 1280 → {cfg.NUM_CLASSES} | params: ~3.4M")
    return model


def build_vit_b16() -> nn.Module:
    """
    Vision Transformer ViT-B/16 dengan pretrained ImageNet weights.
    Patch size 16x16 → 196 token untuk gambar 224x224.

    Params  : 86.6M
    FLOPs   : ~17.6G (224x224)
    Cocok   : Akurasi tinggi, butuh memori lebih besar
    """
    model   = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    in_feat = model.heads.head.in_features      # 768
    model.heads.head = nn.Sequential(
        nn.Dropout(p=0.1),
        nn.Linear(in_feat, cfg.NUM_CLASSES),
    )
    logger.info(f"[ViT-B/16]    head: 768 → {cfg.NUM_CLASSES} | params: ~86.6M")
    return model


# Registry model
_MODEL_REGISTRY = {
    "resnet50"   : build_resnet50,
    "mobilenetv2": build_mobilenetv2,
    "vit_b16"    : build_vit_b16,
}


def get_model(model_name: str) -> nn.Module:
    """
    Factory method — dapatkan model siap pakai di GPU.

    Args:
        model_name : "resnet50" | "mobilenetv2" | "vit_b16"

    Returns:
        model yang sudah dipindah ke cfg.DEVICE
    """
    if model_name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Model '{model_name}' tidak dikenal. "
            f"Pilih: {list(_MODEL_REGISTRY.keys())}"
        )

    model = _MODEL_REGISTRY[model_name]()

    # [GPU] Pindahkan semua parameter & buffer ke VRAM
    model = model.to(cfg.DEVICE)
    logger.info(f"Model '{model_name}' → {cfg.DEVICE}")
    return model
