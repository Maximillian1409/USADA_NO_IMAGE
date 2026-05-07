"""
data_loader.py
===============
Dataset class dan DataLoader factory.

Alur data (dari disk → GPU VRAM):
──────────────────────────────────────────────────────────────
  [Disk] foto .jpg
      ↓  (dibaca oleh num_workers proses CPU paralel)
  [CPU RAM] PIL Image (H×W×3, uint8)
      ↓  (transforms: resize, augment, ToTensor, Normalize)
  [CPU RAM] Tensor (3×H×W, float32, [0.0-1.0])
      ↓  (pin_memory = letakkan di pinned/page-locked RAM)
  [Pinned RAM] Tensor siap transfer
      ↓  (DMA = Direct Memory Access, tidak melewati CPU)
  [GPU VRAM] Tensor (N×3×H×W, float32) ← siap untuk model.forward()
──────────────────────────────────────────────────────────────

Kenapa pin_memory=True penting?
  Tanpa pin_memory: data di pageable RAM → perlu di-copy dua kali
  Dengan pin_memory: data di pinned RAM → DMA langsung ke GPU VRAM
  Hasil: transfer 2× lebih cepat, mengurangi bottleneck CPU-GPU
"""

import logging
from pathlib import Path
from typing import Tuple

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import config as cfg

logger = logging.getLogger(__name__)

VALID_EXT = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


# ══════════════════════════════════════════════════════════════════
#  TRANSFORMS
# ══════════════════════════════════════════════════════════════════

def get_transforms(resolution: Tuple[int, int], is_train: bool) -> transforms.Compose:
    """
    Build preprocessing pipeline sesuai resolusi dan mode.

    Augmentasi HANYA untuk training:
      - Augmentasi pada val/test akan memberikan hasil evaluasi yang tidak konsisten
      - Val & test harus mencerminkan kondisi nyata → foto asli saja

    Alur:
      PIL Image → Resize → [Augment jika train] → ToTensor → Normalize
    """
    mean = cfg.IMAGENET_MEAN
    std  = cfg.IMAGENET_STD

    if is_train:
        # [EXPERIMENT] Training transforms — dengan augmentasi PyTorch
        # (berbeda dari augment_pipeline.py yang berjalan offline)
        # Augmentasi online ini berjalan saat training berlangsung (on-the-fly)
        return transforms.Compose([
            # [CUSTOM] Resize ke target resolusi skenario
            transforms.Resize(resolution),

            # Augmentasi spasial
            transforms.RandomHorizontalFlip(p=cfg.AUG_HFLIP_PROB),
            transforms.RandomVerticalFlip(p=cfg.AUG_VFLIP_PROB),
            transforms.RandomRotation(degrees=cfg.AUG_ROTATION_DEGREES),
            transforms.RandomResizedCrop(
                resolution,
                scale=cfg.AUG_CROP_SCALE,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),

            # Augmentasi warna
            transforms.ColorJitter(
                brightness=cfg.AUG_BRIGHTNESS,
                contrast=cfg.AUG_CONTRAST,
                saturation=cfg.AUG_SATURATION,
                hue=cfg.AUG_HUE,
            ),

            # PIL Image (H×W×C uint8 [0,255]) → Tensor (C×H×W float32 [0,1])
            transforms.ToTensor(),

            # Normalisasi dengan ImageNet stats — wajib untuk pretrained model
            # Formula: x_norm = (x - mean) / std  per channel
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        # Val & Test: TANPA augmentasi — hanya resize + normalize
        return transforms.Compose([
            transforms.Resize(resolution),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


# ══════════════════════════════════════════════════════════════════
#  DATASET CLASS
# ══════════════════════════════════════════════════════════════════

class MedicalPlantDataset(Dataset):
    """
    Membaca foto dari struktur folder:
      dataset_augmented/<split>/<NamaSpesies>/foto.jpg
    """

    def __init__(self, split: str, resolution: Tuple[int, int]):
        """
        Args:
            split      : "train" | "val" | "test"
            resolution : (H, W) target ukuran gambar
        """
        self.split     = split
        self.is_train  = (split == "train")
        self.transform = get_transforms(resolution, self.is_train)
        self.samples   = []   # List of (path, label_idx)
        self.classes   = cfg.CLASS_NAMES
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        self._load()

    def _load(self):
        root = Path(cfg.DATASET_AUGMENTED_DIR) / self.split

        if not root.exists():
            raise FileNotFoundError(
                f"Folder tidak ditemukan: {root}\n"
                f"Jalankan dulu: python augment_pipeline.py"
            )

        for cls in self.classes:
            cls_dir = root / cls
            if not cls_dir.exists():
                logger.warning(f"Kelas tidak ditemukan di {self.split}: {cls}")
                continue
            for p in cls_dir.iterdir():
                if p.suffix in VALID_EXT:
                    self.samples.append((str(p), self.class_to_idx[cls]))

        logger.info(
            f"Dataset [{self.split}]: {len(self.samples):,} foto | "
            f"{len(self.classes)} kelas"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            logger.warning(f"Gagal buka {path}: {e}")
            img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))

        return self.transform(img), label


# ══════════════════════════════════════════════════════════════════
#  DATALOADER FACTORY
# ══════════════════════════════════════════════════════════════════

def build_loaders(
    scenario: str,
    resolution: Tuple[int, int],
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Buat train/val/test DataLoader yang dioptimasi untuk GPU.

    Args:
        scenario   : nama skenario (misal "512x512")
        resolution : tuple (H, W)

    Returns:
        train_loader, val_loader, test_loader
    """
    # [CUSTOM] Batch size per skenario
    bs = cfg.BATCH_SIZES[scenario]
    nw = cfg.NUM_WORKERS

    train_ds = MedicalPlantDataset("train", resolution)
    val_ds   = MedicalPlantDataset("val",   resolution)
    test_ds  = MedicalPlantDataset("test",  resolution)

    # [GPU] DataLoader dengan konfigurasi optimal untuk transfer ke GPU
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        pin_memory=cfg.PIN_MEMORY,      # [GPU] Pinned RAM → DMA ke VRAM
        prefetch_factor=cfg.PREFETCH,   # [GPU] Pre-load N batch ke depan
        persistent_workers=(nw > 0),    # [GPU] Worker tidak restart tiap epoch
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=cfg.PIN_MEMORY,
        prefetch_factor=cfg.PREFETCH,
        persistent_workers=(nw > 0),
    )

    # test_loader: batch=1 untuk pengukuran inference time per-gambar
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    logger.info(
        f"DataLoader [{scenario}] bs={bs} | "
        f"train={len(train_loader)} | val={len(val_loader)} | test={len(test_loader)} batches"
    )

    return train_loader, val_loader, test_loader
