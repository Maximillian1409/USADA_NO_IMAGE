"""
augment_pipeline.py
====================
!! JALANKAN FILE INI PERTAMA KALI SEBELUM TRAINING !!

Fungsi:
  1. Membaca foto asli dari dataset_source/<NamaSpesies>/
  2. Melakukan augmentasi x15 per foto (karena data terbatas)
  3. Split otomatis → dataset_augmented/train | val | test
  4. Menyimpan class_names.json ke folder models/

Kenapa augmentasi penting?
  - Data terbatas → model mudah overfit
  - Augmentasi = membuat variasi foto buatan yang realistis
  - Setiap augmentasi mensimulasikan kondisi nyata:
      Flip      → foto diambil dari sudut berbeda
      Rotasi    → daun tumbuh ke arah berbeda
      ColorJitter → variasi cahaya matahari / kamera berbeda
      Crop      → daun tidak selalu di tengah frame
  - Augmentasi HANYA diterapkan pada data TRAINING
  - Val & Test menggunakan foto ASLI (tidak diaugmentasi)
    agar evaluasi mencerminkan performa di dunia nyata

Cara pakai:
  python augment_pipeline.py

Struktur setelah dijalankan:
  dataset_augmented/
    train/<NamaSpesies>/  → foto asli + foto augmentasi (x15)
    val/<NamaSpesies>/    → foto asli saja
    test/<NamaSpesies>/   → foto asli saja
"""

import sys
import random
import shutil
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import config as cfg

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(f"{cfg.LOGS_DIR}/augment_log.txt", encoding="utf-8")
            if Path(cfg.LOGS_DIR).exists()
            else logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
#  AUGMENTATION FUNCTIONS (tanpa torchvision — pure PIL)
#  Berjalan di CPU sebelum data masuk ke GPU
# ══════════════════════════════════════════════════════════════════

def aug_horizontal_flip(img: Image.Image) -> Image.Image:
    """
    Flip horizontal.
    Tujuan   : mensimulasikan foto dari sisi kiri/kanan
    Dampak   : model tidak bias terhadap orientasi daun
    GPU perf : tidak berpengaruh (berjalan di CPU preprocessing)
    """
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def aug_vertical_flip(img: Image.Image) -> Image.Image:
    """
    Flip vertikal.
    Tujuan   : foto daun yang tergantung / dibalik
    Dampak   : meningkatkan variasi posisi
    """
    return img.transpose(Image.FLIP_TOP_BOTTOM)


def aug_rotation(img: Image.Image, max_degrees: int = None) -> Image.Image:
    """
    Rotasi acak.
    Tujuan   : daun tumbuh dengan orientasi berbeda-beda
    Dampak   : model lebih robust terhadap orientasi
    """
    if max_degrees is None:
        max_degrees = cfg.AUG_ROTATION_DEGREES
    angle = random.uniform(-max_degrees, max_degrees)
    return img.rotate(angle, expand=False, fillcolor=(0, 0, 0))


def aug_color_jitter(img: Image.Image) -> Image.Image:
    """
    Variasi warna: brightness, contrast, saturation, hue.
    Tujuan   : mensimulasikan variasi cahaya & kamera berbeda
    Dampak   : model tidak overfit pada kondisi cahaya spesifik
    """
    from PIL import ImageEnhance

    # Brightness
    factor = random.uniform(1 - cfg.AUG_BRIGHTNESS, 1 + cfg.AUG_BRIGHTNESS)
    img = ImageEnhance.Brightness(img).enhance(factor)

    # Contrast
    factor = random.uniform(1 - cfg.AUG_CONTRAST, 1 + cfg.AUG_CONTRAST)
    img = ImageEnhance.Contrast(img).enhance(factor)

    # Saturation (Color)
    factor = random.uniform(1 - cfg.AUG_SATURATION, 1 + cfg.AUG_SATURATION)
    img = ImageEnhance.Color(img).enhance(factor)

    return img


def aug_random_crop(img: Image.Image, scale: tuple = None) -> Image.Image:
    """
    Random Resized Crop.
    Tujuan   : daun tidak selalu di tengah frame foto
    Dampak   : model fokus pada fitur lokal, bukan posisi global
    """
    if scale is None:
        scale = cfg.AUG_CROP_SCALE

    w, h       = img.size
    crop_ratio = random.uniform(scale[0], scale[1])
    new_w      = int(w * crop_ratio)
    new_h      = int(h * crop_ratio)
    left       = random.randint(0, w - new_w)
    top        = random.randint(0, h - new_h)
    img        = img.crop((left, top, left + new_w, top + new_h))
    return img.resize((w, h), Image.BILINEAR)


def aug_gaussian_blur(img: Image.Image) -> Image.Image:
    """
    Gaussian Blur ringan.
    Tujuan : mensimulasikan foto sedikit tidak fokus
    """
    radius = random.uniform(0.3, 1.2)
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def aug_sharpen(img: Image.Image) -> Image.Image:
    """Sharpen untuk foto yang terlalu soft."""
    return img.filter(ImageFilter.SHARPEN)


# Pool augmentasi — dipilih secara acak per iterasi
AUGMENTATION_POOL = [
    aug_horizontal_flip,
    aug_vertical_flip,
    aug_rotation,
    aug_color_jitter,
    aug_random_crop,
    aug_gaussian_blur,
    aug_sharpen,
]


def apply_random_augmentation(img: Image.Image, n_transforms: int = 3) -> Image.Image:
    """
    Terapkan N augmentasi secara acak pada 1 foto.
    Kombinasi berbeda setiap kali → hasil yang benar-benar bervariasi.

    Args:
        img          : PIL Image input
        n_transforms : Berapa augmentasi yang diterapkan per foto

    Returns:
        PIL Image yang sudah diaugmentasi
    """
    chosen = random.sample(AUGMENTATION_POOL, k=min(n_transforms, len(AUGMENTATION_POOL)))
    for fn in chosen:
        try:
            img = fn(img)
        except Exception:
            pass
    return img


# ══════════════════════════════════════════════════════════════════
#  SPLIT & AUGMENT PIPELINE
# ══════════════════════════════════════════════════════════════════

def split_dataset(
    source_dir: Path,
    class_names: list,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict:
    """
    Bagi foto per kelas ke train/val/test secara acak.

    Returns:
        splits: {"train": [...paths], "val": [...paths], "test": [...paths]}
        per kelas
    """
    random.seed(seed)
    all_splits = {}
    VALID_EXT  = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

    for cls in class_names:
        cls_dir = source_dir / cls
        if not cls_dir.exists():
            logger.warning(f"Folder tidak ditemukan: {cls_dir}")
            all_splits[cls] = {"train": [], "val": [], "test": []}
            continue

        photos = [p for p in cls_dir.iterdir() if p.suffix in VALID_EXT]
        if not photos:
            logger.warning(f"Tidak ada foto di: {cls_dir}")
            all_splits[cls] = {"train": [], "val": [], "test": []}
            continue

        random.shuffle(photos)
        n       = len(photos)
        n_train = max(1, int(n * train_ratio))
        n_val   = max(1, int(n * val_ratio))

        all_splits[cls] = {
            "train": photos[:n_train],
            "val"  : photos[n_train : n_train + n_val],
            "test" : photos[n_train + n_val :],
        }

        logger.info(
            f"  {cls:<20}: {n:>4} foto → "
            f"train={len(all_splits[cls]['train'])}, "
            f"val={len(all_splits[cls]['val'])}, "
            f"test={len(all_splits[cls]['test'])}"
        )

    return all_splits


def run_augmentation_pipeline():
    """
    Pipeline utama:
      1. Split dataset_source → train/val/test
      2. Augmentasi foto training sebanyak AUGMENT_MULTIPLIER kali
      3. Copy foto val & test tanpa augmentasi
      4. Simpan class_names.json
    """
    cfg.create_all_dirs()

    src_dir  = Path(cfg.DATASET_SOURCE_DIR)
    aug_dir  = Path(cfg.DATASET_AUGMENTED_DIR)
    classes  = cfg.CLASS_NAMES
    multi    = cfg.AUGMENT_MULTIPLIER

    if not src_dir.exists():
        logger.error(f"Dataset source tidak ditemukan: {src_dir}")
        logger.error("Letakkan foto di: dataset_source/<NamaSpesies>/foto.jpg")
        return

    logger.info("="*60)
    logger.info("  AUGMENTATION PIPELINE DIMULAI")
    logger.info(f"  Source      : {src_dir}")
    logger.info(f"  Output      : {aug_dir}")
    logger.info(f"  Multiplier  : x{multi} per foto training")
    logger.info(f"  Kelas       : {len(classes)} spesies")
    logger.info("="*60)

    # ── Step 1: Split ──────────────────────────────────────────────
    logger.info("\n[Step 1] Membagi dataset ke train / val / test ...")
    splits = split_dataset(
        src_dir, classes,
        cfg.SPLIT_TRAIN, cfg.SPLIT_VAL, cfg.RANDOM_SEED
    )

    # ── Step 2: Augmentasi training set ───────────────────────────
    logger.info(f"\n[Step 2] Augmentasi data training (x{multi}) ...")
    total_generated = 0

    for cls in classes:
        train_photos = splits[cls]["train"]
        if not train_photos:
            continue

        out_dir = aug_dir / "train" / cls
        out_dir.mkdir(parents=True, exist_ok=True)

        for photo_path in train_photos:
            try:
                img = Image.open(photo_path).convert("RGB")
            except Exception as e:
                logger.warning(f"Gagal buka {photo_path}: {e}")
                continue

            # Simpan foto ASLI ke train
            orig_name = f"orig_{photo_path.stem}.jpg"
            img.save(out_dir / orig_name, quality=95)

            # Generate N versi augmentasi
            for i in range(multi):
                aug_img  = apply_random_augmentation(img, n_transforms=3)
                aug_name = f"aug{i:03d}_{photo_path.stem}.jpg"
                aug_img.save(out_dir / aug_name, quality=90)
                total_generated += 1

        count_train = len(list((out_dir).glob("*.jpg")))
        logger.info(f"  {cls:<20}: {len(train_photos)} foto asli → {count_train} total (train)")

    # ── Step 3: Copy val & test (TANPA augmentasi) ─────────────────
    logger.info("\n[Step 3] Copy val & test (foto asli, TANPA augmentasi) ...")

    for split_name in ["val", "test"]:
        for cls in classes:
            photos = splits[cls][split_name]
            if not photos:
                continue

            out_dir = aug_dir / split_name / cls
            out_dir.mkdir(parents=True, exist_ok=True)

            for photo_path in photos:
                dst = out_dir / photo_path.name
                shutil.copy2(photo_path, dst)

            logger.info(f"  [{split_name}] {cls:<20}: {len(photos)} foto")

    # ── Step 4: Simpan class_names.json ───────────────────────────
    import json
    Path(cfg.MODELS_DIR).mkdir(parents=True, exist_ok=True)
    with open(f"{cfg.MODELS_DIR}/{cfg.CLASS_NAMES_FILE}", "w") as f:
        json.dump({"class_names": classes, "num_classes": len(classes)}, f, indent=2)
    logger.info(f"\n  class_names.json saved → {cfg.MODELS_DIR}/")

    # ── Summary ────────────────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("  AUGMENTATION SELESAI")
    logger.info(f"  Total foto augmentasi dibuat : {total_generated:,}")
    for split_name in ["train", "val", "test"]:
        count = sum(
            len(list((aug_dir / split_name / cls).glob("*.jpg")))
            for cls in classes
            if (aug_dir / split_name / cls).exists()
        )
        logger.info(f"  {split_name:<8}: {count:,} foto total")
    logger.info("="*60)
    logger.info("\n✓ Selanjutnya jalankan: python train.py")


if __name__ == "__main__":
    run_augmentation_pipeline()
