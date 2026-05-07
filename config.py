"""
config.py
=========
!! SEMUA KONFIGURASI EDIT DI SINI !!

Tidak perlu menyentuh file lain untuk mengubah parameter eksperimen.
"""

import torch
from pathlib import Path


# ══════════════════════════════════════════════════════════════════
#  PATHS
# ══════════════════════════════════════════════════════════════════

# [CUSTOM] Letakkan foto tanaman di dataset_source/<NamaSpesies>/foto.jpg
DATASET_SOURCE_DIR   = "./dataset_source"

# Akan diisi otomatis oleh augment_pipeline.py — JANGAN diisi manual
DATASET_AUGMENTED_DIR = "./dataset_augmented"

# Output training
MODELS_DIR       = "./models"
LOGS_DIR         = "./logs"
OUTPUTS_DIR      = "./outputs"
RESULTS_DIR      = "./outputs/results"
PLOTS_DIR        = "./outputs/plots"
CHECKPOINTS_DIR  = "./outputs/checkpoints"


# ══════════════════════════════════════════════════════════════════
#  DATASET — 20 Spesies Tanaman Obat Bali
# ══════════════════════════════════════════════════════════════════

# [CUSTOM] Sesuaikan dengan nama folder di dataset_source/
CLASS_NAMES = [
    "Bayem_Merah",
    "Belimbing_Wuluh",
    "Binahong",
    "Brotowali",
    "Bunga_Telang",
    "Daun_Dewa",
    "Daun_Katuk",
    "Daun_Pegagan",
    "Daun_Sirih",
    "Daun_Ungu",
    "Gandarusa",
    "Jarak_Pagar",
    "Jeruk_Nipis",
    "Kayu_Manis",
    "Kencur",
    "Kunyit",
    "Lidah_Buaya",
    "Sambiloto",
    "Serai",
    "Temulawak",
]
NUM_CLASSES = len(CLASS_NAMES)   # = 20

# [CUSTOM] Rasio split dataset (harus total = 1.0)
SPLIT_TRAIN = 0.70
SPLIT_VAL   = 0.15
SPLIT_TEST  = 0.15

RANDOM_SEED = 42


# ══════════════════════════════════════════════════════════════════
#  AUGMENTASI — karena data terbatas
# ══════════════════════════════════════════════════════════════════

# [CUSTOM] Berapa kali tiap foto di-augmentasi
# Contoh: AUGMENT_MULTIPLIER=15 → 1 foto asli → 15 foto baru
AUGMENT_MULTIPLIER = 15

# [CUSTOM] Parameter augmentasi — sesuaikan jika perlu
AUG_ROTATION_DEGREES = 30
AUG_BRIGHTNESS       = 0.3
AUG_CONTRAST         = 0.3
AUG_SATURATION       = 0.2
AUG_HUE              = 0.1
AUG_HFLIP_PROB       = 0.5
AUG_VFLIP_PROB       = 0.2
AUG_CROP_SCALE       = (0.7, 1.0)   # Random resized crop


# ══════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════

# [CUSTOM]
EPOCHS        = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
USE_AMP       = True     # Automatic Mixed Precision (FP16) — hemat VRAM ~40%


# ══════════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════════

# [EXPERIMENT] 3 model yang dibandingkan
MODEL_NAMES = ["resnet50", "mobilenetv2", "vit_b16"]

# Nama file model terbaik yang disimpan
BEST_MODEL_FILENAME = "best_model.pth"
CLASS_NAMES_FILE    = "class_names.json"
TRAINING_HISTORY_FILE = "training_history.json"


# ══════════════════════════════════════════════════════════════════
#  RESOLUSI — 6 Skenario Eksperimen
# ══════════════════════════════════════════════════════════════════

# [EXPERIMENT] 1 no_reduce + 5 reducing = 18 eksperimen total
# no_reduce = resolusi asli foto (6000x4000 di-crop center 512x512 sebagai representasi)
RESOLUTION_SCENARIOS = {
    "no_reduce" : (512,  512),
    "1024x1024" : (1024, 1024),
    "768x768"   : (768,  768),
    "512x512"   : (512,  512),
    "384x384"   : (384,  384),
    "224x224"   : (224,  224),
}

# [CUSTOM] Batch size per skenario — sesuaikan dengan VRAM GPU kalian
# Rule of thumb: resolusi 2x → batch size ÷ 4
BATCH_SIZES = {
    "no_reduce" : 4,
    "1024x1024" : 4,
    "768x768"   : 8,
    "512x512"   : 16,
    "384x384"   : 16,
    "224x224"   : 32,
}


# ══════════════════════════════════════════════════════════════════
#  DATALOADER  [GPU]
# ══════════════════════════════════════════════════════════════════

# pin_memory=True → DMA transfer langsung CPU → GPU VRAM (lebih cepat)
NUM_WORKERS = 4
PIN_MEMORY  = True
PREFETCH    = 2

# Normalisasi ImageNet (wajib untuk pretrained model)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ══════════════════════════════════════════════════════════════════
#  GPU  [GPU]
# ══════════════════════════════════════════════════════════════════

DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WARMUP_ITERS = 10    # Iterasi warmup GPU sebelum timing
TIMING_ITERS = 100   # Iterasi untuk rata-rata inference time


# ══════════════════════════════════════════════════════════════════
#  QUICK TEST
# ══════════════════════════════════════════════════════════════════

# [CUSTOM] Set True untuk testing cepat (hanya 2 epoch)
QUICK_TEST = False


# ══════════════════════════════════════════════════════════════════
#  HELPER
# ══════════════════════════════════════════════════════════════════

def create_all_dirs():
    """Buat semua direktori yang dibutuhkan."""
    dirs = [
        DATASET_AUGMENTED_DIR,
        f"{DATASET_AUGMENTED_DIR}/train",
        f"{DATASET_AUGMENTED_DIR}/val",
        f"{DATASET_AUGMENTED_DIR}/test",
        MODELS_DIR, LOGS_DIR,
        RESULTS_DIR, PLOTS_DIR, CHECKPOINTS_DIR,
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)

def print_summary():
    total = len(MODEL_NAMES) * len(RESOLUTION_SCENARIOS)
    print(f"\n{'═'*60}")
    print(f"  KONFIGURASI EKSPERIMEN")
    print(f"{'═'*60}")
    print(f"  Device       : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU          : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM         : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"  Kelas        : {NUM_CLASSES} spesies tanaman obat Bali")
    print(f"  Model        : {MODEL_NAMES}")
    print(f"  Skenario     : {list(RESOLUTION_SCENARIOS.keys())}")
    print(f"  Total Exp    : {total} eksperimen")
    print(f"  Epochs       : {EPOCHS}")
    print(f"  AMP (FP16)   : {USE_AMP}")
    print(f"{'═'*60}\n")
