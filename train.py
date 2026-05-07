"""
train.py
=========
Training 3 tahap — menjalankan semua 18 eksperimen.

Cara pakai:
  python train.py           ← full 30 epoch
  python train.py --quick   ← 2 epoch untuk validasi cepat

Alur per eksperimen (1 model × 1 skenario):
  1. Build DataLoader (resolusi target)
  2. Build Model → pindah ke GPU
  3. Training loop dengan AMP (FP16)
  4. Ukur semua metrik GPU
  5. Simpan model terbaik ke models/
  6. Auto-save hasil ke outputs/results/

Total: 3 model × 6 skenario = 18 eksperimen
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import config as cfg
from model import get_model
from data_loader import build_loaders
from utils.gpu_profiler import GPUProfiler
from utils.metrics import compute_all_metrics
from utils.result_logger import ResultLogger

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            f"{cfg.LOGS_DIR}/train_log.txt",
            encoding="utf-8"
        ) if Path(cfg.LOGS_DIR).exists() else logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
#  SINGLE EPOCH TRAIN
# ══════════════════════════════════════════════════════════════════

def train_one_epoch(
    model, loader, optimizer, criterion, scaler, device
):
    """
    1 epoch training dengan Automatic Mixed Precision (AMP).

    AMP (FP16):
      - Operasi forward & backward berjalan di FP16 (16-bit float)
      - Mengurangi VRAM ~40%, mempercepat training ~1.5-2x
      - GradScaler menjaga stabilitas numerik gradient FP16
      - PyTorch otomatis menentukan operasi mana yang aman di FP16
    """
    model.train()
    total_loss = 0.0
    correct = total = 0

    for images, labels in loader:
        # [GPU] Transfer batch CPU → VRAM
        # non_blocking=True → transfer async, tidak blokir CPU
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None:
            # [GPU] autocast: pilih FP16/FP32 otomatis per operasi
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss    = criterion(outputs, labels)
            # [GPU] Scale gradient untuk stabilitas FP16
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        _, pred    = outputs.max(1)
        total     += labels.size(0)
        correct   += pred.eq(labels).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Evaluasi pada val set — tanpa gradient."""
    model.eval()
    total_loss = 0.0
    correct = total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        loss    = criterion(outputs, labels)
        total_loss += loss.item()
        _, pred  = outputs.max(1)
        total   += labels.size(0)
        correct += pred.eq(labels).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


# ══════════════════════════════════════════════════════════════════
#  SATU EKSPERIMEN PENUH
# ══════════════════════════════════════════════════════════════════

def run_one_experiment(model_name: str, scenario: str, resolution, num_epochs: int) -> dict:
    """
    Jalankan 1 eksperimen lengkap (1 model × 1 skenario).

    [EXPERIMENT] Tahap:
      1. DataLoader dengan resolusi target
      2. Build model → GPU
      3. Training loop + AMP
      4. GPU profiling (waktu, memori, FLOPs)
      5. Evaluasi test set
      6. Simpan checkpoint
    """
    device   = cfg.DEVICE
    profiler = GPUProfiler(device)

    logger.info(f"\n{'='*62}")
    logger.info(f"  [{model_name.upper()}] × [{scenario.upper()}]")
    logger.info(f"  Resolusi: {resolution} | Epochs: {num_epochs}")
    logger.info(f"{'='*62}")

    # ── 1. DataLoaders ──────────────────────────────────────────
    train_loader, val_loader, test_loader = build_loaders(scenario, resolution)

    # ── 2. Model, Optimizer, Scheduler, Loss ───────────────────
    model     = get_model(model_name)
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()

    # [GPU] GradScaler untuk AMP
    scaler = torch.cuda.amp.GradScaler() if (cfg.USE_AMP and device.type == "cuda") else None

    # ── 3. Static Metrics ───────────────────────────────────────
    param_info = profiler.count_params(model)
    flop_info  = profiler.count_flops(model, resolution)

    # ── 4. Training Loop ────────────────────────────────────────
    best_val_acc = 0.0
    best_state   = None
    history      = []
    epoch_times  = []

    for epoch in range(1, num_epochs + 1):

        # [GPU] Ukur waktu epoch dengan CUDA Event (lebih akurat dari time.time())
        epoch_time, train_loss, train_acc = profiler.timed_epoch(
            lambda: train_one_epoch(model, train_loader, optimizer, criterion, scaler, device)
        )
        epoch_times.append(epoch_time)

        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        # Simpan best state
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        row = {
            "epoch"     : epoch,
            "train_loss": round(train_loss, 4),
            "train_acc" : round(train_acc,  2),
            "val_loss"  : round(val_loss,   4),
            "val_acc"   : round(val_acc,    2),
            "epoch_time": round(epoch_time, 2),
        }
        history.append(row)
        logger.info(
            f"Ep {epoch:3d}/{num_epochs} | "
            f"Loss {train_loss:.4f} | Train {train_acc:.1f}% | "
            f"Val {val_acc:.1f}% | {epoch_time:.1f}s"
        )

    # ── 5. Load best → evaluasi test ────────────────────────────
    if best_state:
        model.load_state_dict(best_state)

    test_metrics = compute_all_metrics(model, test_loader, device)
    mem_info     = profiler.measure_memory(model, test_loader)
    infer_info   = profiler.measure_inference(model, test_loader)

    # ── 6. Simpan checkpoint ────────────────────────────────────
    ckpt_path = Path(cfg.CHECKPOINTS_DIR) / f"{model_name}_{scenario}_best.pth"
    if best_state:
        torch.save(best_state, ckpt_path)
        logger.info(f"Checkpoint saved: {ckpt_path}")

    # ── 7. Kompilasi hasil ──────────────────────────────────────
    result = {
        "model_name"       : model_name,
        "scenario"         : scenario,
        "resolution"       : str(resolution),
        "num_epochs"       : num_epochs,
        "test_accuracy"    : round(test_metrics["accuracy"], 2),
        "test_f1_macro"    : round(test_metrics["f1_macro"], 4),
        "best_val_accuracy": round(best_val_acc, 2),
        "avg_epoch_time_s" : round(float(np.mean(epoch_times)), 2),
        "total_train_s"    : round(float(np.sum(epoch_times)), 2),
        "inference_mean_ms": infer_info["mean_ms"],
        "inference_fps"    : infer_info["fps"],
        "gpu_memory_mb"    : mem_info.get("peak_mb", 0),
        "params_M"         : param_info["total_M"],
        "flops_gflops"     : flop_info.get("gflops", 0),
        "training_history" : history,
        "timestamp"        : datetime.now().isoformat(),
    }

    logger.info(
        f"\n✓ {model_name} | {scenario} → "
        f"Acc={result['test_accuracy']}% | F1={result['test_f1_macro']} | "
        f"Infer={infer_info['mean_ms']}ms | Mem={mem_info.get('peak_mb',0)}MB\n"
    )

    return result


# ══════════════════════════════════════════════════════════════════
#  MAIN — JALANKAN SEMUA 18 EKSPERIMEN
# ══════════════════════════════════════════════════════════════════

def main():
    cfg.create_all_dirs()
    cfg.print_summary()

    quick      = "--quick" in sys.argv
    num_epochs = 2 if (quick or cfg.QUICK_TEST) else cfg.EPOCHS
    rl         = ResultLogger()
    total      = len(cfg.MODEL_NAMES) * len(cfg.RESOLUTION_SCENARIOS)
    count      = 0

    logger.info(f"Memulai {total} eksperimen | epochs={num_epochs}\n")

    for model_name in cfg.MODEL_NAMES:
        for scenario, resolution in cfg.RESOLUTION_SCENARIOS.items():
            count += 1
            logger.info(f"\n[{count}/{total}] {model_name} × {scenario}")
            try:
                result = run_one_experiment(model_name, scenario, resolution, num_epochs)
                rl.add(result)
                rl.save()                          # Auto-save setelah tiap eksperimen
            except Exception as e:
                logger.error(f"Gagal [{model_name} × {scenario}]: {e}", exc_info=True)

    # Simpan training_history.json model terbaik
    best = rl.get_best()
    if best:
        hist_path = Path(cfg.MODELS_DIR) / cfg.TRAINING_HISTORY_FILE
        with open(hist_path, "w") as f:
            json.dump(best.get("training_history", []), f, indent=2)
        logger.info(f"Training history best model → {hist_path}")

    logger.info(f"\n✓ Semua eksperimen selesai. {count}/{total} berhasil.")
    logger.info(f"  Hasil → {cfg.RESULTS_DIR}/experiment_results.csv")
    logger.info("  Selanjutnya jalankan: python evaluate.py")


if __name__ == "__main__":
    main()
