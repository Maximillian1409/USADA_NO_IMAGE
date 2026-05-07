"""
evaluate.py
============
Evaluasi lengkap setelah training selesai.

Menghasilkan:
  outputs/results/eval_report.txt      ← Tabel semua metrik
  outputs/results/confusion_matrix.png ← Per model terbaik
  outputs/plots/*.png                  ← Semua visualisasi untuk paper
  outputs/results/insights.txt         ← Auto-generated insights

Cara pakai:
  python evaluate.py
"""

import sys
import json
import logging
from pathlib import Path

import torch

import config as cfg
from model import get_model
from data_loader import build_loaders
from utils.metrics import compute_all_metrics
from utils.visualizer import (
    plot_accuracy_vs_resolution,
    plot_performance_bars,
    plot_tradeoff_scatter,
    plot_training_curves,
    plot_confusion_matrix,
    print_summary_table,
    generate_insights,
)
from utils.xai import save_gradcam_samples

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_results() -> list:
    """Load hasil eksperimen dari JSON."""
    json_path = Path(cfg.RESULTS_DIR) / "experiment_results_full.json"
    if not json_path.exists():
        logger.error(f"Tidak ada hasil training. Jalankan dulu: python train.py")
        return []
    with open(json_path) as f:
        return json.load(f)


def run_evaluation():
    cfg.create_all_dirs()

    results = load_results()
    if not results:
        return

    logger.info(f"\nLoaded {len(results)} hasil eksperimen")

    # ── Tabel & Insights ──────────────────────────────────────────
    table_txt = print_summary_table(results)
    insights  = generate_insights(results)

    report_path = Path(cfg.RESULTS_DIR) / "eval_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(table_txt + "\n\n" + "\n".join(insights))
    logger.info(f"eval_report.txt saved: {report_path}")

    # ── Visualisasi untuk Paper ───────────────────────────────────
    logger.info("\nMembuat visualisasi ...")
    plot_accuracy_vs_resolution(results, cfg.PLOTS_DIR)
    plot_performance_bars(results, cfg.PLOTS_DIR)
    plot_tradeoff_scatter(results, cfg.PLOTS_DIR)
    plot_training_curves(results, cfg.PLOTS_DIR)

    # ── Confusion Matrix model terbaik ───────────────────────────
    best = max(results, key=lambda x: x["test_accuracy"])
    logger.info(f"\nConfusion Matrix untuk model terbaik: {best['model_name']} | {best['scenario']}")

    resolution = cfg.RESOLUTION_SCENARIOS.get(best["scenario"], (224, 224))
    _, _, test_loader = build_loaders(best["scenario"], resolution)
    model = get_model(best["model_name"])

    ckpt = Path(cfg.CHECKPOINTS_DIR) / f"{best['model_name']}_{best['scenario']}_best.pth"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=cfg.DEVICE))
        logger.info(f"Checkpoint loaded: {ckpt}")

    test_metrics = compute_all_metrics(model, test_loader, cfg.DEVICE)
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        cfg.CLASS_NAMES,
        best["model_name"],
        best["scenario"],
        cfg.PLOTS_DIR,
    )

    # ── Grad-CAM (Explainability) ─────────────────────────────────
    logger.info("\nMembuat Grad-CAM visualisasi ...")
    save_gradcam_samples(
        model=model,
        model_name=best["model_name"],
        loader=test_loader,
        device=cfg.DEVICE,
        class_names=cfg.CLASS_NAMES,
        output_dir=cfg.PLOTS_DIR,
        n_samples=5,
    )

    logger.info(f"\n✓ Evaluasi selesai.")
    logger.info(f"  Report  → {cfg.RESULTS_DIR}/eval_report.txt")
    logger.info(f"  Plots   → {cfg.PLOTS_DIR}/")


if __name__ == "__main__":
    run_evaluation()
