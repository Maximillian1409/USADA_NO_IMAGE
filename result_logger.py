"""
utils/result_logger.py
=======================
Logging dan penyimpanan hasil eksperimen ke CSV dan JSON.
"""

import csv
import json
import logging
from pathlib import Path
from typing import List, Dict

import config as cfg

logger = logging.getLogger(__name__)

CSV_FIELDS = [
    "model_name", "scenario", "resolution",
    "test_accuracy", "test_f1_macro", "best_val_accuracy",
    "avg_epoch_time_s", "total_train_s",
    "inference_mean_ms", "inference_fps",
    "gpu_memory_mb", "params_M", "flops_gflops",
    "num_epochs", "timestamp",
]


class ResultLogger:
    def __init__(self):
        self.results: List[Dict] = []
        Path(cfg.RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    def add(self, result: Dict):
        self.results.append(result)

    def save(self):
        """Simpan ke CSV (ringkasan) dan JSON (lengkap)."""
        # CSV
        csv_path = Path(cfg.RESULTS_DIR) / "experiment_results.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.results)

        # JSON (termasuk training_history)
        json_path = Path(cfg.RESULTS_DIR) / "experiment_results_full.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, default=str)

        logger.info(f"Results saved → {cfg.RESULTS_DIR}/")

    def get_best(self) -> Dict:
        if not self.results:
            return {}
        return max(self.results, key=lambda x: x.get("test_accuracy", 0))
