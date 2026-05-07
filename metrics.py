"""
utils/metrics.py
=================
Menghitung semua metrik kualitas prediksi.
"""

import logging
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix,
)

import config as cfg

logger = logging.getLogger(__name__)


def compute_all_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict:
    """Evaluasi model pada test set — hasilkan semua metrik."""
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            _, pred = outputs.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(all_labels, all_preds) * 100
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    report   = classification_report(
        all_labels, all_preds,
        target_names=cfg.CLASS_NAMES,
        zero_division=0,
    )
    cm = confusion_matrix(all_labels, all_preds)

    logger.info(f"  Accuracy : {accuracy:.2f}%  |  F1 Macro: {f1_macro:.4f}")

    return {
        "accuracy"             : accuracy,
        "f1_macro"             : f1_macro,
        "classification_report": report,
        "confusion_matrix"     : cm,
        "all_preds"            : all_preds,
        "all_labels"           : all_labels,
    }
