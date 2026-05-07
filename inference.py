"""
inference.py
=============
Prediksi 1 foto tanaman obat + Explainability (Grad-CAM + LIME).

Cara pakai:
  python inference.py --image /path/ke/foto.jpg
  python inference.py --image /path/ke/foto.jpg --model resnet50 --scenario 512x512
"""

import sys
import argparse
import json
import logging
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision import transforms

import config as cfg
from model import get_model
from utils.xai import predict_with_gradcam

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def load_best_model(model_name: str = None, scenario: str = None):
    """Load model terbaik dari checkpoint."""
    # Jika tidak dispesifikan, load berdasarkan training_history
    if model_name is None or scenario is None:
        results_path = Path(cfg.RESULTS_DIR) / "experiment_results_full.json"
        if results_path.exists():
            with open(results_path) as f:
                results = json.load(f)
            best = max(results, key=lambda x: x["test_accuracy"])
            model_name = best["model_name"]
            scenario   = best["scenario"]
            logger.info(f"Auto-selected best model: {model_name} | {scenario}")
        else:
            model_name = "resnet50"
            scenario   = "512x512"
            logger.warning(f"Tidak ada hasil. Menggunakan default: {model_name} | {scenario}")

    model = get_model(model_name)
    ckpt  = Path(cfg.CHECKPOINTS_DIR) / f"{model_name}_{scenario}_best.pth"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=cfg.DEVICE))
        logger.info(f"Model loaded: {ckpt}")
    else:
        logger.warning(f"Checkpoint tidak ditemukan: {ckpt}")

    model.eval()
    return model, model_name, scenario


def preprocess_image(img_path: str, resolution) -> torch.Tensor:
    """Preprocess foto untuk inferensi."""
    tf = transforms.Compose([
        transforms.Resize(resolution),
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD),
    ])
    img = Image.open(img_path).convert("RGB")
    return tf(img).unsqueeze(0)   # (1, C, H, W)


def run_inference(img_path: str, model_name: str = None, scenario: str = None):
    """
    Prediksi 1 foto + tampilkan top-5 probabilitas + Grad-CAM.
    """
    model, model_name, scenario = load_best_model(model_name, scenario)
    resolution = cfg.RESOLUTION_SCENARIOS.get(scenario, (224, 224))

    # [GPU] Preprocess & transfer ke GPU
    tensor = preprocess_image(img_path, resolution)
    tensor = tensor.to(cfg.DEVICE)

    logger.info(f"\nPrediksi: {img_path}")
    logger.info(f"Model: {model_name} | Skenario: {scenario}")

    # [GPU] Inference
    with torch.no_grad():
        # [GPU] Ukur inference time
        if cfg.DEVICE.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end   = torch.cuda.Event(enable_timing=True)
            start.record()
            logits = model(tensor)
            end.record()
            torch.cuda.synchronize()
            elapsed_ms = start.elapsed_time(end)
        else:
            import time
            t0     = time.perf_counter()
            logits = model(tensor)
            elapsed_ms = (time.perf_counter() - t0) * 1000

        probs = torch.softmax(logits, dim=1)[0]

    # Top-5 hasil
    top5_probs, top5_idx = probs.topk(5)
    logger.info(f"\n{'─'*40}")
    logger.info(f"  TOP-5 PREDIKSI")
    logger.info(f"{'─'*40}")
    for rank, (prob, idx) in enumerate(zip(top5_probs.cpu(), top5_idx.cpu()), 1):
        bar  = "█" * int(prob.item() * 30)
        flag = " ← PREDIKSI UTAMA" if rank == 1 else ""
        logger.info(f"  {rank}. {cfg.CLASS_NAMES[idx.item()]:<20} {prob.item()*100:5.1f}% {bar}{flag}")
    logger.info(f"{'─'*40}")
    logger.info(f"  Inference time: {elapsed_ms:.2f} ms\n")

    # Grad-CAM (hanya untuk CNN)
    if model_name in ["resnet50", "mobilenetv2"]:
        predict_with_gradcam(
            model, model_name, img_path, resolution,
            cfg.CLASS_NAMES, cfg.DEVICE,
            output_dir=str(Path(cfg.OUTPUTS_DIR) / "results")
        )

    return cfg.CLASS_NAMES[top5_idx[0].item()], top5_probs[0].item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prediksi tanaman obat Bali")
    parser.add_argument("--image",    type=str, required=True, help="Path foto tanaman")
    parser.add_argument("--model",    type=str, default=None, help="resnet50 | mobilenetv2 | vit_b16")
    parser.add_argument("--scenario", type=str, default=None, help="512x512 | 384x384 | ...")
    args = parser.parse_args()

    if not Path(args.image).exists():
        logger.error(f"File tidak ditemukan: {args.image}")
        sys.exit(1)

    predicted_class, confidence = run_inference(args.image, args.model, args.scenario)
    logger.info(f"HASIL: {predicted_class} ({confidence*100:.1f}%)")
