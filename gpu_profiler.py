"""
utils/gpu_profiler.py
======================
Mengukur semua metrik performa GPU.

PENTING — Kenapa pakai torch.cuda.Event bukan time.time():
  GPU berjalan ASYNCHRONOUS terhadap CPU.
  Saat Python membaca time.time(), GPU mungkin belum selesai!

  SALAH:
    t1 = time.time()
    output = model(input)   # GPU mulai async
    t2 = time.time()        # CPU terus berjalan, GPU belum selesai
    → t2-t1 hampir 0, tidak akurat

  BENAR:
    start.record()           # Tandai di GPU timeline
    output = model(input)    # GPU bekerja
    end.record()             # Tandai selesai
    torch.cuda.synchronize() # Tunggu GPU benar-benar selesai
    elapsed = start.elapsed_time(end)  # Durasi aktual di GPU
"""

import logging
import time
from typing import Dict, Tuple, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

try:
    from thop import profile, clever_format
    THOP_OK = True
except ImportError:
    THOP_OK = False
    logger.warning("thop tidak tersedia. Install: pip install thop")


class GPUProfiler:
    def __init__(self, device: torch.device):
        self.device = device

    # ── Parameter Count ─────────────────────────────────────────
    def count_params(self, model: nn.Module) -> Dict:
        total     = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        info = {"total_M": round(total / 1e6, 2), "trainable_M": round(trainable / 1e6, 2)}
        logger.info(f"  Params: {info['total_M']}M total | {info['trainable_M']}M trainable")
        return info

    # ── FLOPs ────────────────────────────────────────────────────
    def count_flops(self, model: nn.Module, resolution: Tuple[int, int]) -> Dict:
        """Hitung FLOPs menggunakan thop library."""
        if not THOP_OK:
            return {"flops": "N/A", "gflops": 0.0}
        h, w   = resolution
        dummy  = torch.randn(1, 3, h, w).to(self.device)
        try:
            flops, _ = profile(model, inputs=(dummy,), verbose=False)
            fstr, _  = clever_format([flops, 0], "%.3f")
            gflops   = round(flops / 1e9, 2)
            logger.info(f"  FLOPs @ {h}×{w}: {fstr} ({gflops} GFLOPs)")
            return {"flops": fstr, "gflops": gflops}
        except Exception as e:
            logger.warning(f"  FLOPs error: {e}")
            return {"flops": "Error", "gflops": 0.0}

    # ── GPU Memory ───────────────────────────────────────────────
    def measure_memory(self, model: nn.Module, loader: DataLoader) -> Dict:
        """Ukur peak GPU memory saat inference."""
        if self.device.type != "cuda":
            return {"peak_mb": 0.0}

        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.empty_cache()

        model.eval()
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(self.device, non_blocking=True)
                _ = model(images)
                break   # 1 batch cukup

        peak_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
        logger.info(f"  GPU Memory Peak: {peak_mb:.1f} MB")
        return {"peak_mb": round(peak_mb, 2)}

    # ── Inference Time ───────────────────────────────────────────
    def measure_inference(self, model: nn.Module, loader: DataLoader) -> Dict:
        """
        Ukur inference time per-gambar dengan CUDA Events.
        10 iterasi warmup untuk menghilangkan cold-start latency.
        """
        model.eval()
        times = []

        with torch.no_grad():
            for i, (images, _) in enumerate(loader):
                images = images.to(self.device, non_blocking=True)

                # Warmup
                if i < 10:
                    _ = model(images)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    continue

                # [GPU] Timing akurat dengan CUDA Events
                if self.device.type == "cuda":
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    _ = model(images)
                    e.record()
                    torch.cuda.synchronize()
                    ms = s.elapsed_time(e)
                else:
                    t0 = time.perf_counter()
                    _  = model(images)
                    ms = (time.perf_counter() - t0) * 1000

                times.append(ms / images.size(0))   # per-gambar
                if len(times) >= 100:
                    break

        if not times:
            return {"mean_ms": 0.0, "std_ms": 0.0, "fps": 0.0}

        result = {
            "mean_ms": round(float(np.mean(times)), 3),
            "std_ms" : round(float(np.std(times)), 3),
            "min_ms" : round(float(np.min(times)), 3),
            "max_ms" : round(float(np.max(times)), 3),
            "fps"    : round(1000 / float(np.mean(times)), 1),
        }
        logger.info(f"  Inference: {result['mean_ms']}ms/gambar ± {result['std_ms']}ms ({result['fps']} FPS)")
        return result

    # ── Training Epoch Timer ─────────────────────────────────────
    def timed_epoch(self, fn: Callable) -> Tuple[float, float, float]:
        """
        Jalankan 1 epoch dan ukur waktunya dengan CUDA Event.

        Returns:
            (epoch_time_s, loss, accuracy)
        """
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            loss, acc = fn()
            e.record()
            torch.cuda.synchronize()
            epoch_time = s.elapsed_time(e) / 1000.0   # ms → s
        else:
            t0 = time.perf_counter()
            loss, acc = fn()
            epoch_time = time.perf_counter() - t0

        return epoch_time, loss, acc
