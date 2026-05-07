"""
utils/gpu_analyzer.py
======================
Analisis arsitektur GPU — bagian NOVELTY paper.

Menjelaskan secara teknis bagaimana 24 juta pixel (6000×4000)
dipetakan ke ribuan CUDA cores dalam GPU.

CUDA Thread Hierarchy (dari terkecil ke terbesar):
  Thread  → unit eksekusi terkecil
            1 thread ≈ 1 operasi pixel untuk per-pixel ops
  Warp    → 32 thread dieksekusi BERSAMA-SAMA (SIMT)
            Ini unit paralelisme NYATA di GPU
  Block   → kumpulan thread, berbagi Shared Memory
            Standar image: 16×16 = 256 threads per block
  Grid    → kumpulan block, menutupi seluruh image/tensor
"""

import logging
import torch
import config as cfg

logger = logging.getLogger(__name__)


class GPUArchitectureAnalyzer:

    @staticmethod
    def get_gpu_info() -> dict:
        if not torch.cuda.is_available():
            return {"available": False, "note": "CPU mode"}
        props = torch.cuda.get_device_properties(0)
        sm    = props.multi_processor_count
        return {
            "gpu_name"            : props.name,
            "vram_gb"             : round(props.total_memory / 1e9, 2),
            "streaming_mp"        : sm,
            "estimated_cuda_cores": sm * 128,   # ~128 cores/SM untuk Ampere
            "max_threads_per_block": props.max_threads_per_block,
            "warp_size"           : 32,
            "cuda_version"        : torch.version.cuda,
            "pytorch_version"     : torch.__version__,
            "cudnn_version"       : str(torch.backends.cudnn.version()),
            "cudnn_enabled"       : torch.backends.cudnn.enabled,
        }

    @staticmethod
    def cuda_mapping(H: int, W: int) -> dict:
        """
        Hitung pemetaan image (H×W) ke CUDA Grid → Block → Thread.

        Standar: 1 Block = 16×16 = 256 threads
        """
        BX, BY = 16, 16
        tpb    = BX * BY
        gx     = (W + BX - 1) // BX
        gy     = (H + BY - 1) // BY
        total_blocks = gx * gy
        return {
            "resolution"   : f"{W}×{H}",
            "total_pixels" : W * H,
            "block_size"   : f"{BX}×{BY} = {tpb} threads",
            "grid_size"    : f"{gx}×{gy} = {total_blocks:,} blocks",
            "total_threads": total_blocks * tpb,
            "total_warps"  : total_blocks * (tpb // 32),
        }

    @classmethod
    def print_report(cls):
        print(f"\n{'═'*65}")
        print(f"  GPU ARCHITECTURE & CUDA DISPATCH ANALYSIS")
        print(f"{'═'*65}")

        info = cls.get_gpu_info()
        print(f"\n  [GPU Hardware]")
        for k, v in info.items():
            print(f"    {k:<30}: {v}")

        print(f"\n  [CUDA Thread Mapping per Skenario]")
        print(f"  {'Skenario':<13} {'Total Pixel':>14} {'Blocks':>12} {'Threads':>14} {'Warps':>10}")
        print(f"  {'-'*63}")
        for name, res in cfg.RESOLUTION_SCENARIOS.items():
            h, w = res
            m    = cls.cuda_mapping(h, w)
            print(f"  {name:<13} {m['total_pixels']:>14,} {m['total_blocks']:>12,} "
                  f"{m['total_threads']:>14,} {m['total_warps']:>10,}")

        print(f"\n  [Tipe Parallelism]")
        print(f"    Data Parallelism   : Batch N gambar → N forward pass paralel di GPU")
        print(f"    Spatial Parallelism: 1 gambar besar → N patches → diproses paralel")
        print(f"    Conv Parallelism   : Tiap output conv pixel → dihitung paralel CUDA")
        print(f"    ViT Parallelism    : Tiap patch/token → attention matrix paralel")

        print(f"\n  [CUDA Memory Hierarchy]")
        mem = {
            "Global Memory (VRAM)": "Tempat tensor disimpan. ~GB, lambat relatif",
            "L2 Cache"            : "Shared antar SM. ~MB, lebih cepat",
            "Shared Memory"       : "Per-block. ~48KB, sangat cepat. cuDNN memanfaatkan ini",
            "Register"            : "Per-thread. Tercepat. Nilai intermediate compute",
        }
        for k, v in mem.items():
            print(f"    {k:<25}: {v}")
        print(f"{'═'*65}\n")
