"""
utils/visualizer.py
====================
Semua visualisasi untuk paper.
"""

import logging
from pathlib import Path
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

COLORS  = {"resnet50": "#2196F3", "mobilenetv2": "#4CAF50", "vit_b16": "#FF5722"}
MARKERS = {"resnet50": "o", "mobilenetv2": "s", "vit_b16": "^"}
ORDER   = ["no_reduce", "1024x1024", "768x768", "512x512", "384x384", "224x224"]


def _save(fig, save_dir: str, name: str):
    p = Path(save_dir) / name
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Plot: {p}")


def _filter(results, model):
    subset = [r for r in results if r["model_name"] == model]
    return sorted(subset, key=lambda x: ORDER.index(x["scenario"]) if x["scenario"] in ORDER else 99)


def plot_accuracy_vs_resolution(results: List[Dict], save_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for m in COLORS:
        rows = _filter(results, m)
        if not rows:
            continue
        sc  = [r["scenario"] for r in rows]
        kw  = dict(color=COLORS[m], marker=MARKERS[m], lw=2, ms=8, label=m)
        axes[0].plot(sc, [r["test_accuracy"] for r in rows], **kw)
        axes[1].plot(sc, [r["test_f1_macro"] for r in rows], **kw)

    for ax, title, ylabel in [
        (axes[0], "Accuracy vs Resolution", "Accuracy (%)"),
        (axes[1], "F1-Score vs Resolution", "F1 Macro"),
    ]:
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Resolution Scenario"); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    _save(fig, save_dir, "accuracy_vs_resolution.png")


def plot_performance_bars(results: List[Dict], save_dir: str):
    metrics = [
        ("test_accuracy",      "Accuracy (%)",           "↑ lebih baik"),
        ("avg_epoch_time_s",   "Training Time (s/epoch)", "↓ lebih baik"),
        ("inference_mean_ms",  "Inference Time (ms/img)", "↓ lebih baik"),
        ("gpu_memory_mb",      "GPU Memory (MB)",         "↓ lebih baik"),
        ("flops_gflops",       "FLOPs (GFLOPs)",          "↓ lebih baik"),
        ("params_M",           "Parameters (M)",          "ukuran model"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    bw = 0.25
    x  = np.arange(len(ORDER))

    for i, (metric, ylabel, note) in enumerate(metrics):
        ax = axes[i // 3][i % 3]
        for j, m in enumerate(COLORS):
            vals = [
                next((r[metric] for r in results if r["model_name"] == m and r["scenario"] == sc), 0)
                for sc in ORDER
            ]
            ax.bar(x + j * bw, vals, bw, label=m, color=COLORS[m], alpha=0.85)
        ax.set_title(f"{ylabel}\n{note}", fontsize=9, fontweight="bold")
        ax.set_xticks(x + bw); ax.set_xticklabels(ORDER, rotation=30, fontsize=8)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    plt.suptitle("GPU Performance Comparison — Tanaman Obat Bali", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_dir, "performance_bars.png")


def plot_tradeoff_scatter(results: List[Dict], save_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for r in results:
        m  = r["model_name"]
        kw = dict(c=COLORS[m], marker=MARKERS[m], s=120, alpha=0.85, zorder=3)
        axes[0].scatter(r.get("inference_mean_ms", 0), r["test_accuracy"], **kw)
        axes[1].scatter(r.get("gpu_memory_mb", 0),     r["test_accuracy"], **kw)
        axes[0].annotate(r["scenario"], (r.get("inference_mean_ms", 0), r["test_accuracy"]),
                         fontsize=6, alpha=0.6, xytext=(3, 3), textcoords="offset points")

    for m in COLORS:
        axes[0].scatter([], [], c=COLORS[m], marker=MARKERS[m], s=80, label=m)
        axes[1].scatter([], [], c=COLORS[m], marker=MARKERS[m], s=80, label=m)

    axes[0].set(title="Accuracy vs Inference Time", xlabel="Inference (ms/img)", ylabel="Accuracy (%)")
    axes[1].set(title="Accuracy vs GPU Memory",     xlabel="GPU Memory (MB)",    ylabel="Accuracy (%)")
    for ax in axes:
        ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    _save(fig, save_dir, "tradeoff_scatter.png")


def plot_training_curves(results: List[Dict], save_dir: str):
    best = max(results, key=lambda x: x["test_accuracy"])
    log  = best.get("training_history", [])
    if not log:
        return

    ep = [e["epoch"] for e in log]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(ep, [e["train_acc"]  for e in log], "b-",  lw=2, label="Train")
    ax1.plot(ep, [e["val_acc"]    for e in log], "r--", lw=2, label="Val")
    ax1.set(title=f"Accuracy — {best['model_name']} | {best['scenario']}",
            xlabel="Epoch", ylabel="Accuracy (%)")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(ep, [e["train_loss"] for e in log], "b-",  lw=2, label="Train")
    ax2.plot(ep, [e["val_loss"]   for e in log], "r--", lw=2, label="Val")
    ax2.set(title="Loss", xlabel="Epoch", ylabel="Loss")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    _save(fig, save_dir, "training_curves.png")


def plot_confusion_matrix(cm, class_names, model_name, scenario, save_dir):
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f"Confusion Matrix — {model_name} | {scenario}", fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _save(fig, save_dir, f"confusion_matrix_{model_name}_{scenario}.png")


def print_summary_table(results: List[Dict], save_dir: str = None) -> str:
    hdr = (
        f"\n{'═'*115}\n"
        f"  HASIL EKSPERIMEN — Medical Plant Detection Using GPU CUDA (20 Spesies Tanaman Obat Bali)\n"
        f"{'═'*115}\n"
        f"  {'Model':<14} {'Skenario':<12} {'Acc%':>7} {'F1':>7} "
        f"{'Train(s)':>10} {'Infer(ms)':>10} {'Mem(MB)':>9} {'FLOPs(G)':>9} {'Params(M)':>10}\n"
        f"  {'-'*110}"
    )
    rows = []
    for r in sorted(results, key=lambda x: (x["model_name"], ORDER.index(x["scenario"]) if x["scenario"] in ORDER else 99)):
        rows.append(
            f"  {r['model_name']:<14} {r['scenario']:<12} "
            f"{r['test_accuracy']:>7.2f} {r['test_f1_macro']:>7.4f} "
            f"{r['avg_epoch_time_s']:>10.2f} {r['inference_mean_ms']:>10.3f} "
            f"{r.get('gpu_memory_mb',0):>9.1f} {r.get('flops_gflops',0):>9.2f} "
            f"{r.get('params_M',0):>10.2f}"
        )
    table = hdr + "\n" + "\n".join(rows) + f"\n{'═'*115}"
    print(table)
    return table


def generate_insights(results: List[Dict]) -> List[str]:
    if not results:
        return []
    insights = []
    best     = max(results, key=lambda x: x["test_accuracy"])
    fastest  = min(results, key=lambda x: x.get("inference_mean_ms") or 9999)
    lightest = min((r for r in results if r.get("gpu_memory_mb", 0) > 0),
                   key=lambda x: x["gpu_memory_mb"], default=None)

    insights.append(f"🏆 Best Accuracy : {best['model_name']} | {best['scenario']} → {best['test_accuracy']:.2f}%")
    insights.append(f"⚡ Fastest       : {fastest['model_name']} | {fastest['scenario']} → {fastest.get('inference_mean_ms',0):.3f}ms/img")
    if lightest:
        insights.append(f"💾 Least Memory : {lightest['model_name']} | {lightest['scenario']} → {lightest['gpu_memory_mb']:.1f}MB")

    print(f"\n{'═'*60}\n  INSIGHTS\n{'═'*60}")
    for ins in insights:
        print(f"  {ins}")
    print(f"{'═'*60}\n")
    return insights
