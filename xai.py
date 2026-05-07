"""
utils/xai.py
=============
Explainability: Grad-CAM dan LIME.

Grad-CAM:
  Visualisasi area yang diperhatikan model CNN saat prediksi.
  Bekerja dengan menghitung gradient dari class score ke feature map.

LIME (Local Interpretable Model-agnostic Explanations):
  Bekerja dengan model apapun (CNN maupun ViT).
  Membuat variasi foto → lihat patch mana yang paling berpengaruh.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

import config as cfg

logger = logging.getLogger(__name__)

try:
    import matplotlib.pyplot as plt
    import matplotlib.cm as colormap_module
    MPL_OK = True
except ImportError:
    MPL_OK = False


# ══════════════════════════════════════════════════════════════════
#  GRAD-CAM
# ══════════════════════════════════════════════════════════════════

class GradCAM:
    """Implementasi Grad-CAM manual — tanpa library eksternal."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self._acts        = None
        self._grads       = None
        self._fwd         = target_layer.register_forward_hook(self._hook_fwd)
        self._bwd         = target_layer.register_full_backward_hook(self._hook_bwd)

    def _hook_fwd(self, m, inp, out):
        self._acts = out.detach()

    def _hook_bwd(self, m, gin, gout):
        self._grads = gout[0].detach()

    def generate(self, tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        logits = self.model(tensor)
        if target_class is None:
            target_class = logits.argmax(1).item()
        self.model.zero_grad()
        logits[0, target_class].backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam     = (weights * self._acts).sum(1, keepdim=True)
        cam     = torch.relu(cam).squeeze().cpu().numpy()
        return cam / (cam.max() + 1e-8)

    def overlay(self, image_np: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        from PIL import Image as PILImage
        h, w   = image_np.shape[:2]
        resized = np.array(
            PILImage.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), PILImage.BILINEAR)
        ) / 255.0
        cmap    = plt.get_cmap("jet")
        colored = (cmap(resized)[:, :, :3] * 255).astype(np.uint8)
        return (image_np * (1 - alpha) + colored * alpha).astype(np.uint8)

    def remove(self):
        self._fwd.remove()
        self._bwd.remove()


def get_target_layer(model: nn.Module, model_name: str) -> Optional[nn.Module]:
    """Layer target Grad-CAM per arsitektur (layer conv terakhir)."""
    if model_name == "resnet50":
        return model.layer4[-1].conv3
    elif model_name == "mobilenetv2":
        return model.features[-1][0]
    else:
        logger.warning(f"Grad-CAM tidak tersedia untuk {model_name}")
        return None


def save_gradcam_samples(
    model, model_name, loader, device,
    class_names, output_dir, n_samples=5
):
    """Simpan N contoh Grad-CAM ke folder output."""
    if not MPL_OK:
        return
    layer = get_target_layer(model, model_name)
    if layer is None:
        return

    gradcam = GradCAM(model, layer)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    count = 0
    mean  = np.array([0.485, 0.456, 0.406])
    std   = np.array([0.229, 0.224, 0.225])

    for images, labels in loader:
        for i in range(images.size(0)):
            if count >= n_samples:
                break
            single   = images[i:i+1].to(device)
            label    = labels[i].item()
            heatmap  = gradcam.generate(single)
            img_np   = images[i].permute(1, 2, 0).numpy()
            img_np   = np.clip((img_np * std + mean) * 255, 0, 255).astype(np.uint8)
            overlay  = gradcam.overlay(img_np, heatmap)

            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(img_np);  axes[0].set_title(f"Original\n{class_names[label]}"); axes[0].axis("off")
            axes[1].imshow(overlay); axes[1].set_title(f"Grad-CAM\n{model_name}"); axes[1].axis("off")
            plt.tight_layout()
            plt.savefig(Path(output_dir) / f"gradcam_{count:02d}.png", dpi=120, bbox_inches="tight")
            plt.close()
            count += 1
        if count >= n_samples:
            break

    gradcam.remove()
    logger.info(f"Grad-CAM saved: {n_samples} samples → {output_dir}")


def predict_with_gradcam(model, model_name, img_path, resolution, class_names, device, output_dir):
    """Prediksi 1 foto + simpan Grad-CAM overlay."""
    if not MPL_OK:
        return
    layer = get_target_layer(model, model_name)
    if layer is None:
        return

    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    tf     = transforms.Compose([
        transforms.Resize(resolution),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
    ])
    img    = Image.open(img_path).convert("RGB")
    tensor = tf(img).unsqueeze(0).to(device)

    gradcam = GradCAM(model, layer)
    heatmap = gradcam.generate(tensor)
    img_np  = np.array(img.resize((resolution[1], resolution[0])))
    overlay = gradcam.overlay(img_np, heatmap)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img_np);  axes[0].set_title("Original"); axes[0].axis("off")
    axes[1].imshow(overlay); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
    plt.tight_layout()

    out = Path(output_dir) / f"gradcam_inference_{Path(img_path).stem}.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    gradcam.remove()
    logger.info(f"Grad-CAM inference saved: {out}")
