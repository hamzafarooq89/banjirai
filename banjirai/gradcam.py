"""Grad-CAM for FloodNet: shows which image regions drove the severity decision."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def gradcam(model, x, class_idx=None):
    """x: (1, 3, H, W). Returns heatmap (H, W) in [0, 1] and the explained class."""
    model.eval()
    feats = model.features(x)
    if feats.dim() != 4:
        raise ValueError("Grad-CAM needs a CNN backbone with a spatial feature map.")
    feats.retain_grad()
    logits = model.classify(feats)
    if class_idx is None:
        class_idx = int(logits.argmax(1))
    model.zero_grad()
    logits[0, class_idx].backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)          # (1, C, 1, 1)
    cam = F.relu((weights * feats).sum(1, keepdim=True))         # (1, 1, h, w)
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, class_idx


def overlay(pil_img, cam, alpha=0.45):
    """Blend a red-yellow heatmap on top of the photo."""
    img = pil_img.convert("RGB").resize((cam.shape[1], cam.shape[0]))
    heat = np.zeros((*cam.shape, 3), dtype=np.float32)
    heat[..., 0] = 1.0
    heat[..., 1] = cam          # low = red, high = yellow
    heat *= cam[..., None]
    base = np.asarray(img, dtype=np.float32) / 255.0
    mix = (1 - alpha * cam[..., None]) * base + alpha * heat
    return Image.fromarray((np.clip(mix, 0, 1) * 255).astype(np.uint8))
