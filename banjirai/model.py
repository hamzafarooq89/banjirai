"""FloodNet: CNN backbone + dropout head for flood severity classification."""
import torch
import torch.nn as nn
import timm
from torchvision import transforms

from . import config


class FloodNet(nn.Module):
    def __init__(self, backbone=config.BACKBONE, num_classes=len(config.CLASSES),
                 pretrained=True, drop=0.3):
        super().__init__()
        self.backbone_name = backbone
        # num_classes=0 removes timm's own classifier; we add our dropout head.
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.dropout = nn.Dropout(drop)
        self.head = nn.Linear(self.backbone.num_features, num_classes)

    def features(self, x):
        """Spatial feature map (B, C, H, W), used by Grad-CAM."""
        return self.backbone.forward_features(x)

    def classify(self, feats):
        pooled = self.backbone.forward_head(feats, pre_logits=True)
        return self.head(self.dropout(pooled))

    def forward(self, x):
        return self.classify(self.features(x))


def train_transform(size=config.IMG_SIZE):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.2, 0.02),  # rain, dusk, phone cameras
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def eval_transform(size=config.IMG_SIZE):
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def save_checkpoint(model, path, classes, temperature, metrics=None):
    torch.save({
        "state_dict": model.state_dict(),
        "backbone": model.backbone_name,
        "classes": classes,
        "temperature": float(temperature),
        "metrics": metrics or {},
    }, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = FloodNet(ckpt["backbone"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["classes"], ckpt["temperature"]
