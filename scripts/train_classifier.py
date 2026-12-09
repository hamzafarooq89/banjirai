"""Train FloodNet on flood photos, calibrate it, and report test metrics.

Data layout (ImageFolder):
    data/images/train/<class>/*.jpg
    data/images/val/<class>/*.jpg
    data/images/test/<class>/*.jpg
with <class> in: no_flood, ankle, knee, waist, above_waist

Example:
    python scripts/train_classifier.py --data data/images --epochs 15 --backbone convnext_tiny
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from banjirai import config  # noqa: E402
from banjirai.model import FloodNet, eval_transform, save_checkpoint, train_transform  # noqa: E402
from banjirai.uncertainty import expected_calibration_error, fit_temperature  # noqa: E402


class OrderedImageFolder(ImageFolder):
    """ImageFolder that keeps config.CLASSES order (severity order) instead of A-Z order."""

    def find_classes(self, directory):
        found = sorted(d.name for d in Path(directory).iterdir() if d.is_dir())
        if set(found) == set(config.CLASSES):
            return list(config.CLASSES), {c: i for i, c in enumerate(config.CLASSES)}
        print(f"Note: folders {found} do not match config.CLASSES; using A-Z order.")
        return found, {c: i for i, c in enumerate(found)}


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    L, Y = [], []
    for x, y in loader:
        L.append(model(x.to(device)).cpu())
        Y.append(y)
    return torch.cat(L), torch.cat(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/images")
    ap.add_argument("--backbone", default=config.BACKBONE)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-pretrained", action="store_true", help="for offline tests only")
    ap.add_argument("--out", default=str(config.MODEL_PATH))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(a.data)
    tr = OrderedImageFolder(root / "train", train_transform())
    va = OrderedImageFolder(root / "val", eval_transform())
    te = OrderedImageFolder(root / "test", eval_transform())
    classes = tr.classes

    dl = lambda ds, sh: DataLoader(ds, a.bs, shuffle=sh, num_workers=a.workers)
    tr_dl, va_dl, te_dl = dl(tr, True), dl(va, False), dl(te, False)

    # Class weights handle imbalance (deep-flood photos are rarer).
    counts = np.bincount(tr.targets, minlength=len(classes))
    w = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32)

    model = FloodNet(a.backbone, len(classes), pretrained=not a.no_pretrained).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(tr_dl))

    best_f1, best_state = -1, None
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
        lv, yv = collect_logits(model, va_dl, device)
        f1 = f1_score(yv, lv.argmax(1), average="macro")
        print(f"epoch {ep:02d}  train_loss {tot / len(tr):.4f}  val_macroF1 {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    # Temperature scaling on the validation set
    lv, yv = collect_logits(model, va_dl, device)
    T = fit_temperature(lv, yv)

    # Test metrics
    lt, yt = collect_logits(model, te_dl, device)
    p_raw = torch.softmax(lt, 1).numpy()
    p_cal = torch.softmax(lt / T, 1).numpy()
    pred = p_cal.argmax(1)
    metrics = {
        "test_accuracy": round(accuracy_score(yt, pred), 4),
        "test_macro_f1": round(f1_score(yt, pred, average="macro"), 4),
        "ece_before_calibration": round(expected_calibration_error(p_raw, yt.numpy()), 4),
        "ece_after_calibration": round(expected_calibration_error(p_cal, yt.numpy()), 4),
        "temperature": round(T, 4),
        "confusion_matrix": confusion_matrix(yt, pred, labels=range(len(classes))).tolist(),
    }
    print(classification_report(yt, pred, labels=range(len(classes)), target_names=classes, zero_division=0))
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=2))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, a.out, classes, T, metrics)
    Path(a.out).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model to {a.out}")


if __name__ == "__main__":
    main()
