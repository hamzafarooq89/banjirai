"""Checks that a photo is new and genuine.

1. Reshared photo:  perceptual hash compared with every photo seen before.
2. Old photo:       EXIF capture time compared with the report time.
3. AI-generated:    optional plug-in detector (bring your own model).
"""
from datetime import datetime, timezone

import imagehash
from PIL import Image, ExifTags

from . import config

_EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}


def phash(img: Image.Image) -> str:
    return str(imagehash.phash(img.convert("RGB")))


def find_duplicate(hash_hex, known_hashes, max_dist=config.PHASH_MAX_DIST):
    """known_hashes: iterable of (report_id, hash_hex). Returns (report_id, dist) or None."""
    h = imagehash.hex_to_hash(hash_hex)
    best = None
    for rid, other in known_hashes:
        if not other:
            continue
        d = h - imagehash.hex_to_hash(other)
        if d <= max_dist and (best is None or d < best[1]):
            best = (rid, int(d))
    return best


def exif_capture_time(img: Image.Image):
    """Return capture datetime or None. Most social apps strip EXIF, so None is common."""
    try:
        exif = img.getexif()
        sub = exif.get_ifd(0x8769)  # Exif sub-IFD holds DateTimeOriginal
        raw = sub.get(_EXIF_TAGS["DateTimeOriginal"]) or exif.get(_EXIF_TAGS["DateTime"])
        if raw:
            return datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return None


def photo_age_flag(img, report_time=None, max_age_h=config.MAX_PHOTO_AGE_HOURS):
    """Returns (flag, age_hours). EXIF has no timezone; treated as local time of the report."""
    taken = exif_capture_time(img)
    if taken is None:
        return False, None
    report_time = report_time or datetime.now()
    if report_time.tzinfo is not None:
        report_time = report_time.astimezone().replace(tzinfo=None)
    age_h = (report_time - taken).total_seconds() / 3600
    return age_h > max_age_h, round(age_h, 1)


class AIGeneratedDetector:
    """Plug-in point for a synthetic-image detector.

    Load any binary classifier (real vs AI-generated) as a TorchScript file at
    models/ai_detector.pt with input 224x224 RGB and output one logit (>0 = fake).
    With no file present, the check is skipped and returns None.
    """

    def __init__(self, path=config.ROOT / "models" / "ai_detector.pt"):
        self.model = None
        if path.exists():
            import torch
            self.model = torch.jit.load(str(path), map_location="cpu").eval()

    def score(self, img):
        if self.model is None:
            return None
        import torch
        from .model import eval_transform
        with torch.no_grad():
            logit = self.model(eval_transform()(img.convert("RGB")).unsqueeze(0))
        return float(torch.sigmoid(logit.flatten()[0]))
