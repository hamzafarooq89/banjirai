"""Central settings for BanjirAI. Change values here, not inside the modules."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Flood severity classes. Folder names in data/train, data/val, data/test must match.
CLASSES = ["no_flood", "ankle", "knee", "waist", "above_waist"]
# Weight of each class when building an area risk score (0 = no flood).
SEVERITY_WEIGHT = {"no_flood": 0.0, "ankle": 1.0, "knee": 2.0, "waist": 3.5, "above_waist": 5.0}

# Model
BACKBONE = os.getenv("BANJIRAI_BACKBONE", "convnext_tiny")  # any timm CNN, e.g. efficientnet_b0
IMG_SIZE = 224
MODEL_PATH = Path(os.getenv("BANJIRAI_MODEL", ROOT / "models" / "floodnet.pt"))
MC_SAMPLES = 20  # Monte Carlo dropout passes at inference

# Verification rules
CONF_VERIFY = 0.70        # min calibrated confidence to auto-verify
CONF_REJECT = 0.85        # min confidence of "no_flood" to auto-reject
MAX_NORM_ENTROPY = 0.60   # above this, the model is unsure -> human review
PHASH_MAX_DIST = 6        # Hamming distance for "same photo seen before"
MAX_PHOTO_AGE_HOURS = 48  # EXIF time older than this -> possible old photo

# Risk
CLUSTER_RADIUS_KM = 0.5
CLUSTER_MIN_REPORTS = 2
REPORT_HALF_LIFE_H = 6.0  # a report loses half its weight every 6 hours

# Storage and keys
DB_PATH = Path(os.getenv("BANJIRAI_DB", ROOT / "data" / "banjirai.db"))
UPLOAD_DIR = ROOT / "data" / "uploads"
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
