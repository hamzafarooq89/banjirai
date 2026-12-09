"""Shared service used by the API, the bot and the dashboard."""
import sys
import uuid
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from banjirai import config, db  # noqa: E402
from banjirai.verifier import ReportVerifier  # noqa: E402

_verifier = None
con = db.connect()


def verifier():
    global _verifier
    if _verifier is None:
        _verifier = ReportVerifier()
    return _verifier


def submit_report(img: Image.Image, text: str, lat: float, lon: float, source: str):
    res = verifier().verify(img, text, known_hashes=db.all_hashes(con))
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    rid_name = uuid.uuid4().hex[:12]
    img_path = config.UPLOAD_DIR / f"{rid_name}.jpg"
    img.convert("RGB").save(img_path, quality=90)
    cam = res.pop("gradcam_image", None)
    if cam is not None:
        cam.save(config.UPLOAD_DIR / f"{rid_name}_cam.jpg", quality=85)
    rid = db.insert_report(con, {
        "source": source, "lat": lat, "lon": lon, "text": text, "image_path": str(img_path),
        "phash": res["phash"], "severity": res["severity"], "confidence": res["confidence"],
        "norm_entropy": res["norm_entropy"], "urgency": res["urgency"], "status": res["status"],
        "reasons": res["reasons"], "details": res,
    })
    res["report_id"] = rid
    return res
