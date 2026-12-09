"""REST API.  Run:  uvicorn app.api:app --host 0.0.0.0 --port 8000   (docs at /docs)

The public website (docs/index.html) talks to this server when window.BANJIRAI_API is set.
Environment variables:
  BANJIRAI_ALLOWED_ORIGINS  comma list of website origins allowed to call the API,
                            e.g. https://hamzafarooq89.github.io   (default: *)
  BANJIRAI_OFFICER_KEY      secret key officers type to verify or reject reports
"""
import io
import os
import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import service  # noqa: E402
from banjirai import config, db, risk  # noqa: E402

app = FastAPI(title="BanjirAI API", version="0.2.0",
              description="AI-verified citizen flood reports and area flood risk (SDG 11.5)")

origins = [o.strip() for o in os.getenv("BANJIRAI_ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                   allow_headers=["X-Officer-Key", "Content-Type"])

config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=config.UPLOAD_DIR), name="uploads")

MAX_UPLOAD = 8 * 1024 * 1024
OFFICER_KEY = os.getenv("BANJIRAI_OFFICER_KEY", "")


def _public(row):
    """Report fields safe to show on the public website (no file system paths)."""
    p = Path(row.get("image_path") or "")
    return {
        "id": row["id"], "created_at": row["created_at"], "lat": row["lat"], "lon": row["lon"],
        "text": row["text"], "severity": row["severity"], "confidence": row["confidence"],
        "urgency": row["urgency"], "status": row["status"], "reasons": row["reasons"],
        "image_url": f"/uploads/{p.name}" if p.name else None,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/report")
async def report(image: UploadFile = File(...), text: str = Form(""),
                 lat: float = Form(...), lon: float = Form(...), source: str = Form("api")):
    data = await image.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image too large (max 8 MB)")
    if not (0.5 <= lat <= 7.6 and 99.0 <= lon <= 120.0):
        raise HTTPException(400, "Location must be in Malaysia")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(400, "File is not a valid image")
    res = service.submit_report(img, text[:300], lat, lon, source[:20])
    res.pop("text", None)
    return res


@app.get("/reports")
def reports(status: str | None = None, since_hours: int | None = 48):
    return [_public(r) for r in db.fetch(service.con, status, since_hours)]


@app.get("/risk")
def area_risk(since_hours: int = 24, weather: bool = True):
    areas = risk.area_risk(db.fetch(service.con, since_hours=since_hours), use_weather=weather)
    for a in areas:
        a["alert"] = risk.alert_message(a) if a["risk_level"] in ("High", "Severe") else None
    return areas


@app.post("/reports/{rid}/review")
def review(rid: int, status: str = Form(...), reviewer: str = Form("officer"),
           x_officer_key: str = Header(default="")):
    if not OFFICER_KEY or x_officer_key != OFFICER_KEY:
        raise HTTPException(403, "Officer key missing or wrong")
    if status not in ("verified", "rejected"):
        raise HTTPException(400, "status must be verified or rejected")
    db.set_status(service.con, rid, status, reviewer)
    return {"id": rid, "status": status}
