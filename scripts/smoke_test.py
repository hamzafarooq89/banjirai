"""Offline smoke test of every part, with synthetic data and an untrained model.

It checks that the code runs end to end. The numbers it prints mean nothing about accuracy.
    python scripts/smoke_test.py
"""
import io
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

TMP = Path(tempfile.mkdtemp(prefix="banjirai_test_"))
os.environ["BANJIRAI_DB"] = str(TMP / "test.db")
os.environ["BANJIRAI_MODEL"] = str(TMP / "floodnet.pt")
os.environ["BANJIRAI_OFFICER_KEY"] = "test-key"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from banjirai import config  # noqa: E402


def fake_image(level, seed):
    """Brown 'water' band whose height grows with the class index."""
    rng = np.random.default_rng(seed)
    a = rng.integers(90, 160, (160, 160, 3), dtype=np.uint8)
    h = int(160 * config.CLASSES.index(level) / 5)
    if h:
        a[-h:] = (np.array([120, 95, 60]) + rng.integers(-15, 15, (h, 160, 3))).clip(0, 255)
    return Image.fromarray(a.astype(np.uint8))


def step(name):
    print(f"\n=== {name} ===")


def main():
    step("1. Build synthetic ImageFolder")
    for split, n in [("train", 12), ("val", 4), ("test", 4)]:
        for c in config.CLASSES:
            d = TMP / "images" / split / c
            d.mkdir(parents=True)
            for i in range(n):
                fake_image(c, hash((split, c, i)) % 10_000).save(d / f"{i}.jpg")
    print("ok")

    step("2. Train classifier (2 epochs, resnet18, no pretrained weights)")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train_classifier.py"), "--data",
                    str(TMP / "images"), "--epochs", "2", "--bs", "16", "--backbone", "resnet18",
                    "--no-pretrained", "--workers", "0", "--out", os.environ["BANJIRAI_MODEL"]], check=True)

    step("3. Verify reports (uncertainty, Grad-CAM, text, duplicate check)")
    from banjirai.verifier import ReportVerifier
    from banjirai import db
    v = ReportVerifier()
    con = db.connect()
    img = fake_image("waist", 1)
    r1 = v.verify(img, "Tolong! Air paras pinggang, ada warga emas terperangkap")
    cam = r1.pop("gradcam_image")
    print({k: r1[k] for k in ["status", "severity", "confidence", "norm_entropy", "urgency", "reasons"]})
    assert cam.size == (224, 224)
    rid = db.insert_report(con, {"lat": 6.12, "lon": 102.24, "phash": r1["phash"], **{
        k: r1[k] for k in ["severity", "confidence", "norm_entropy", "urgency", "status", "reasons"]}})
    r2 = v.verify(img.rotate(0), "banjir", known_hashes=db.all_hashes(con), explain=False)
    print("Resubmitted same photo ->", r2["status"], r2["reasons"])
    assert r2["duplicate_of"] == rid and r2["status"] == "needs_review"

    step("4. Old-photo EXIF check")
    from banjirai import forensics
    exif = Image.Exif()
    exif[306] = (datetime.now() - timedelta(days=400)).strftime("%Y:%m:%d %H:%M:%S")
    buf = io.BytesIO()
    fake_image("knee", 3).save(buf, "JPEG", exif=exif)
    old = Image.open(io.BytesIO(buf.getvalue()))
    flag, age = forensics.photo_age_flag(old)
    print("old photo flagged:", flag, f"({age} h)")
    assert flag

    step("5. Area risk from reports")
    from banjirai import risk
    now = datetime.now()
    reps = [{"lat": 6.125 + 0.001 * i, "lon": 102.238, "created_at": (now - timedelta(hours=i)).isoformat(),
             "severity": s, "confidence": 0.9, "status": "verified", "urgency": "high"}
            for i, s in enumerate(["waist", "above_waist", "knee", "waist"])]
    areas = risk.area_risk(reps, use_weather=False)
    print(areas)
    assert areas and areas[0]["risk_level"] in ("High", "Severe")
    print(risk.alert_message(areas[0]).splitlines()[0])

    step("6. Next-day flood forecast (synthetic station data)")
    import pandas as pd
    rng = np.random.default_rng(0)
    rows = []
    for st in ["Sg Kelantan @ Guillemard", "Sg Golok @ Rantau Panjang"]:
        lvl = 10.0
        for d in pd.date_range("2018-01-01", "2024-12-31"):
            monsoon = d.month in (11, 12, 1)
            rain = rng.gamma(0.8, 25 if monsoon else 6)
            lvl = 0.85 * lvl + 0.15 * 10 + 0.02 * rain
            rows.append({"date": d.date(), "station": st, "rain_mm": round(rain, 1),
                         "river_level_m": round(lvl, 2), "flood": int(lvl > 11.2)})
    csv = TMP / "stations.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train_forecast.py"), "--csv", str(csv),
                    "--out", str(TMP / "forecast.joblib")], check=True)
    from banjirai import forecast
    print(forecast.predict_latest(forecast.load(TMP / "forecast.joblib"), pd.read_csv(csv)))

    step("7. REST API")
    from fastapi.testclient import TestClient
    from app.api import app
    c = TestClient(app)
    b = io.BytesIO()
    fake_image("knee", 99).save(b, "JPEG")
    resp = c.post("/report", files={"image": ("f.jpg", b.getvalue(), "image/jpeg")},
                  data={"text": "banjir paras lutut", "lat": "6.13", "lon": "102.24"})
    print(resp.status_code, {k: resp.json()[k] for k in ["report_id", "status", "severity", "confidence"]})
    assert resp.status_code == 200
    print("GET /reports ->", len(c.get("/reports").json()), "rows")
    print("GET /risk ->", c.get("/risk", params={"weather": False}).status_code)
    row = c.get("/reports").json()[0]
    assert "image_path" not in row and row["image_url"].startswith("/uploads/")
    print("image served ->", c.get(row["image_url"]).status_code)
    print("review without key ->", c.post(f"/reports/{row['id']}/review", data={"status": "verified"}).status_code)

    print(f"\nALL CHECKS PASSED  (temp files in {TMP})")


if __name__ == "__main__":
    main()
