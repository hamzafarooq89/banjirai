"""Add SAMPLE reports around Kota Bharu so the dashboard can be shown without real data.

All rows are marked is_demo=1 and the dashboard shows a "DEMO DATA" warning.
    python scripts/seed_demo.py          # add
    python scripts/seed_demo.py --clear  # remove demo rows
"""
import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from banjirai import db  # noqa: E402

SPOTS = [  # (lat, lon, typical level) sample points in Kota Bharu, Kelantan
    (6.1254, 102.2386, "knee"), (6.1301, 102.2433, "waist"), (6.1188, 102.2311, "ankle"),
    (6.1402, 102.2520, "above_waist"), (6.1100, 102.2600, "knee"),
]
TEXTS = {
    "ankle": "Air naik sikit depan rumah", "knee": "Banjir paras lutut, jalan ditutup",
    "waist": "Air paras pinggang, kereta tak boleh lalu", "above_waist": "Tolong! Terperangkap, air paras dada",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clear", action="store_true")
    a = ap.parse_args()
    con = db.connect()
    if a.clear:
        con.execute("DELETE FROM reports WHERE is_demo=1")
        con.commit()
        print("Demo rows removed.")
        return
    random.seed(7)
    now = datetime.now()
    n = 0
    for lat, lon, lvl in SPOTS:
        for _ in range(random.randint(2, 5)):
            conf = round(random.uniform(0.55, 0.97), 2)
            status = "verified" if conf >= 0.7 else "needs_review"
            db.insert_report(con, {
                "created_at": (now - timedelta(hours=random.uniform(0, 10))).isoformat(timespec="seconds"),
                "source": "demo", "lat": lat + random.uniform(-0.002, 0.002),
                "lon": lon + random.uniform(-0.002, 0.002), "text": TEXTS[lvl], "severity": lvl,
                "confidence": conf, "norm_entropy": round(1 - conf, 2),
                "urgency": "high" if lvl == "above_waist" else "medium",
                "status": status, "reasons": [] if status == "verified" else ["Low confidence (demo)"],
                "is_demo": 1})
            n += 1
    print(f"Inserted {n} demo reports.")


if __name__ == "__main__":
    main()
