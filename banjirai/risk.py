"""Area flood risk from verified citizen reports + rainfall forecast.

Step 1  cluster nearby verified reports (DBSCAN, haversine distance)
Step 2  score each cluster: sum(severity weight x confidence x time decay)
Step 3  multiply by a rainfall factor from the next-24 h forecast
Step 4  map score to Low / Medium / High / Severe and build alert messages
"""
from datetime import datetime

import numpy as np
from sklearn.cluster import DBSCAN

from . import config
from .weather import rain_factor, rain_forecast

EARTH_KM = 6371.0
LEVELS = [(12.0, "Severe"), (6.0, "High"), (2.5, "Medium"), (0.0, "Low")]


def _decay(created_at, now):
    age_h = max(0.0, (now - datetime.fromisoformat(created_at)).total_seconds() / 3600)
    return 0.5 ** (age_h / config.REPORT_HALF_LIFE_H)


def level(score):
    return next(name for th, name in LEVELS if score >= th)


def area_risk(reports, now=None, use_weather=True):
    """reports: dicts with lat, lon, created_at, severity, confidence, status, urgency."""
    now = now or datetime.now()
    pts = [r for r in reports if r["status"] == "verified" and r["lat"] is not None
           and r["severity"] != "no_flood"]
    if len(pts) < config.CLUSTER_MIN_REPORTS:
        return []
    coords = np.radians([[r["lat"], r["lon"]] for r in pts])
    labels = DBSCAN(eps=config.CLUSTER_RADIUS_KM / EARTH_KM, min_samples=config.CLUSTER_MIN_REPORTS,
                    metric="haversine", algorithm="ball_tree").fit_predict(coords)

    areas = []
    for lab in sorted(set(labels) - {-1}):
        members = [r for r, l in zip(pts, labels) if l == lab]
        base = sum(config.SEVERITY_WEIGHT[r["severity"]] * r["confidence"] * _decay(r["created_at"], now)
                   for r in members)
        lat = float(np.mean([r["lat"] for r in members]))
        lon = float(np.mean([r["lon"] for r in members]))
        fc = rain_forecast(lat, lon) if use_weather else None
        score = base * rain_factor(fc)
        worst = max(members, key=lambda r: config.SEVERITY_WEIGHT[r["severity"]])["severity"]
        areas.append({
            "cluster": int(lab), "lat": lat, "lon": lon, "n_reports": len(members),
            "worst_severity": worst,
            "urgent_reports": sum(r.get("urgency") == "high" for r in members),
            "base_score": round(base, 2), "rain_forecast": fc, "risk_score": round(score, 2),
            "risk_level": level(score),
        })
    return sorted(areas, key=lambda a: -a["risk_score"])


def alert_message(area):
    rain = ""
    if area["rain_forecast"]:
        rain = f" Hujan dijangka {area['rain_forecast']['rain_total_mm']} mm dalam 24 jam."
    return (f"AMARAN BANJIR ({area['risk_level']}): {area['n_reports']} laporan disahkan berhampiran "
            f"{area['lat']:.4f}, {area['lon']:.4f}. Paras paling teruk: {area['worst_severity']}.{rain} "
            f"Elakkan kawasan ini dan ikut arahan pihak berkuasa.\n"
            f"FLOOD ALERT ({area['risk_level']}): {area['n_reports']} verified reports near this area. "
            f"Worst level: {area['worst_severity']}. Avoid the area and follow official instructions.")
