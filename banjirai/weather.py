"""Rainfall forecast from Open-Meteo (free, no API key). Used as a forward-looking risk input."""
import requests

URL = "https://api.open-meteo.com/v1/forecast"


def rain_forecast(lat, lon, hours=24, timeout=10):
    """Total forecast rain (mm) and max hourly rain (mm) for the next `hours`. None if offline."""
    try:
        r = requests.get(URL, params={
            "latitude": lat, "longitude": lon, "hourly": "precipitation",
            "forecast_days": 2, "timezone": "Asia/Kuala_Lumpur"}, timeout=timeout)
        r.raise_for_status()
        rain = r.json()["hourly"]["precipitation"][:hours]
        return {"rain_total_mm": round(sum(rain), 1), "rain_max_hourly_mm": max(rain)}
    except Exception:
        return None


def rain_factor(forecast):
    """Map forecast rain to a multiplier 1.0 to 2.0.

    These thresholds are starting values only. Set them to MetMalaysia / JPS warning
    criteria for your area before real use.
    """
    if not forecast:
        return 1.0
    total = forecast["rain_total_mm"]
    if total >= 150:
        return 2.0
    if total >= 60:
        return 1.6
    if total >= 20:
        return 1.25
    return 1.0
