"""Next-day flood prediction per station from rainfall and river level history.

Input CSV (one row per station per day):
    date, station, rain_mm, river_level_m, flood
    flood = 1 if a flood was recorded at/near the station that day, else 0.
Sources: JPS Public InfoBanjir station history (request from JPS), MetMalaysia rainfall,
NADMA flood event records for labels.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES = [
    "rain_mm", "rain_lag1", "rain_lag2", "rain_sum3", "rain_sum7",
    "level", "level_lag1", "level_change1", "level_change3", "level_max7",
    "month_sin", "month_cos",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["station", "date"])
    g = df.groupby("station")
    df["level"] = df["river_level_m"]
    df["rain_lag1"] = g["rain_mm"].shift(1)
    df["rain_lag2"] = g["rain_mm"].shift(2)
    df["rain_sum3"] = g["rain_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["rain_sum7"] = g["rain_mm"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["level_lag1"] = g["river_level_m"].shift(1)
    df["level_change1"] = df["level"] - df["level_lag1"]
    df["level_change3"] = df["level"] - g["river_level_m"].shift(3)
    df["level_max7"] = g["river_level_m"].transform(lambda s: s.rolling(7, min_periods=1).max())
    m = df["date"].dt.month
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    if "flood" in df:
        df["target"] = g["flood"].shift(-1)  # predict TOMORROW
    return df


def train(df_feat: pd.DataFrame):
    d = df_feat.dropna(subset=["target"])
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                           class_weight="balanced", random_state=0)
    model.fit(d[FEATURES], d["target"].astype(int))
    return model


def save(model, path):
    joblib.dump({"model": model, "features": FEATURES}, path)


def load(path):
    return joblib.load(path)["model"]


def predict_latest(model, df_raw: pd.DataFrame):
    """Probability of flood tomorrow for each station, using its latest row."""
    f = build_features(df_raw)
    latest = f.groupby("station").tail(1)
    p = model.predict_proba(latest[FEATURES])[:, 1]
    return latest[["station", "date"]].assign(p_flood_tomorrow=np.round(p, 3))
