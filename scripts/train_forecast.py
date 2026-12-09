"""Train and evaluate the next-day flood forecasting model.

    python scripts/train_forecast.py --csv data/stations.csv

Uses a time-based split (last 20% of dates = test), so the model never sees the future.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from banjirai import config, forecast  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=str(config.ROOT / "models" / "forecast.joblib"))
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()

    f = forecast.build_features(pd.read_csv(a.csv)).dropna(subset=["target"])
    cut = f["date"].quantile(0.8)
    tr, te = f[f["date"] <= cut], f[f["date"] > cut]
    model = forecast.train(tr)

    p = model.predict_proba(te[forecast.FEATURES])[:, 1]
    y = te["target"].astype(int)
    m = {
        "train_rows": len(tr), "test_rows": len(te), "test_flood_rate": round(float(y.mean()), 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        f"f1_at_{a.threshold}": round(f1_score(y, p >= a.threshold), 4),
        "brier": round(brier_score_loss(y, p), 4),
    }
    print(json.dumps(m, indent=2))

    forecast.save(forecast.train(f), a.out)  # refit on all data for deployment
    Path(a.out).with_suffix(".metrics.json").write_text(json.dumps(m, indent=2))
    print(f"Saved forecast model to {a.out}")


if __name__ == "__main__":
    main()
