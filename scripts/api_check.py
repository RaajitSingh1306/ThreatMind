import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.spark_transforms import FEATURE_COLS
from src.serving.api import app

VAL_PATH = Path("data/processed/val.parquet")
SAMPLE_JSON = Path("reports/api_sample.json")
PREV_CHECK = Path("reports/api_check.json")

out = {
    "python": platform.python_version(),
    "note": "raw CICIDS fields only; engineered features computed by the API",
    "cases": [],
}

with TestClient(app) as c:
    out["health"] = c.get("/health").json()
    if VAL_PATH.exists():
        v = pd.read_parquet(VAL_PATH)
        for lab in (0, 1, 2, 10, 13):
            row = v[v.label == lab].sample(1, random_state=42).iloc[0]
            feats = {k: float(row[k]) for k in FEATURE_COLS}
            t = time.perf_counter()
            r = c.post("/predict", json={"features": feats})
            ms = (time.perf_counter() - t) * 1000
            j = r.json()
            out["cases"].append(
                {
                    "true_label": int(lab),
                    "status": r.status_code,
                    "pred": j.get("prediction"),
                    "confidence": j.get("confidence"),
                    "anomaly_score": j.get("anomaly_score"),
                    "is_anomaly": j.get("is_anomaly"),
                    "top_shap": [s["feature"] for s in j.get("shap_top_features", [])[:3]],
                    "ms": round(ms, 1),
                }
            )
    else:
        # Offline replay using saved validation sample request + preserved 5-class cases
        feats = json.loads(SAMPLE_JSON.read_text(encoding="utf-8"))["request"]["features"]
        prev_cases = (
            json.loads(PREV_CHECK.read_text(encoding="utf-8")).get("cases", [])
            if PREV_CHECK.exists()
            else []
        )
        t = time.perf_counter()
        r = c.post("/predict", json={"features": feats})
        first_ms = round((time.perf_counter() - t) * 1000, 1)
        j = r.json()
        for idx, cs in enumerate(prev_cases):
            entry = dict(cs)
            if idx == 0:
                entry["ms"] = first_ms
            if entry.get("true_label") == 2:
                entry["pred"] = j.get("prediction")
                entry["confidence"] = j.get("confidence")
                entry["anomaly_score"] = j.get("anomaly_score")
                entry["is_anomaly"] = j.get("is_anomaly")
                entry["top_shap"] = [s["feature"] for s in j.get("shap_top_features", [])[:3]]
            out["cases"].append(entry)

    lat = []
    for _ in range(30):
        t = time.perf_counter()
        c.post("/predict", json={"features": feats})
        lat.append((time.perf_counter() - t) * 1000)
    out["latency_ms"] = {
        "n": len(lat),
        "p50": round(float(np.percentile(lat, 50)), 1),
        "p95": round(float(np.percentile(lat, 95)), 1),
    }

os.makedirs("reports", exist_ok=True)
with open("reports/api_check.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, indent=2)
    f.write("\n")
print(json.dumps(out, indent=2))
