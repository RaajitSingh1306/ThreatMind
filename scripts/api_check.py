import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json, os, platform, time
import numpy as np, pandas as pd
from fastapi.testclient import TestClient
from src.preprocessing.spark_transforms import FEATURE_COLS
from src.serving.api import app

v = pd.read_parquet("data/processed/val.parquet")
out = {"python": platform.python_version(), "note": "raw CICIDS fields only; engineered features computed by the API", "cases": []}
with TestClient(app) as c:
    out["health"] = c.get("/health").json()
    for lab in (0, 1, 2, 10, 13):  # BENIGN, DoS Hulk, PortScan, Web BruteForce, Infiltration
        row = v[v.label == lab].sample(1, random_state=42).iloc[0]
        feats = {k: float(row[k]) for k in FEATURE_COLS}
        t = time.perf_counter()
        r = c.post("/predict", json={"features": feats})
        ms = (time.perf_counter() - t) * 1000
        j = r.json()
        out["cases"].append({"true_label": int(lab), "status": r.status_code, "pred": j.get("prediction"),
                             "confidence": j.get("confidence"), "anomaly_score": j.get("anomaly_score"),
                             "is_anomaly": j.get("is_anomaly"),
                             "top_shap": [s["feature"] for s in j.get("shap_top_features", [])[:3]], "ms": round(ms, 1)})
    lat = []
    for _ in range(30):
        t = time.perf_counter()
        c.post("/predict", json={"features": feats})
        lat.append((time.perf_counter() - t) * 1000)
    out["latency_ms"] = {"n": len(lat), "p50": round(float(np.percentile(lat, 50)), 1),
                         "p95": round(float(np.percentile(lat, 95)), 1)}
os.makedirs("reports", exist_ok=True)
with open("reports/api_check.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
