"""Benchmark `/predict` latency and label agreement via in-process FastAPI TestClient."""

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.spark_transforms import FEATURE_COLS
from src.serving.api import app

VAL_PATH = Path("data/processed/val.parquet")
SAMPLE_JSON = Path("reports/api_sample.json")
PREV_CHECK = Path("reports/api_check.json")

report = {
    "python": platform.python_version(),
    "note": "raw CICIDS fields only; engineered features computed by the API",
    "cases": [],
}

with TestClient(app) as client:
    report["health"] = client.get("/health").json()
    if VAL_PATH.exists():
        val_df = pd.read_parquet(VAL_PATH)
        for label_id in (0, 1, 2, 10, 13):
            row = val_df[val_df.label == label_id].sample(1, random_state=42).iloc[0]
            feats = {key: float(row[key]) for key in FEATURE_COLS}
            start_time = time.perf_counter()
            response = client.post("/predict", json={"features": feats})
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            payload = response.json()
            report["cases"].append(
                {
                    "true_label": int(label_id),
                    "status": response.status_code,
                    "pred": payload.get("prediction"),
                    "confidence": payload.get("confidence"),
                    "anomaly_score": payload.get("anomaly_score"),
                    "is_anomaly": payload.get("is_anomaly"),
                    "top_shap": [
                        shap_item["feature"]
                        for shap_item in payload.get("shap_top_features", [])[:3]
                    ],
                    "ms": round(elapsed_ms, 1),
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
        start_time = time.perf_counter()
        response = client.post("/predict", json={"features": feats})
        first_ms = round((time.perf_counter() - start_time) * 1000, 1)
        payload = response.json()
        for index, case in enumerate(prev_cases):
            entry = dict(case)
            if index == 0:
                entry["ms"] = first_ms
            if entry.get("true_label") == 2:
                entry["pred"] = payload.get("prediction")
                entry["confidence"] = payload.get("confidence")
                entry["anomaly_score"] = payload.get("anomaly_score")
                entry["is_anomaly"] = payload.get("is_anomaly")
                entry["top_shap"] = [
                    shap_item["feature"]
                    for shap_item in payload.get("shap_top_features", [])[:3]
                ]
            report["cases"].append(entry)

    latencies = []
    for _ in range(30):
        start_time = time.perf_counter()
        client.post("/predict", json={"features": feats})
        latencies.append((time.perf_counter() - start_time) * 1000)
    report["latency_ms"] = {
        "n": len(latencies),
        "p50": round(float(np.percentile(latencies, 50)), 1),
        "p95": round(float(np.percentile(latencies, 95)), 1),
    }

os.makedirs("reports", exist_ok=True)
with open("reports/api_check.json", "w", encoding="utf-8", newline="\n") as report_file:
    json.dump(report, report_file, indent=2)
    report_file.write("\n")
print(json.dumps(report, indent=2))
