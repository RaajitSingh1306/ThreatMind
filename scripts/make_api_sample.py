"""Generate `reports/api_sample.json` and patch the README sample payload block."""

import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

VAL = os.environ.get("VAL_PARQUET", "data/processed/val.parquet")
MODEL_DIR = os.environ.get("MODEL_DIR", "models")
README = os.environ.get("README_PATH", "README.md")
OUT = os.environ.get("OUT_JSON", "reports/api_sample.json")
os.environ["MODEL_DIR"] = MODEL_DIR
sys.path.insert(0, os.getcwd())

import pandas as pd
from fastapi.testclient import TestClient

from src.ml.pipeline import LABEL_NAMES, load_pipeline
from src.ml.train import get_feature_matrix
from src.preprocessing.feature_engineering import ENGINEERED_FEATURES
from src.serving.api import app

feature_names = json.loads((Path(MODEL_DIR) / "feature_names.json").read_text())
base_features = [col for col in feature_names if col not in ENGINEERED_FEATURES]
val_df = pd.read_parquet(VAL)
pipeline = load_pipeline(str(Path(MODEL_DIR) / "pipeline.joblib"))


def payload(row):
    """Extract raw base CICIDS2017 feature values from a DataFrame row."""
    return {col: float(row[col]) for col in base_features}


def api_vs_train(client, rows):
    """Compare /predict (raw fields in) with the training path (get_feature_matrix) per row."""
    agree, max_diff = 0, 0.0
    for _, row in rows.iterrows():
        response = client.post("/predict", json={"features": payload(row)})
        response.raise_for_status()
        body = response.json()
        X, _, _ = get_feature_matrix(pd.DataFrame([row]))
        proba = pipeline.predict_proba(X)[0]
        classes = list(pipeline.classes_)
        pred = classes[int(proba.argmax())]
        agree += int(pred == body["label_id"])
        max_diff = max(
            max_diff, abs(float(proba[classes.index(body["label_id"])]) - body["confidence"])
        )
    return agree, max_diff


with TestClient(app) as client:
    health = client.get("/health").json()
    sample_row = val_df[val_df["label"] == 2].iloc[0]
    req = {"features": payload(sample_row)}
    response = client.post("/predict", json=req)
    response.raise_for_status()
    sample = response.json()
    check = val_df.sample(min(20, len(val_df)), random_state=0)
    agree, max_diff = api_vs_train(client, check)

import importlib.metadata as importlib_metadata

record = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "environment": {
        "python": platform.python_version(),
        **{
            pkg: importlib_metadata.version(pkg)
            for pkg in ("scikit-learn", "xgboost", "lightgbm", "fastapi")
        },
    },
    "val_file": VAL,
    "val_row_index": int(sample_row.name),
    "true_label": LABEL_NAMES.get(int(sample_row["label"])),
    "health": health,
    "request": req,
    "response": sample,
    "parity": {
        "n_rows": int(len(check)),
        "label_agree": int(agree),
        "max_abs_confidence_diff": float(max_diff),
    },
}
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
Path(OUT).write_text(json.dumps(record, indent=2))

short = dict(list(req["features"].items())[:6])
payload_md = (
    "### Sample Payload (`POST /predict`)\n\n"
    "Send raw CICIDS2017 fields in CSV units (`flow_duration` is in microseconds). "
    "The API computes the 11 engineered features itself, and missing keys default to 0.0. "
    f"Below: validation row {record['val_row_index']} (true label: {record['true_label']}), "
    f"first 6 of {len(base_features)} fields. The full request and response are in `reports/api_sample.json`.\n\n"
    "```json\n" + json.dumps({"features": {**short, "...": "..."}}, indent=2) + "\n```\n\n"
    "### Sample Response (`POST /predict`)\n\n"
    f"Produced by `scripts/make_api_sample.py` on {record['timestamp_utc'][:10]} "
    "(real call through the FastAPI app, not hand-typed).\n\n"
    "```json\n" + json.dumps(sample, indent=2) + "\n```\n\n"
    f"Serving check: on {record['parity']['n_rows']} random validation rows, `/predict` agreed with the "
    f"training path on {record['parity']['label_agree']}/{record['parity']['n_rows']} labels "
    f"(max confidence difference {record['parity']['max_abs_confidence_diff']:.4f}).\n"
)

raw = Path(README).read_bytes().decode("utf-8")
newline_count = raw.count("\n")
crlf = newline_count > 0 and raw.count("\r\n") == newline_count
text = raw.replace("\r\n", "\n")
start_marker = "### Sample Payload (`POST /predict`)"
end_marker = "\n---\n\n## 12. Deployment"
if (
    text.count(start_marker) != 1
    or text.count(end_marker) != 1
    or text.index(start_marker) > text.index(end_marker)
):
    print("ERROR: missing or non-unique README anchors; README not written")
    sys.exit(1)
start_idx, end_idx = text.index(start_marker), text.index(end_marker)
updated_text = text[:start_idx] + payload_md + text[end_idx:]
if updated_text == text:
    print("ALREADY")
else:
    Path(README).write_bytes(
        (updated_text.replace("\n", "\r\n") if crlf else updated_text).encode("utf-8")
    )
    print("UPDATED README sample block")
print("parity:", record["parity"])
print("wrote", OUT)
