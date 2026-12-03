import json, os, sys, platform
from datetime import datetime, timezone
from pathlib import Path

VAL = os.environ.get("VAL_PARQUET", "data/processed/val.parquet")
MODEL_DIR = os.environ.get("MODEL_DIR", "models")
README = os.environ.get("README_PATH", "README.md")
OUT = os.environ.get("OUT_JSON", "reports/api_sample.json")
os.environ["MODEL_DIR"] = MODEL_DIR
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.ml.pipeline import LABEL_NAMES, load_pipeline
from src.ml.train import get_feature_matrix
from src.preprocessing.feature_engineering import ENGINEERED_FEATURES
from src.serving.api import app

names = json.loads((Path(MODEL_DIR) / "feature_names.json").read_text())
base = [f for f in names if f not in ENGINEERED_FEATURES]
val = pd.read_parquet(VAL)
pipe = load_pipeline(str(Path(MODEL_DIR) / "pipeline.joblib"))

def payload(row):
    return {f: float(row[f]) for f in base}

def api_vs_train(client, rows):
    """Compare /predict (raw fields in) with the training path (get_feature_matrix) per row."""
    agree, maxdiff = 0, 0.0
    for _, r in rows.iterrows():
        resp = client.post("/predict", json={"features": payload(r)})
        resp.raise_for_status()
        j = resp.json()
        X, _, _ = get_feature_matrix(pd.DataFrame([r]))
        proba = pipe.predict_proba(X)[0]
        classes = list(pipe.classes_)
        pred = classes[int(proba.argmax())]
        agree += int(pred == j["label_id"])
        maxdiff = max(maxdiff, abs(float(proba[classes.index(j["label_id"])]) - j["confidence"]))
    return agree, maxdiff

with TestClient(app) as client:
    health = client.get("/health").json()
    sample_row = val[val["label"] == 2].iloc[0]
    req = {"features": payload(sample_row)}
    resp = client.post("/predict", json=req)
    resp.raise_for_status()
    sample = resp.json()
    check = val.sample(min(20, len(val)), random_state=0)
    agree, maxdiff = api_vs_train(client, check)

import importlib.metadata as md
rec = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "environment": {"python": platform.python_version(),
                    **{p: md.version(p) for p in ("scikit-learn", "xgboost", "lightgbm", "fastapi")}},
    "val_file": VAL, "val_row_index": int(sample_row.name),
    "true_label": LABEL_NAMES.get(int(sample_row["label"])),
    "health": health, "request": req, "response": sample,
    "parity": {"n_rows": int(len(check)), "label_agree": int(agree),
               "max_abs_confidence_diff": float(maxdiff)},
}
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
Path(OUT).write_text(json.dumps(rec, indent=2))

short = dict(list(req["features"].items())[:6])
payload_md = (
    "### Sample Payload (`POST /predict`)\n\n"
    "Send raw CICIDS2017 fields in CSV units (`flow_duration` is in microseconds). "
    "The API computes the 11 engineered features itself, and missing keys default to 0.0. "
    f"Below: validation row {rec['val_row_index']} (true label: {rec['true_label']}), "
    f"first 6 of {len(base)} fields. The full request and response are in `reports/api_sample.json`.\n\n"
    "```json\n" + json.dumps({"features": {**short, "...": "..."}}, indent=2) + "\n```\n\n"
    "### Sample Response (`POST /predict`)\n\n"
    f"Produced by `scripts/make_api_sample.py` on {rec['timestamp_utc'][:10]} "
    "(real call through the FastAPI app, not hand-typed).\n\n"
    "```json\n" + json.dumps(sample, indent=2) + "\n```\n\n"
    f"Serving check: on {rec['parity']['n_rows']} random validation rows, `/predict` agreed with the "
    f"training path on {rec['parity']['label_agree']}/{rec['parity']['n_rows']} labels "
    f"(max confidence difference {rec['parity']['max_abs_confidence_diff']:.4f}).\n"
)

raw = Path(README).read_bytes().decode("utf-8")
nl = raw.count("\n")
crlf = nl > 0 and raw.count("\r\n") == nl
text = raw.replace("\r\n", "\n")
S = "### Sample Payload (`POST /predict`)"
E = "\n---\n\n## 12. Deployment"
if text.count(S) != 1 or text.count(E) != 1 or text.index(S) > text.index(E):
    print("MISSING / NOT-UNIQUE anchors; README not written")
    sys.exit(1)
a, b = text.index(S), text.index(E)
new = text[:a] + payload_md + text[b:]
if new == text:
    print("ALREADY")
else:
    Path(README).write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))
    print("PATCHED README sample block")
print("parity:", rec["parity"])
print("wrote", OUT)
