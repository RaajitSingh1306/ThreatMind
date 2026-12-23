"""Evaluate the trained Autoencoder's detection rate and AUC per CICIDS2017 class."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.ml.autoencoder import AnomalyDetector
from src.ml.pipeline import LABEL_NAMES
from src.ml.train import get_feature_matrix

val_df = pd.read_parquet("data/processed/val.parquet")
X, y, _ = get_feature_matrix(val_df)
pipeline = joblib.load("models/pipeline.joblib")
X_scaled = pipeline[:-1].transform(X).astype(np.float32)
detector = AnomalyDetector.load("models/autoencoder.pt")
flags, errors = detector.predict_anomaly(X_scaled)
benign_errors = errors[y == 0]
rows = []
for class_id in sorted(set(y.tolist())):
    class_mask = y == class_id
    if class_id == 0:
        auc = float("nan")
    else:
        auc = roc_auc_score(
            np.r_[np.zeros(len(benign_errors)), np.ones(int(class_mask.sum()))],
            np.r_[benign_errors, errors[class_mask]],
        )
    rows.append(
        {
            "label": class_id,
            "name": LABEL_NAMES.get(class_id, str(class_id)),
            "n": int(class_mask.sum()),
            "flag_rate": round(float(flags[class_mask].mean()), 4),
            "auc_vs_benign": round(float(auc), 4),
        }
    )
df = pd.DataFrame(rows)
os.makedirs("reports", exist_ok=True)
df.to_csv("reports/ae_per_class.csv", index=False)
print(df.to_string(index=False))
print("BENIGN row flag_rate = false-positive rate at the deployed threshold")
