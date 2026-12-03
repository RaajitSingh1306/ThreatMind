import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
from src.ml.train import get_feature_matrix
from src.ml.pipeline import LABEL_NAMES
from src.ml.autoencoder import AnomalyDetector

v = pd.read_parquet("data/processed/val.parquet")
X, y, _ = get_feature_matrix(v)
pipe = joblib.load("models/pipeline.joblib")
Xs = pipe[:-1].transform(X).astype(np.float32)
det = AnomalyDetector.load("models/autoencoder.pt")
flags, err = det.predict_anomaly(Xs)
ben = err[y == 0]
rows = []
for c in sorted(set(y.tolist())):
    m = y == c
    if c == 0:
        auc = float("nan")
    else:
        auc = roc_auc_score(np.r_[np.zeros(len(ben)), np.ones(int(m.sum()))], np.r_[ben, err[m]])
    rows.append({"label": c, "name": LABEL_NAMES.get(c, str(c)), "n": int(m.sum()),
                 "flag_rate": round(float(flags[m].mean()), 4), "auc_vs_benign": round(float(auc), 4)})
df = pd.DataFrame(rows)
os.makedirs("reports", exist_ok=True)
df.to_csv("reports/ae_per_class.csv", index=False)
print(df.to_string(index=False))
print("BENIGN row flag_rate = false-positive rate at the deployed threshold")
