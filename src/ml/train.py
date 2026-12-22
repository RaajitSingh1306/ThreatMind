"""
MLflow experiment entry point for ThreatMind.

Usage:
    python src/ml/train.py --experiment-name threatmind-v1

Trains:
  1. sklearn Pipeline (XGBoost + LightGBM) on full CICIDS2017 features
  2. PyTorch Autoencoder on BENIGN-only samples

Logs all metrics, params, and artifacts to MLflow.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import structlog
from dotenv import load_dotenv

load_dotenv()
log = structlog.get_logger()

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from monitoring.drift_detector import DriftDetector  # noqa: E402
from src.ml.autoencoder import AnomalyDetector  # noqa: E402
from src.ml.evaluation import evaluate_anomaly_detector, evaluate_classifier  # noqa: E402
from src.ml.pipeline import (  # noqa: E402
    LABEL_NAMES,
    build_pipeline,
    compute_capped_sample_weights,
    save_pipeline,
)
from src.preprocessing.feature_engineering import (  # noqa: E402
    ENGINEERED_FEATURES,
    add_flow_features,
)
from src.preprocessing.spark_transforms import FEATURE_COLS  # noqa: E402


def load_data(processed_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load preprocessed train and validation Parquet splits from disk."""
    train = pd.read_parquet(Path(processed_dir) / "train.parquet")
    val = pd.read_parquet(Path(processed_dir) / "val.parquet")
    log.info("Data loaded", train_rows=len(train), val_rows=len(val))
    return train, val


def get_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute engineered flow features and return `(X, y, feature_names)`."""
    df = add_flow_features(df)
    base_features = [col for col in FEATURE_COLS if col in df.columns]
    eng_features = [col for col in ENGINEERED_FEATURES if col in df.columns]
    all_features = base_features + eng_features
    X = df[all_features].values.astype(np.float32)
    y = df["label"].values.astype(int)
    return X, y, all_features


def _env_versions() -> dict:
    """Collect Python, platform, and core ML library versions for the run record."""
    import importlib.metadata as importlib_metadata

    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "torch", "shap"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _json_default(obj):
    """JSON serializer fallback for NumPy scalars and other non-native objects."""
    return obj.item() if hasattr(obj, "item") else str(obj)


def _label_counts(y: np.ndarray) -> dict:
    """Return a `{label_id: count}` mapping for an integer label array."""
    values, counts = np.unique(y, return_counts=True)
    return {int(value): int(count) for value, count in zip(values, counts, strict=True)}


def train(
    processed_dir: str = "data/processed",
    model_dir: str = "models",
    experiment_name: str = "threatmind-v1",
    autoencoder_epochs: int = 15,
    sample_rows: int = 0,
) -> None:
    """Train the classifier ensemble and benign-only autoencoder, logging runs to MLflow."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db"))
    mlflow.set_experiment(experiment_name)

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    import torch  # noqa: PLC0415

    torch.manual_seed(SEED)

    train_df, val_df = load_data(processed_dir)
    if sample_rows:  # smoke-test mode: cap rows per class, keep every class
        cap = max(1, sample_rows // 15)
        train_df = pd.concat(
            [
                group_df.sample(min(len(group_df), cap), random_state=SEED)
                for _, group_df in train_df.groupby("label")
            ]
        )
        val_df = pd.concat(
            [
                group_df.sample(min(len(group_df), cap), random_state=SEED)
                for _, group_df in val_df.groupby("label")
            ]
        )
        log.warning("SMOKE MODE: sampled data, do not quote these results", sample_rows=sample_rows)
    X_train, y_train, feature_names = get_feature_matrix(train_df)
    X_val, y_val, _ = get_feature_matrix(val_df)

    n_classes = len(np.unique(y_train))
    log.info(
        "Training",
        n_train=len(X_train),
        n_val=len(X_val),
        n_classes=n_classes,
        n_features=len(feature_names),
    )

    # ── 1. XGBoost + LGB Pipeline ─────────────────────────────────────────────
    with mlflow.start_run(run_name="xgb_lgb_pipeline"):
        mlflow.log_param("n_classes", n_classes)
        mlflow.log_param("n_features", len(feature_names))

        pipeline = build_pipeline(n_classes=n_classes)
        sample_weights = compute_capped_sample_weights(y_train, max_ratio=50.0)
        log.info("Fitting sklearn pipeline with capped inverse-frequency sample weights...")
        pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)

        y_proba = pipeline.predict_proba(X_val)
        classifier_classes = pipeline.classes_
        y_pred = classifier_classes[np.argmax(y_proba, axis=1)]

        # Persist drift baseline from validation probabilities
        drift_detector = DriftDetector.from_training_data(y_proba)
        drift_detector.save(str(Path(model_dir) / "drift_baseline.json"))

        metrics = evaluate_classifier(y_val, y_pred, y_proba, LABEL_NAMES, output_dir="reports")

        from sklearn.metrics import classification_report, f1_score  # noqa: PLC0415

        clf_classes = [int(c) for c in pipeline.classes_]
        clf_names = [LABEL_NAMES.get(c, str(c)) for c in clf_classes]
        record_clf = {
            "classes": dict(zip(clf_classes, clf_names, strict=True)),
            "f1_macro": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_val, y_pred, average="weighted", zero_division=0)),
            "per_class": classification_report(
                y_val,
                y_pred,
                labels=clf_classes,
                target_names=clf_names,
                output_dict=True,
                zero_division=0,
            ),
        }
        # Sub-model health check: a broken member silently drags the soft vote down
        classifier_step = pipeline.named_steps["classifier"]
        member_f1 = {}
        if hasattr(classifier_step, "named_estimators_"):
            X_val_scaled_step = pipeline[:-1].transform(X_val)
            for member_name, estimator in classifier_step.named_estimators_.items():
                member_pred = classifier_step.classes_[
                    estimator.predict_proba(X_val_scaled_step).argmax(1)
                ]
                member_f1[member_name] = float(
                    f1_score(y_val, member_pred, average="macro", zero_division=0)
                )
            if record_clf["f1_macro"] < max(member_f1.values()) - 0.05:
                log.warning(
                    "Ensemble worse than its best member",
                    ensemble=record_clf["f1_macro"],
                    members=member_f1,
                )
        record_clf["member_f1_macro"] = member_f1
        best_member = "soft_vote"
        if member_f1:
            top_name, top_val = max(member_f1.items(), key=lambda kv: kv[1])
            if top_val > record_clf["f1_macro"]:
                best_member = top_name
        record_clf["best_served_member"] = best_member

        mlflow.log_metrics(
            {
                "roc_auc_macro": float(metrics["roc_auc_macro"]),
                "auc_pr_macro": float(metrics["auc_pr_macro"]),
                "f1_macro": float(metrics["f1_macro"]),
            }
        )
        mlflow.log_artifact("reports/classification_report.txt")

        pipeline_path = Path(model_dir) / "pipeline.joblib"
        save_pipeline(pipeline, str(pipeline_path))
        mlflow.sklearn.log_model(
            pipeline,
            "pipeline",
            registered_model_name="ThreatMind-Classifier",
            serialization_format="cloudpickle",
        )

        # Save feature names for inference
        feat_path = Path(model_dir) / "feature_names.json"
        feat_path.parent.mkdir(parents=True, exist_ok=True)
        feat_path.write_text(json.dumps(feature_names))
        mlflow.log_artifact(str(feat_path))

    # ── 2. Autoencoder ────────────────────────────────────────────────────────
    with mlflow.start_run(run_name="autoencoder"):
        # Train on BENIGN only
        prep = pipeline[:-1]  # imputer + scaler, the same transform the API applies
        benign_mask = y_train == 0
        X_benign = prep.transform(X_train[benign_mask]).astype(np.float32)
        log.info("Training autoencoder on benign samples", n=len(X_benign))

        detector = AnomalyDetector(input_dim=X_benign.shape[1])
        mlflow.log_param("latent_dim", 64)
        mlflow.log_param("epochs", autoencoder_epochs)
        mlflow.log_param("threshold_percentile", 95)

        losses = detector.fit(X_benign, epochs=autoencoder_epochs)
        for i, loss in enumerate(losses):
            mlflow.log_metric("train_loss", loss, step=i)

        # Evaluate on val: anomaly = non-BENIGN
        y_binary = (y_val != 0).astype(int)
        X_val_scaled = prep.transform(X_val).astype(np.float32)
        scores = detector.anomaly_score(X_val_scaled)
        ae_metrics = evaluate_anomaly_detector(y_binary, scores, output_dir="reports")

        # Metrics at the threshold actually deployed (95th pct of benign train error)
        flags, _ = detector.predict_anomaly(X_val_scaled)
        tp = int(((flags == 1) & (y_binary == 1)).sum())
        fp = int(((flags == 1) & (y_binary == 0)).sum())
        fn = int(((flags == 0) & (y_binary == 1)).sum())
        p95_precision = tp / max(tp + fp, 1)
        p95_recall = tp / max(tp + fn, 1)
        p95_f1 = 2 * p95_precision * p95_recall / max(p95_precision + p95_recall, 1e-12)
        attack_share = float(y_binary.mean())

        mlflow.log_metrics({"roc_auc": ae_metrics["roc_auc"], "best_f1": ae_metrics["best_f1"]})
        mlflow.log_artifact("reports/anomaly_pr_curve.png")

        ae_path = Path(model_dir) / "autoencoder.pt"
        detector.save(str(ae_path))
        mlflow.log_artifact(str(ae_path))

    record = {
        "seed": SEED,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": _env_versions(),
        "data": {
            "dir": processed_dir,
            "files": {
                parquet_path.name: {
                    "bytes": parquet_path.stat().st_size,
                    "modified_utc": datetime.fromtimestamp(
                        parquet_path.stat().st_mtime, timezone.utc
                    ).isoformat(timespec="seconds"),
                }
                for parquet_path in sorted(Path(processed_dir).glob("*.parquet"))
            },
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_features": len(feature_names),
            "train_label_counts": _label_counts(y_train),
            "val_label_counts": _label_counts(y_val),
            "split": "random 80/20 shuffle, random_state=42, no de-duplication",
            "sample_rows": sample_rows,
        },
        "classifier": record_clf,
        "autoencoder": {
            "input": "imputer+scaler output (benign-only fit)",
            "epochs": autoencoder_epochs,
            "threshold_percentile": 95,
            "threshold_value": detector.threshold,
            "roc_auc": float(ae_metrics["roc_auc"]),
            "best_f1_val_tuned": float(ae_metrics["best_f1"]),
            "f1_at_deployed_threshold": float(p95_f1),
            "precision_at_deployed_threshold": float(p95_precision),
            "recall_at_deployed_threshold": float(p95_recall),
            "flag_all_baseline_f1": 2 * attack_share / (1 + attack_share),
            "attack_share_val": attack_share,
        },
    }
    record_path = Path("reports") / "run_record.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2, default=_json_default))
    log.info("Run record written", path=str(record_path))

    log.info("Training complete. All artifacts saved.", model_dir=model_dir)


def main() -> None:
    """CLI entry point for ThreatMind model training."""
    parser = argparse.ArgumentParser(description="ThreatMind model training")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--experiment-name", default="threatmind-v1")
    parser.add_argument("--ae-epochs", type=int, default=15)
    parser.add_argument("--sample-rows", type=int, default=0, help="smoke test: cap rows")
    args = parser.parse_args()

    train(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        experiment_name=args.experiment_name,
        autoencoder_epochs=args.ae_epochs,
        sample_rows=args.sample_rows,
    )


if __name__ == "__main__":
    main()
