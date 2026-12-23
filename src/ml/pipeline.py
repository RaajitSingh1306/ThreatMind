"""
sklearn Pipeline with XGBoost + LightGBM ensemble for CICIDS2017 classification.

The pipeline handles:
- Median imputation of missing values
- Standard scaling
- XGBoost multi-class classifier (primary)
- LightGBM multi-class classifier (ensemble member)
- Soft-voting ensemble
- SHAP value computation on the XGBoost model
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap
import structlog
from sklearn.ensemble import VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

log = structlog.get_logger()

try:
    from lightgbm import LGBMClassifier

    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False
    log.warning("LightGBM not installed — using XGBoost only")


LABEL_NAMES = {
    0: "BENIGN",
    1: "DoS Hulk",
    2: "PortScan",
    3: "DDoS",
    4: "DoS GoldenEye",
    5: "FTP-Patator",
    6: "SSH-Patator",
    7: "DoS slowloris",
    8: "DoS Slowhttptest",
    9: "Bot",
    10: "Web Attack - Brute Force",
    11: "Web Attack - XSS",
    12: "Web Attack - SQL Injection",
    13: "Infiltration",
    14: "Heartbleed",
}


def build_pipeline(n_classes: int = 15, n_jobs: int = -1) -> Pipeline:
    """
    Build the full sklearn Pipeline:
      Imputer → Scaler → VotingClassifier(XGBoost [+ LightGBM])
    """
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=n_jobs,
        random_state=42,
        num_class=n_classes,
        objective="multi:softprob",
    )

    if _HAS_LGB:
        lgb = LGBMClassifier(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,  # stable config; default settings diverged on the 15-class data
            min_child_weight=1.0,
            n_jobs=n_jobs,
            random_state=42,
            verbose=-1,
        )
        classifier = VotingClassifier(
            estimators=[("xgb", xgb), ("lgb", lgb)],
            voting="soft",
            n_jobs=1,  # inner models already parallelise
        )
    else:
        classifier = xgb

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )
    return pipeline


def compute_capped_sample_weights(y: np.ndarray, max_ratio: float = 50.0) -> np.ndarray:
    """Inverse-frequency class sample weights capped at `max_ratio` to boost minority classes safely."""
    classes, counts = np.unique(y, return_counts=True)
    max_count = float(counts.max())
    class_weights = {
        int(class_id): float(min(max_ratio, np.sqrt(max_count / max(float(count), 1.0))))
        for class_id, count in zip(classes, counts, strict=True)
    }
    return np.array([class_weights[int(label_id)] for label_id in y], dtype=np.float32)


def select_served_estimator(
    pipeline: Pipeline,
    preferred: str = "lgb",
) -> tuple[Any, str]:
    """Return `(fitted_classifier, served_name)` for inference.

    Defaults to `lgb` when present in a VotingClassifier because LightGBM achieves higher
    validation Macro F1 (`0.897` vs `0.878` equal soft vote) at ~2x lower inference latency.
    Pass `preferred='soft_vote'` or `'xgb'` to override.
    """
    classifier = pipeline.named_steps["classifier"]
    if (
        preferred != "soft_vote"
        and hasattr(classifier, "named_estimators_")
        and preferred in classifier.named_estimators_
    ):
        return classifier.named_estimators_[preferred], preferred
    return classifier, "soft_vote" if hasattr(classifier, "named_estimators_") else "single"


def build_shap_explainer(pipeline: Pipeline, member: str = "lgb") -> Any:
    """Build the TreeExplainer once for the served tree estimator; reuse across requests."""
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "named_estimators_"):
        target = member if member in classifier.named_estimators_ else "xgb"
        return shap.TreeExplainer(classifier.named_estimators_[target])
    return shap.TreeExplainer(classifier)


def get_shap_top_features(
    pipeline: Pipeline,
    X_sample: np.ndarray,
    feature_names: list[str],
    top_n: int = 10,
    explainer: Any = None,
    class_index: int | None = None,
    X_transformed: np.ndarray | None = None,
    member: str = "lgb",
) -> list[dict[str, Any]]:
    """
    Compute SHAP values for a single sample using the served tree sub-model.
    Accepts pre-computed `X_transformed` to avoid redundant imputer+scaler passes.
    """
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "estimators_") and hasattr(classifier, "estimators"):
        name_to_fitted = {
            name: fitted
            for (name, _), fitted in zip(
                classifier.estimators, classifier.estimators_, strict=False
            )
        }
        tree_model = name_to_fitted.get(member) or name_to_fitted["xgb"]
    else:
        tree_model = classifier

    if X_transformed is None:
        X_transformed = pipeline[:-1].transform(X_sample)

    if explainer is None:
        explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(X_transformed)

    # Newer SHAP (>=0.44) returns ndarray of shape:
    #   (n_samples, n_features) for binary
    #   (n_samples, n_features, n_classes) for multi-class
    # Older SHAP returns a list of per-class arrays.
    shap_array = np.array(shap_values) if not isinstance(shap_values, np.ndarray) else shap_values
    if shap_array.ndim == 3 and class_index is not None:
        mean_shap_1d = shap_array[0, :, class_index]  # signed SHAP for the predicted class
    elif shap_array.ndim == 3:
        # (n_samples, n_features, n_classes) → signed SHAP for class 1 (ATTACK) when binary, else mean |shap|
        if shap_array.shape[-1] == 2:
            mean_shap_1d = shap_array[0, :, 1]
        else:
            mean_shap_1d = np.mean(np.abs(shap_array[0]), axis=-1)
    elif shap_array.ndim == 2:
        # Binary classifier: preserve signed log-odds contribution toward class 1 (ATTACK)
        mean_shap_1d = shap_array[0]
    elif isinstance(shap_values, (list, tuple)) and len(shap_values) == 2:
        # Older SHAP list API for binary classifiers: index 1 is positive class (ATTACK)
        idx = class_index if class_index is not None else 1
        mean_shap_1d = np.asarray(shap_values[idx])[0]
    else:
        shap_stack = np.stack([np.abs(class_shap[0]) for class_shap in shap_values], axis=-1)
        mean_shap_1d = np.mean(shap_stack, axis=-1)

    assert mean_shap_1d.ndim == 1, f"Expected 1D mean_shap, got shape {mean_shap_1d.shape}"
    sorted_indices = list(np.argsort(np.abs(mean_shap_1d))[::-1][:top_n])

    return [
        {
            "feature": feature_names[int(feature_index)],
            "value": float(X_sample[0, int(feature_index)]),
            "shap": round(float(mean_shap_1d[int(feature_index)]), 4),
        }
        for feature_index in sorted_indices
    ]


def save_pipeline(pipeline: Pipeline, path: str) -> None:
    """Serialize a fitted sklearn pipeline to disk using joblib."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    log.info("Saved pipeline", path=path)


def load_pipeline(path: str) -> Pipeline:
    """Load a serialized sklearn pipeline from disk using joblib."""
    pipeline = joblib.load(path)
    log.info("Loaded pipeline", path=path)
    return pipeline
