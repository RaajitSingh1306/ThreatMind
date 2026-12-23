"""Honest retrain of ThreatMind on deduplicated CICIDS2017 without destination_port.

Splits:
  1. Headline (day-based, unseen attacks): train Mon-Thu, test Fri, binary attack vs benign.
  2. Secondary (70/30 within-day row order): per-class scores over classes with >= 20 rows
     on both sides; classes missing/under-represented on either side are listed and excluded
     from macro F1.

Outputs:
  - models/pipeline.joblib, models/autoencoder.pt, models/feature_names.json
  - reports/honest_retrain.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.autoencoder import AnomalyDetector  # noqa: E402
from src.preprocessing.feature_engineering import add_flow_features  # noqa: E402
from src.preprocessing.spark_transforms import (  # noqa: E402
    LABEL_MAP,
    _clean_df,
    _load_csv,
    deduplicate_cicids,
)

INV_LABEL = {v: k for k, v in LABEL_MAP.items()}
DATA_DIR = ROOT / "data"
MIN_CLASS_PER_SIDE = 20
SEED = 42


def load_all_dedup() -> tuple[pd.DataFrame, list[str], dict]:
    frames = []
    per_file = {}
    for csv_path in sorted(DATA_DIR.glob("*.csv")):
        raw = _load_csv(csv_path)
        n_raw = len(raw)
        cleaned = _clean_df(raw)
        cleaned["__file__"] = csv_path.name
        cleaned["__day__"] = csv_path.name.split("-")[0]
        cleaned["__row_pos__"] = np.arange(len(cleaned), dtype=np.int64)
        per_file[csv_path.name] = {"raw_rows": int(n_raw), "clean_rows": int(len(cleaned))}
        frames.append(cleaned)
        print(f"Loaded {csv_path.name}: raw={n_raw} clean={len(cleaned)}", flush=True)

    combined = pd.concat(frames, ignore_index=True)
    n_before_dedup = len(combined)
    # Deduplicate across the full dataset (keeping first occurrence preserves within-file order)
    combined = deduplicate_cicids(combined, drop_redundant_cols=True)
    n_after_dedup = len(combined)

    # Restore original file + within-file ordering
    combined = combined.sort_values(["__file__", "__row_pos__"]).reset_index(drop=True)

    # Drop destination_port to avoid port-memorization leakage
    if "destination_port" in combined.columns:
        combined = combined.drop(columns=["destination_port"])

    # Engineer derived flow features
    combined = add_flow_features(combined)

    meta_cols = {"label", "label_str", "__file__", "__day__", "__row_pos__"}
    feat_cols = [c for c in combined.columns if c not in meta_cols]

    # Replace any inf introduced by derived features
    combined[feat_cols] = combined[feat_cols].replace([np.inf, -np.inf], np.nan)

    info = {
        "rows_clean_before_dedup": int(n_before_dedup),
        "rows_after_dedup": int(n_after_dedup),
        "duplicates_or_conflicts_removed": int(n_before_dedup - n_after_dedup),
        "n_features": len(feat_cols),
        "dropped_features": ["destination_port", "fwd_header_len2", "zero_variance_bulk_flag_cols"],
        "per_file": per_file,
    }
    print(f"Dedup done: {n_before_dedup} -> {n_after_dedup} (removed {n_before_dedup - n_after_dedup}), n_features={len(feat_cols)}", flush=True)
    return combined, feat_cols, info


def make_lgb(binary: bool = False) -> Pipeline:
    params = dict(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=100_000,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
    if binary:
        clf = LGBMClassifier(objective="binary", **params)
    else:
        clf = LGBMClassifier(objective="multiclass", **params)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", clf),
    ])


def make_xgb(binary: bool = False) -> Pipeline:
    params = dict(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=6,
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
        eval_metric="logloss" if binary else "mlogloss",
    )
    clf = XGBClassifier(**params)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", clf),
    ])


def run_headline_day_split(df: pd.DataFrame, feat_cols: list[str]) -> tuple[dict, Pipeline, AnomalyDetector]:
    print("\n=== HEADLINE: Mon-Thu train / Fri test (binary attack vs benign) ===", flush=True)
    is_fri = df["__day__"] == "Friday"
    tr_all = df.loc[~is_fri]
    te_df = df.loc[is_fri]

    y_tr_all = (tr_all["label"].to_numpy() != 0).astype(int)
    y_te = (te_df["label"].to_numpy() != 0).astype(int)

    # Hold out 15% of Mon-Thu rows strictly for calibrating the 5% benign FPR threshold
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(tr_all))
    cut = int(0.85 * len(tr_all))
    fit_idx, cal_idx = perm[:cut], perm[cut:]

    X_fit = tr_all.iloc[fit_idx][feat_cols].to_numpy(dtype=np.float32)
    y_fit = y_tr_all[fit_idx]
    X_cal = tr_all.iloc[cal_idx][feat_cols].to_numpy(dtype=np.float32)
    y_cal = y_tr_all[cal_idx]
    X_te = te_df[feat_cols].to_numpy(dtype=np.float32)

    lgb = make_lgb(binary=True)
    lgb.fit(X_fit, y_fit)
    xgb = make_xgb(binary=True)
    xgb.fit(X_fit, y_fit)

    def eval_bin(name: str, cal_scores: np.ndarray, te_scores: np.ndarray, fpr_target: float = 0.05) -> dict:
        benign_cal = cal_scores[y_cal == 0]
        thresh = float(np.quantile(benign_cal, 1.0 - fpr_target))
        preds = (te_scores >= thresh).astype(int)
        benign_te = preds[y_te == 0]
        attack_te = preds[y_te == 1]
        res = {
            "model": name,
            "roc_auc": round(float(roc_auc_score(y_te, te_scores)), 4),
            "pr_auc": round(float(average_precision_score(y_te, te_scores)), 4),
            "threshold_5pct_benign_fpr_monthu": round(thresh, 6),
            "fri_recall": round(float(attack_te.mean()), 4),
            "fri_benign_fpr": round(float(benign_te.mean()), 4),
            "fri_f1": round(float(f1_score(y_te, preds, zero_division=0)), 4),
        }
        print(f"  {name:14s}: ROC-AUC={res['roc_auc']} PR-AUC={res['pr_auc']} rec={res['fri_recall']} fpr={res['fri_benign_fpr']} F1={res['fri_f1']}", flush=True)
        return res

    lgb_cal = lgb.predict_proba(X_cal)[:, 1]
    lgb_te = lgb.predict_proba(X_te)[:, 1]
    xgb_cal = xgb.predict_proba(X_cal)[:, 1]
    xgb_te = xgb.predict_proba(X_te)[:, 1]
    vote_cal = 0.5 * (lgb_cal + xgb_cal)
    vote_te = 0.5 * (lgb_te + xgb_te)

    # Benign-only PyTorch Autoencoder on scaled Mon-Thu fit benign rows
    pre = lgb.named_steps
    X_fit_sc = pre["scaler"].transform(pre["imputer"].transform(X_fit))
    X_cal_sc = pre["scaler"].transform(pre["imputer"].transform(X_cal))
    X_te_sc = pre["scaler"].transform(pre["imputer"].transform(X_te))
    X_benign = X_fit_sc[y_fit == 0]
    if len(X_benign) > 200_000:
        X_benign = X_benign[rng.choice(len(X_benign), 200_000, replace=False)]

    ae = AnomalyDetector(input_dim=X_benign.shape[1])
    ae.fit(X_benign, epochs=15, batch_size=1024, threshold_percentile=95.0)
    ae_cal_err = ae.reconstruction_errors(X_cal_sc)
    ae_te_err = ae.reconstruction_errors(X_te_sc)

    models_out = {
        "lgb_binary": eval_bin("lgb_binary", lgb_cal, lgb_te),
        "xgb_binary": eval_bin("xgb_binary", xgb_cal, xgb_te),
        "soft_vote": eval_bin("soft_vote", vote_cal, vote_te),
        "autoencoder": eval_bin("autoencoder", ae_cal_err, ae_te_err),
    }

    # Per-family Friday detection rates at 5% Mon-Thu benign FPR
    fri_families = {}
    te_labels = te_df["label"].to_numpy()
    for code in sorted(set(te_labels)):
        mask = te_labels == code
        name = INV_LABEL[int(code)]
        fri_families[name] = {
            "n": int(mask.sum()),
            "lgb_rate_at_5pct_fpr": round(float((lgb_te[mask] >= models_out["lgb_binary"]["threshold_5pct_benign_fpr_monthu"]).mean()), 4),
            "ae_rate_at_5pct_fpr": round(float((ae_te_err[mask] >= models_out["autoencoder"]["threshold_5pct_benign_fpr_monthu"]).mean()), 4),
        }

    out = {
        "split": "train Mon-Thu (dedup, no destination_port), test Fri (unseen attack families)",
        "train_rows_fit": int(len(fit_idx)),
        "train_rows_cal": int(len(cal_idx)),
        "test_rows_fri": int(len(te_df)),
        "test_attack_rows_fri": int(y_te.sum()),
        "test_benign_rows_fri": int((y_te == 0).sum()),
        "models": models_out,
        "friday_by_family": fri_families,
    }
    return out, lgb, ae


def run_secondary_70_30_split(df: pd.DataFrame, feat_cols: list[str]) -> dict:
    print("\n=== SECONDARY: 70/30 within-day row order (dedup, no destination_port) ===", flush=True)
    tr_masks = []
    for fname, grp in df.groupby("__file__", sort=False):
        cut = int(0.7 * len(grp))
        tr_masks.append(grp.index[:cut])
    tr_idx = np.concatenate([m.to_numpy() for m in tr_masks])
    tr_set = np.zeros(len(df), dtype=bool)
    tr_set[tr_idx] = True

    tr_df = df.loc[tr_set]
    te_df = df.loc[~tr_set]

    vc_tr = tr_df["label"].value_counts().to_dict()
    vc_te = te_df["label"].value_counts().to_dict()

    class_counts = {}
    included_codes = []
    excluded_classes = []
    for code in sorted(set(df["label"].unique())):
        name = INV_LABEL[int(code)]
        n_tr = int(vc_tr.get(code, 0))
        n_te = int(vc_te.get(code, 0))
        class_counts[name] = {"train_70": n_tr, "test_30": n_te}
        if n_tr >= MIN_CLASS_PER_SIDE and n_te >= MIN_CLASS_PER_SIDE:
            included_codes.append(int(code))
        else:
            excluded_classes.append({"class": name, "train_70": n_tr, "test_30": n_te})

    print(f"  Included classes (>= {MIN_CLASS_PER_SIDE} on both sides): {[INV_LABEL[c] for c in included_codes]}", flush=True)
    print(f"  Excluded classes: {excluded_classes}", flush=True)

    # Filter to included classes so XGB/LGB class indices are contiguous
    tr_sub = tr_df[tr_df["label"].isin(included_codes)]
    te_sub = te_df[te_df["label"].isin(included_codes)]
    remap = {c: i for i, c in enumerate(included_codes)}
    y_tr = tr_sub["label"].map(remap).to_numpy()
    y_te = te_sub["label"].map(remap).to_numpy()
    X_tr = tr_sub[feat_cols].to_numpy(dtype=np.float32)
    X_te = te_sub[feat_cols].to_numpy(dtype=np.float32)

    lgb = make_lgb(binary=False)
    lgb.fit(X_tr, y_tr)
    xgb = make_xgb(binary=False)
    xgb.fit(X_tr, y_tr)

    p_lgb = lgb.predict_proba(X_te)
    p_xgb = xgb.predict_proba(X_te)
    p_vote = 0.5 * (p_lgb + p_xgb)

    def scores(preds):
        per_cls = {}
        f1s = f1_score(y_te, preds, average=None, labels=list(range(len(included_codes))), zero_division=0)
        for i, c in enumerate(included_codes):
            per_cls[INV_LABEL[c]] = round(float(f1s[i]), 4)
        return {
            "macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_te, preds, average="weighted", zero_division=0)), 4),
            "per_class_f1": per_cls,
        }

    m_lgb = scores(p_lgb.argmax(axis=1))
    m_xgb = scores(p_xgb.argmax(axis=1))
    m_vote = scores(p_vote.argmax(axis=1))
    print(f"  LGB macro_f1={m_lgb['macro_f1']} | XGB macro_f1={m_xgb['macro_f1']} | Vote macro_f1={m_vote['macro_f1']}", flush=True)

    return {
        "split": "70/30 within-day row order (no Timestamp column in CSVs; deduplicated; no destination_port)",
        "min_class_per_side": MIN_CLASS_PER_SIDE,
        "train_rows_all": int(len(tr_df)),
        "test_rows_all": int(len(te_df)),
        "train_rows_evaluated": int(len(tr_sub)),
        "test_rows_evaluated": int(len(te_sub)),
        "included_classes": [INV_LABEL[c] for c in included_codes],
        "excluded_classes": excluded_classes,
        "class_counts": class_counts,
        "models": {"lgb": m_lgb, "xgb": m_xgb, "soft_vote": m_vote},
    }


def main() -> None:
    t0 = time.time()
    df, feat_cols, data_info = load_all_dedup()
    headline, lgb_bin, ae = run_headline_day_split(df, feat_cols)
    secondary = run_secondary_70_30_split(df, feat_cols)

    # Save headline artifacts (committed once)
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(lgb_bin, models_dir / "pipeline.joblib")
    ae.save(str(models_dir / "autoencoder.pt"))
    (models_dir / "feature_names.json").write_text(json.dumps(feat_cols, indent=2) + "\n", encoding="utf-8")

    out = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 1),
        "data": data_info,
        "headline_day_split": headline,
        "secondary_70_30": secondary,
    }
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "honest_retrain.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {out['elapsed_s']} s -> reports/honest_retrain.json", flush=True)


if __name__ == "__main__":
    main()
