"""
Unit tests for the sklearn ML pipeline (XGBoost/LGB).
"""

import numpy as np
from sklearn.datasets import make_classification


def _make_synthetic_data(n_samples=200, n_classes=5):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=10,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=42,
    )
    return X.astype(np.float32), y


class TestBuildPipeline:
    def test_pipeline_builds(self):
        from src.ml.pipeline import build_pipeline

        pipeline = build_pipeline(n_classes=5)
        assert pipeline is not None
        assert "imputer" in pipeline.named_steps
        assert "scaler" in pipeline.named_steps
        assert "classifier" in pipeline.named_steps

    def test_pipeline_fit_predict(self):
        from src.ml.pipeline import build_pipeline

        X, y = _make_synthetic_data(n_classes=5)
        pipeline = build_pipeline(n_classes=5)
        pipeline.fit(X, y)

        preds = pipeline.predict(X[:10])
        assert len(preds) == 10
        assert all(0 <= p < 5 for p in preds)

    def test_pipeline_predict_proba(self):
        from src.ml.pipeline import build_pipeline

        X, y = _make_synthetic_data(n_classes=5)
        pipeline = build_pipeline(n_classes=5)
        pipeline.fit(X, y)

        proba = pipeline.predict_proba(X[:5])
        assert proba.shape == (5, 5)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)

    def test_pipeline_handles_nan(self):
        """Pipeline should handle NaN inputs via imputer."""
        from src.ml.pipeline import build_pipeline

        X, y = _make_synthetic_data(n_classes=3)
        X_with_nan = X.copy()
        X_with_nan[0, 0] = np.nan
        X_with_nan[1, 3] = np.nan

        pipeline = build_pipeline(n_classes=3)
        pipeline.fit(X_with_nan, y)
        preds = pipeline.predict(X_with_nan[:5])
        assert len(preds) == 5


class TestSHAP:
    def test_shap_returns_features(self):
        from src.ml.pipeline import build_pipeline, get_shap_top_features

        X, y = _make_synthetic_data(n_classes=3)
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        pipeline = build_pipeline(n_classes=3)
        pipeline.fit(X, y)

        result = get_shap_top_features(pipeline, X[:1], feature_names, top_n=5)
        assert len(result) == 5
        for item in result:
            assert "feature" in item
            assert "value" in item
            assert "shap" in item

    def test_binary_shap_preserves_sign(self):
        from src.ml.pipeline import build_pipeline, get_shap_top_features

        X, y = _make_synthetic_data(n_samples=120, n_classes=2)
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        pipeline = build_pipeline(n_classes=2)
        pipeline.fit(X, y)

        pos = get_shap_top_features(pipeline, X[y == 1][:1], feature_names, top_n=5)
        neg = get_shap_top_features(pipeline, X[y == 0][:1], feature_names, top_n=5)
        all_shaps = [item["shap"] for item in pos + neg]
        assert any(
            val < 0 for val in all_shaps
        ), f"Expected signed negative SHAP values, got {all_shaps}"
        assert any(
            val > 0 for val in all_shaps
        ), f"Expected signed positive SHAP values, got {all_shaps}"


class TestDeduplicationAndFastFeatures:
    def test_deduplicate_cicids_removes_exact_and_conflicting_rows(self):
        import pandas as pd

        from src.preprocessing.spark_transforms import deduplicate_cicids

        df = pd.DataFrame(
            {
                "destination_port": [80.0, 80.0, 443.0, 443.0, 22.0],
                "flow_duration": [100.0, 100.0, 200.0, 200.0, 300.0],
                "fwd_header_len2": [40.0, 40.0, 40.0, 40.0, 40.0],
                "label": [1, 1, 0, 2, 6],
            }
        )
        cleaned = deduplicate_cicids(df, drop_redundant_cols=True)
        assert "fwd_header_len2" not in cleaned.columns
        # Exact duplicate (80, 100, label=1) kept once; conflicting (443, 200, label 0 vs 2) dropped completely
        assert len(cleaned) == 2
        assert sorted(cleaned["label"].tolist()) == [1, 6]

    def test_single_feature_vector_matches_dataframe_engineering(self):
        import pandas as pd

        from src.preprocessing.feature_engineering import (
            ENGINEERED_FEATURES,
            add_flow_features,
            build_single_feature_vector,
        )

        raw = {
            "flow_duration": 44.0,
            "total_fwd_packets": 1.0,
            "total_bwd_packets": 1.0,
            "total_len_fwd_packets": 0.0,
            "total_len_bwd_packets": 6.0,
            "fwd_header_len": 40.0,
            "flow_iat_mean": 44.0,
            "flow_iat_std": 0.0,
            "syn_flag_count": 0.0,
            "fin_flag_count": 0.0,
            "rst_flag_count": 0.0,
            "ack_flag_count": 1.0,
        }
        names = [*list(raw.keys()), *ENGINEERED_FEATURES]
        df_out = add_flow_features(pd.DataFrame([raw]))[names].to_numpy(dtype=np.float32)
        fast_out = build_single_feature_vector(raw, names)
        np.testing.assert_allclose(df_out, fast_out, rtol=1e-5, atol=1e-6)
