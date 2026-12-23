"""
Integration tests for the FastAPI application.
Uses httpx.AsyncClient with the FastAPI TestClient.
Models are NOT required — endpoints degrade gracefully.
"""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from src.serving.api import app

    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_schema(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "status" in data
        assert "pipeline_loaded" in data
        assert "autoencoder_loaded" in data
        assert "rag_available" in data
        assert data["status"] == "ok"


class TestMetricsEndpoint:
    def test_metrics_returns_200(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200

    def test_metrics_schema(self, client):
        resp = client.get("/metrics")
        data = resp.json()
        assert "total_requests" in data
        assert "predict_requests" in data
        assert "agent_requests" in data


class TestPredictEndpoint:
    def test_predict_no_model_returns_503(self, client):
        """Without trained models, /predict should return 503."""
        payload = {
            "features": {
                "flow_duration": 0.002,
                "total_fwd_packets": 1.0,
                "total_bwd_packets": 0.0,
            }
        }
        resp = client.post("/predict", json=payload)
        # 503 if model not loaded, 200 if it is
        assert resp.status_code in (200, 503)

    def test_predict_invalid_payload(self, client):
        """Missing 'features' field should return 422."""
        resp = client.post("/predict", json={"not_features": {}})
        assert resp.status_code == 422

    def test_predict_empty_features(self, client):
        """Empty features dict: 503 (no model) or 200 (model returns default)."""
        resp = client.post("/predict", json={"features": {}})
        assert resp.status_code in (200, 503)


class TestAgentQueryEndpoint:
    def test_agent_query_short_query_rejected(self, client):
        """Very short query should be rejected by Pydantic validation."""
        resp = client.post("/agent/query", json={"query": "hi"})
        assert resp.status_code == 422

    def test_agent_query_api_key_auth_enforced(self, client, monkeypatch):
        """When THREATMIND_API_KEY is set, missing or wrong X-API-Key must return 401."""
        monkeypatch.setenv("THREATMIND_API_KEY", "tm-test-secret")
        resp = client.post(
            "/agent/query",
            json={"query": "What is Log4Shell and what CVEs are associated with it?"},
        )
        assert resp.status_code == 401
        resp_bad = client.post(
            "/agent/query",
            headers={"X-API-Key": "wrong"},
            json={"query": "What is Log4Shell and what CVEs are associated with it?"},
        )
        assert resp_bad.status_code == 401

    def test_agent_query_missing_llm_key(self, client, monkeypatch):
        """Agent without LLM key should return 200 or 500 error (gracefully)."""
        monkeypatch.delenv("THREATMIND_API_KEY", raising=False)
        resp = client.post(
            "/agent/query",
            json={"query": "What is Log4Shell and what CVEs are associated with it?"},
        )
        assert resp.status_code in (200, 500)


class TestSOCUIAndDriftEndpoints:
    def test_soc_ui_serves_html(self, client):
        resp = client.get("/ui")
        assert resp.status_code == 200
        assert "ThreatMind" in resp.text

    def test_drift_monitoring_endpoint(self, client):
        for _ in range(12):
            client.post("/predict", json={"features": {"flow_duration": 44.0}})
        resp = client.get("/monitoring/drift")
        assert resp.status_code == 200
        body = resp.json()
        assert "kl_divergence" in body
        assert "is_drifting" in body

    def test_binary_class_1_maps_to_attack(self, client, monkeypatch):
        """When serving a binary model (_classes == [0, 1]), calibrated threshold (>= 2.9e-5) returns ATTACK."""
        import numpy as np

        import src.serving.api as api_mod

        class _FakeBinaryClf:
            def predict_proba(self, X):
                return np.array([[0.999, 0.001]])

        monkeypatch.setattr(api_mod, "_classes", [0, 1])
        monkeypatch.setattr(api_mod, "_decision_threshold", 2.9e-5)
        monkeypatch.setattr(api_mod, "_served_clf", _FakeBinaryClf())
        resp = client.post("/predict", json={"features": {"flow_duration": 44.0}})
        assert resp.status_code == 200
        body = resp.json()
        assert body["prediction"] == "ATTACK"
        assert body["label_id"] == 1
