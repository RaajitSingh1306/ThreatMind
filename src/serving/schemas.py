"""
Pydantic schemas for ThreatMind FastAPI.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── /predict ──────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    """Request payload containing raw CICIDS2017 flow features."""

    features: dict[str, float] = Field(
        ...,
        description="Network flow feature dictionary. Keys are CICIDS2017 feature names.",
        examples=[
            {
                "flow_duration": 0.002,
                "total_fwd_packets": 1.0,
                "total_bwd_packets": 0.0,
                "fwd_pkt_len_mean": 54.0,
                "syn_flag_count": 1.0,
            }
        ],
    )


class SHAPFeature(BaseModel):
    """Single feature attribution returned by TreeSHAP."""

    feature: str
    value: float
    shap: float


class PredictResponse(BaseModel):
    """Classification, anomaly detection, and SHAP response for `/predict`."""

    prediction: str = Field(..., description="Predicted attack category")
    label_id: int = Field(..., description="Numeric label ID")
    confidence: float = Field(..., description="Classifier confidence [0, 1]")
    anomaly_score: float = Field(..., description="Autoencoder anomaly score [0, 1]")
    is_anomaly: bool = Field(..., description="True if anomaly score exceeds threshold")
    shap_top_features: list[SHAPFeature] = Field(..., description="Top SHAP feature attributions")


# ── /agent/query ──────────────────────────────────────────────────────────────
class AgentQueryRequest(BaseModel):
    """Request payload for the LangGraph threat intelligence agent."""

    query: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        description="Natural language threat intelligence query.",
        examples=["What CVEs are associated with Apache Log4j RCE and how severe are they?"],
    )


class AgentQueryResponse(BaseModel):
    """Structured answer, CVE citations, and reasoning trace from `/agent/query`."""

    answer: str
    sources: list[str] = Field(default_factory=list, description="Referenced CVE IDs")
    tool_calls: list[str] = Field(default_factory=list, description="Tools invoked by the agent")
    reasoning_trace: str = Field(default="", description="Agent reasoning steps")


# ── /health ───────────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    """Service liveness and loaded-artifact summary returned by `/health`."""

    status: str
    pipeline_loaded: bool
    autoencoder_loaded: bool
    rag_available: bool
    served_classifier: str = "none"
    drift_detector_ready: bool = False
    version: str = "0.2.0"


# ── /metrics ──────────────────────────────────────────────────────────────────
class MetricsResponse(BaseModel):
    """Aggregate request and latency metrics returned by `/metrics`."""

    total_requests: int
    predict_requests: int
    agent_requests: int
    avg_latency_ms: float | None
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    error_rate: float | None


# ── /monitoring/drift ─────────────────────────────────────────────────────────
class DriftStatusResponse(BaseModel):
    """Symmetric KL drift evaluation returned by `/monitoring/drift`."""

    kl_divergence: float
    is_drifting: bool
    threshold: float
    window_size: int
    reason: str = ""
