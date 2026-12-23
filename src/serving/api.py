"""
ThreatMind FastAPI application.

Endpoints:
  GET  /ui                — Minimal interactive SOC analyst console
  POST /predict           — Single-pass ML classification + anomaly detection + TreeSHAP
  POST /agent/query       — API-key-protected LangGraph ReAct agent
  GET  /monitoring/drift  — Live KL prediction-score drift monitor
  GET  /health            — Service health & loaded model status
  GET  /metrics           — Request counts, p50/p95 latency, error rate
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import sys
import time
from collections import deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import numpy as np
import structlog
import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from monitoring.drift_detector import DEFAULT_KL_THRESHOLD, DriftDetector
from src.preprocessing.feature_engineering import build_single_feature_vector
from src.serving.schemas import (
    AgentQueryRequest,
    AgentQueryResponse,
    DriftStatusResponse,
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
    SHAPFeature,
)

load_dotenv()
log = structlog.get_logger()

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"

# ── Global model state ─────────────────────────────────────────────────────────
_pipeline = None
_prep = None
_served_clf = None
_served_name: str = "none"
_classes: list[int] = []
_feature_names: list[str] = []
_detector = None
_label_names: dict[int, str] = {}
_explainer = None  # cached TreeExplainer for _served_clf
_drift_detector: DriftDetector | None = None
_decision_threshold: float = 0.5
_proba_window: deque[np.ndarray] = deque(maxlen=500)
_latency_window: deque[float] = deque(maxlen=1000)
_agent_rate_window: deque[float] = deque(maxlen=120)

_metrics: dict[str, Any] = {
    "total_requests": 0,
    "predict_requests": 0,
    "agent_requests": 0,
    "total_latency_ms": 0.0,
    "errors": 0,
}


def require_agent_auth(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Protect /agent/query when THREATMIND_API_KEY is configured, plus 20 req/min rate cap."""
    expected = os.getenv("THREATMIND_API_KEY", "").strip()
    if expected and (not x_api_key or not hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")

    now = time.monotonic()
    while _agent_rate_window and now - _agent_rate_window[0] > 60.0:
        _agent_rate_window.popleft()
    limit = int(os.getenv("AGENT_RPM_LIMIT", "20"))
    if len(_agent_rate_window) >= limit:
        raise HTTPException(status_code=429, detail="Agent query rate limit exceeded.")
    _agent_rate_window.append(now)


def _resolve_preferred_member(model_dir: str) -> str:
    """Resolve which classifier member to serve based on env var or saved run record."""
    env_pref = os.getenv("SERVED_MODEL", "").strip()
    if env_pref:
        return env_pref
    record_path = Path("reports") / "run_record.json"
    if record_path.exists():
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            classifier_record = record.get("classifier", {})
            if "best_served_member" in classifier_record:
                return str(classifier_record["best_served_member"])
            members = classifier_record.get("member_f1_macro", {})
            if members:
                top_name, top_f1 = max(members.items(), key=lambda kv: float(kv[1]))
                if float(top_f1) > float(classifier_record.get("f1_macro", 0.0)):
                    return str(top_name)
        except Exception:
            pass
    return "lgb"


# ── Startup / Shutdown ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load pipeline, autoencoder, SHAP explainer, and drift detector on startup."""
    global _pipeline, _prep, _served_clf, _served_name, _classes, _decision_threshold
    global _feature_names, _detector, _label_names, _explainer, _drift_detector

    model_dir = os.getenv("MODEL_DIR", "models")

    pipeline_path = Path(model_dir) / "pipeline.joblib"
    if pipeline_path.exists():
        from src.ml.pipeline import (  # noqa: PLC0415
            LABEL_NAMES,
            build_shap_explainer,
            load_pipeline,
            select_served_estimator,
        )

        _pipeline = load_pipeline(str(pipeline_path))
        _prep = _pipeline[:-1]
        preferred = _resolve_preferred_member(model_dir)
        _served_clf, _served_name = select_served_estimator(_pipeline, preferred=preferred)
        _classes = [int(class_id) for class_id in _pipeline.classes_]
        _label_names = LABEL_NAMES
        try:
            _explainer = build_shap_explainer(_pipeline, member=_served_name)
        except Exception as exc:
            log.warning("SHAP explainer unavailable", error=str(exc))
        log.info("Pipeline loaded", path=str(pipeline_path), served=_served_name)
    else:
        _pipeline = None
        _prep = None
        _served_clf = None
        _served_name = "none"
        log.warning("Pipeline not found — /predict will fail", path=str(pipeline_path))

    feat_path = Path(model_dir) / "feature_names.json"
    if feat_path.exists():
        _feature_names = json.loads(feat_path.read_text(encoding="utf-8"))

    thresh_path = Path(model_dir) / "decision_threshold.json"
    if thresh_path.exists():
        _decision_threshold = float(
            json.loads(thresh_path.read_text(encoding="utf-8")).get("threshold", 0.5)
        )
    else:
        _decision_threshold = 0.5

    ae_path = Path(model_dir) / "autoencoder.pt"
    if ae_path.exists():
        from src.ml.autoencoder import AnomalyDetector  # noqa: PLC0415

        _detector = AnomalyDetector.load(str(ae_path))
        log.info("Autoencoder loaded", path=str(ae_path))
    else:
        _detector = None
        log.warning("Autoencoder not found — anomaly detection disabled", path=str(ae_path))

    drift_path = Path(model_dir) / "drift_baseline.json"
    if drift_path.exists():
        _drift_detector = DriftDetector.load(str(drift_path))
    else:
        # High-confidence baseline histogram reflecting CICIDS2017 validation score concentration
        base_hist = np.linspace(1.0, 20.0, 50)
        base_hist[-1] = 400.0
        _drift_detector = DriftDetector(
            baseline_hist=base_hist,
            n_bins=50,
            kl_threshold=DEFAULT_KL_THRESHOLD,
        )

    # Warm up single-pass inference once so first live request avoids JIT cold-start penalty
    if _pipeline is not None and _feature_names:
        with suppress(Exception):
            predict_flow_sync({})

    yield

    _pipeline = None
    _prep = None
    _served_clf = None
    log.info("Shutting down ThreatMind API")


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ThreatMind API",
    description="Cybersecurity Threat Intelligence — ML + LLM Agent + SOC Console",
    version="0.2.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(
        ","
    )
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Middleware: timing + metrics ───────────────────────────────────────────────
@app.middleware("http")
async def track_metrics(request: Request, call_next):
    """Record request counts, errors, and rolling latency metrics."""
    start = time.perf_counter()
    _metrics["total_requests"] += 1
    try:
        response = await call_next(request)
        return response
    except Exception:
        _metrics["errors"] += 1
        raise
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        _metrics["total_latency_ms"] += elapsed_ms
        _latency_window.append(elapsed_ms)


def predict_flow_sync(feat_dict: dict[str, float]) -> dict[str, Any]:
    """Single-pass synchronous inference callable by both `/predict` and in-process agent tools."""
    if _pipeline is None or _prep is None or _served_clf is None:
        raise RuntimeError("Model not loaded. Run training first.")

    if _feature_names:
        X = build_single_feature_vector(feat_dict, _feature_names)
        feature_names = _feature_names
    else:
        feature_names = list(feat_dict.keys())
        X = np.array([list(feat_dict.values())], dtype=np.float32)

    # 1. Transform once through imputer + scaler
    X_scaled = _prep.transform(X).astype(np.float32)

    # 2. Single probability pass (binary models use the calibrated validation threshold)
    y_proba = np.asarray(_served_clf.predict_proba(X_scaled))[0]
    if _classes == [0, 1] and len(y_proba) >= 2:
        p_attack = float(y_proba[1])
        y_pred = 1 if p_attack >= _decision_threshold else 0
        best_index = y_pred
        confidence = p_attack if y_pred == 1 else float(y_proba[0])
        label = "ATTACK" if y_pred == 1 else "BENIGN"
    else:
        best_index = int(np.argmax(y_proba))
        y_pred = _classes[best_index] if _classes else best_index
        confidence = float(y_proba[best_index])
        label = _label_names.get(int(y_pred), f"CLASS_{y_pred}")
    _proba_window.append(y_proba)

    # 3. Single Autoencoder pass returning both flag and score
    anomaly_score = 0.0
    is_anomaly = False
    if _detector is not None:
        try:
            flags, scores = _detector.evaluate_batch(X_scaled)
            is_anomaly = bool(flags[0])
            anomaly_score = float(scores[0])
        except Exception as exc:
            log.warning("Autoencoder error", error=str(exc))

    # 4. Pre-scaled TreeSHAP for the served classifier
    shap_features: list[dict[str, Any]] = []
    try:
        from src.ml.pipeline import get_shap_top_features  # noqa: PLC0415

        shap_features = get_shap_top_features(
            _pipeline,
            X,
            feature_names,
            top_n=10,
            explainer=_explainer,
            class_index=best_index,
            X_transformed=X_scaled,
            member=_served_name,
        )
    except Exception as exc:
        log.warning("SHAP error", error=str(exc))

    return {
        "prediction": label,
        "label_id": int(y_pred),
        "confidence": round(confidence, 4),
        "anomaly_score": round(anomaly_score, 4),
        "is_anomaly": is_anomaly,
        "shap_top_features": shap_features,
    }


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root_redirect():
    """Redirect the root path to the interactive SOC console."""
    return RedirectResponse(url="/ui")


@app.get("/ui", include_in_schema=False)
async def soc_ui():
    """Serve the static SOC analyst console HTML bundle."""
    if not STATIC_HTML.exists():
        raise HTTPException(status_code=404, detail="UI bundle not found.")
    return FileResponse(STATIC_HTML)


@app.get("/health")
async def health():
    """Return service liveness, loaded artifact status, and served classifier name."""
    rag_ok = Path(os.getenv("CHROMA_PERSIST_DIR", "chroma_db")).exists()
    return HealthResponse(
        status="ok",
        pipeline_loaded=_pipeline is not None,
        autoencoder_loaded=_detector is not None,
        rag_available=rag_ok,
        served_classifier=_served_name,
        drift_detector_ready=_drift_detector is not None,
    )


@app.get("/metrics")
async def metrics():
    """Return aggregate request counts, latency percentiles, and error rate."""
    total = _metrics["total_requests"]
    avg_latency_ms = _metrics["total_latency_ms"] / max(total, 1)
    latencies = list(_latency_window)
    p50 = round(float(np.percentile(latencies, 50)), 2) if latencies else None
    p95 = round(float(np.percentile(latencies, 95)), 2) if latencies else None
    return MetricsResponse(
        total_requests=total,
        predict_requests=_metrics["predict_requests"],
        agent_requests=_metrics["agent_requests"],
        avg_latency_ms=round(avg_latency_ms, 2),
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        error_rate=round(_metrics["errors"] / max(total, 1), 4),
    )


@app.get("/monitoring/drift", response_model=DriftStatusResponse)
async def monitoring_drift():
    """Evaluate rolling symmetric KL divergence on recent prediction probabilities."""
    if _drift_detector is None:
        return DriftStatusResponse(
            kl_divergence=0.0,
            is_drifting=False,
            threshold=DEFAULT_KL_THRESHOLD,
            window_size=0,
            reason="drift detector not initialised",
        )
    if len(_proba_window) < 10:
        return DriftStatusResponse(
            kl_divergence=0.0,
            is_drifting=False,
            threshold=_drift_detector.kl_threshold,
            window_size=len(_proba_window),
            reason="insufficient data (<10 predictions)",
        )
    window_arr = np.vstack(list(_proba_window))
    drift_result = _drift_detector.check(window_arr, window_label="live_api_window")
    return DriftStatusResponse(
        kl_divergence=float(drift_result["kl_divergence"]),
        is_drifting=bool(drift_result["is_drifting"]),
        threshold=float(drift_result["threshold"]),
        window_size=int(drift_result["window_size"]),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request_body: PredictRequest):
    """Classify a single network flow, score anomaly error, and return top SHAP features."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    _metrics["predict_requests"] += 1
    try:
        prediction_result = await run_in_threadpool(predict_flow_sync, request_body.features)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc

    return PredictResponse(
        prediction=prediction_result["prediction"],
        label_id=prediction_result["label_id"],
        confidence=prediction_result["confidence"],
        anomaly_score=prediction_result["anomaly_score"],
        is_anomaly=prediction_result["is_anomaly"],
        shap_top_features=[
            SHAPFeature(**shap_item) for shap_item in prediction_result["shap_top_features"]
        ],
    )


@app.post(
    "/agent/query", response_model=AgentQueryResponse, dependencies=[Depends(require_agent_auth)]
)
async def agent_query(request_body: AgentQueryRequest):
    """Run the LangGraph ReAct threat intelligence agent for a natural language query."""
    from src.agent.graph import run_agent  # noqa: PLC0415

    _metrics["agent_requests"] += 1

    try:
        result = await asyncio.to_thread(run_agent, request_body.query)
    except Exception as exc:
        log.error("Agent error", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    return AgentQueryResponse(**result)


if __name__ == "__main__":
    uvicorn.run(
        "src.serving.api:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=True,
    )
