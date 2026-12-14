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
    env_pref = os.getenv("SERVED_MODEL", "").strip()
    if env_pref:
        return env_pref
    rec_path = Path("reports") / "run_record.json"
    if rec_path.exists():
        try:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            clf_rec = rec.get("classifier", {})
            if "best_served_member" in clf_rec:
                return str(clf_rec["best_served_member"])
            members = clf_rec.get("member_f1_macro", {})
            if members:
                top_name, top_f1 = max(members.items(), key=lambda kv: float(kv[1]))
                if float(top_f1) > float(clf_rec.get("f1_macro", 0.0)):
                    return str(top_name)
        except Exception:
            pass
    return "lgb"


# ── Startup / Shutdown ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline, _prep, _served_clf, _served_name, _classes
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
        _classes = [int(c) for c in _pipeline.classes_]
        _label_names = LABEL_NAMES
        try:
            _explainer = build_shap_explainer(_pipeline, member=_served_name)
        except Exception as e:
            log.warning("SHAP explainer unavailable", error=str(e))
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
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",")
    if o.strip()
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

    # 2. Single probability pass + argmax (no duplicate .predict() call)
    y_proba = np.asarray(_served_clf.predict_proba(X_scaled))[0]
    best_idx = int(np.argmax(y_proba))
    y_pred = _classes[best_idx] if _classes else best_idx
    confidence = float(y_proba[best_idx])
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
        except Exception as e:
            log.warning("Autoencoder error", error=str(e))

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
            class_index=best_idx,
            X_transformed=X_scaled,
            member=_served_name,
        )
    except Exception as e:
        log.warning("SHAP error", error=str(e))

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
    return RedirectResponse(url="/ui")


@app.get("/ui", include_in_schema=False)
async def soc_ui():
    if not STATIC_HTML.exists():
        raise HTTPException(status_code=404, detail="UI bundle not found.")
    return FileResponse(STATIC_HTML)


@app.get("/health")
async def health():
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
    total = _metrics["total_requests"]
    avg_lat = _metrics["total_latency_ms"] / max(total, 1)
    lats = list(_latency_window)
    p50 = round(float(np.percentile(lats, 50)), 2) if lats else None
    p95 = round(float(np.percentile(lats, 95)), 2) if lats else None
    return MetricsResponse(
        total_requests=total,
        predict_requests=_metrics["predict_requests"],
        agent_requests=_metrics["agent_requests"],
        avg_latency_ms=round(avg_lat, 2),
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        error_rate=round(_metrics["errors"] / max(total, 1), 4),
    )


@app.get("/monitoring/drift", response_model=DriftStatusResponse)
async def monitoring_drift():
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
    res = _drift_detector.check(window_arr, window_label="live_api_window")
    return DriftStatusResponse(
        kl_divergence=float(res["kl_divergence"]),
        is_drifting=bool(res["is_drifting"]),
        threshold=float(res["threshold"]),
        window_size=int(res["window_size"]),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request_body: PredictRequest):
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    _metrics["predict_requests"] += 1
    try:
        out = await run_in_threadpool(predict_flow_sync, request_body.features)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}") from e

    return PredictResponse(
        prediction=out["prediction"],
        label_id=out["label_id"],
        confidence=out["confidence"],
        anomaly_score=out["anomaly_score"],
        is_anomaly=out["is_anomaly"],
        shap_top_features=[SHAPFeature(**s) for s in out["shap_top_features"]],
    )


@app.post(
    "/agent/query", response_model=AgentQueryResponse, dependencies=[Depends(require_agent_auth)]
)
async def agent_query(request_body: AgentQueryRequest):
    from src.agent.graph import run_agent  # noqa: PLC0415

    _metrics["agent_requests"] += 1

    try:
        result = await asyncio.to_thread(run_agent, request_body.query)
    except Exception as e:
        log.error("Agent error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Agent error: {e}") from e

    return AgentQueryResponse(**result)


if __name__ == "__main__":
    uvicorn.run(
        "src.serving.api:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=True,
    )
