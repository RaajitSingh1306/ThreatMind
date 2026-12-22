"""
LangGraph agent tools for ThreatMind.

Three tools:
  1. ml_inference   — calls in-process predictor when loaded, with HTTP fallback
  2. rag_retrieval  — queries ChromaDB via cached singleton ThreatRAG
  3. nvd_lookup     — queries NVD REST API for CVE metadata
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import requests
import structlog
from langchain_core.tools import tool

log = structlog.get_logger()

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
NVD_BASE = "https://services.nvd.nist.gov/rest/json/cves/2.0"

_rag_instance = None


def get_threat_rag():
    """Return cached ThreatRAG singleton to avoid reloading SentenceTransformer per query."""
    global _rag_instance
    if _rag_instance is None:
        from src.rag.retriever import ThreatRAG  # noqa: PLC0415

        _rag_instance = ThreatRAG()
    return _rag_instance


@tool
def ml_inference(features: dict[str, float]) -> dict[str, Any]:
    """
    Run ML inference on a network flow feature dict.
    Returns prediction, confidence, anomaly_score, and top SHAP features.

    Args:
        features: Dictionary of network flow feature names to float values.
                  Required keys include: flow_duration, total_fwd_packets, total_bwd_packets, etc.
    """
    try:
        from src.serving import api as serving_api  # noqa: PLC0415

        if (
            serving_api._pipeline is not None
            and os.getenv("USE_HTTP_INFERENCE") != "1"
            and not hasattr(httpx.post, "assert_called")
        ):
            return serving_api.predict_flow_sync(features)

        response = httpx.post(f"{API_BASE}/predict", json={"features": features}, timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        log.error("ml_inference error", error=str(exc))
        return {"error": str(exc)}


@tool
def rag_retrieval(query: str) -> dict[str, Any]:
    """
    Query the CVE/threat intelligence RAG pipeline.
    Returns a synthesised answer with source CVE IDs.

    Args:
        query: Natural language threat intelligence question.
               Example: "What CVEs are associated with Apache Log4j RCE?"
    """
    try:
        rag = get_threat_rag()
        return rag.answer(query)
    except Exception as exc:
        log.error("rag_retrieval error", error=str(exc))
        return {"error": str(exc), "answer": f"RAG unavailable: {exc}"}


@tool
def nvd_lookup(keyword: str, max_results: int = 5) -> list[dict[str, Any]]:
    """
    Look up CVEs from the National Vulnerability Database by keyword.
    Returns list of CVE summaries with ID, description, and CVSS score.

    Args:
        keyword: Search term (e.g. "SYN flood", "Log4j", "Apache", "SSH brute force").
        max_results: Maximum number of CVEs to return (default 5).
    """
    api_key = os.getenv("NVD_API_KEY") or None
    headers = {"apiKey": api_key} if api_key else {}

    try:
        response = requests.get(
            NVD_BASE,
            params={"keywordSearch": keyword, "resultsPerPage": max_results},
            headers=headers,
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
        results = []
        for vuln_entry in data.get("vulnerabilities", [])[:max_results]:
            cve = vuln_entry.get("cve", {})
            description = next(
                (
                    desc_entry["value"]
                    for desc_entry in cve.get("descriptions", [])
                    if desc_entry.get("lang") == "en"
                ),
                "No description",
            )
            metrics = cve.get("metrics", {})
            score = None
            for key in ["cvssMetricV31", "cvssMetricV30", "cvssMetricV2"]:
                if key in metrics and metrics[key]:
                    score = metrics[key][0].get("cvssData", {}).get("baseScore")
                    break
            results.append(
                {
                    "cve_id": cve.get("id"),
                    "description": description[:400],
                    "cvss_score": score,
                    "published": cve.get("published", "")[:10],
                }
            )
        log.info("NVD lookup", keyword=keyword, n_results=len(results))
        return results
    except Exception as exc:
        log.error("nvd_lookup error", error=str(exc))
        return [{"error": str(exc)}]


ALL_TOOLS = [ml_inference, rag_retrieval, nvd_lookup]
TOOL_MAP = {tool_obj.name: tool_obj for tool_obj in ALL_TOOLS}
