# ThreatMind — Cybersecurity Threat Intelligence Platform

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#16-license--disclaimer)

Run it locally: `uvicorn src.serving.api:app --port 8000`, then open `http://localhost:8000/ui` (interactive SOC console) or `http://localhost:8000/docs` (OpenAPI). It has not been deployed to AWS.

> **Scope & Individual Contribution:** I independently designed and implemented the end-to-end ThreatMind pipeline—CICIDS2017 preprocessing, 15-class gradient-boosted classification + PyTorch benign Autoencoder, single-pass FastAPI + TreeSHAP + KL drift serving layer, ChromaDB CVE RAG + LangGraph ReAct agent, interactive SOC web console (`/ui`), and automated verification suite.

**Headline results (from `reports/run_record.json` & `reports/api_check.json`, section 8):**
- **15-class classifier (`LightGBM` served):** **0.897 Macro F1** (`0.878` equal soft vote, `0.999` weighted F1, `0.9989` accuracy on `565,576` CICIDS2017 validation flows). *Note: these saved-checkpoint scores come from a random 80/20 split with duplicate flows retained (prior to adding deduplication to `spark_transforms.py`); see Section 8.*
- **Benign-only PyTorch Autoencoder:** **0.875 ROC-AUC** (**0.557 F1** at the deployed 95th-percentile threshold).
- **`/predict` latency:** **15.9 ms p50** (`17.2 ms` p95, single-pass in-process `TestClient` including NumPy feature engineering, scaler, LightGBM, Autoencoder, and 89-feature `TreeExplainer`).

An end-to-end cybersecurity threat intelligence platform that unifies gradient-boosted flow classification, deep learning anomaly detection, Retrieval-Augmented Generation (RAG), live KL score-drift monitoring, and autonomous LLM agents into one operational system. ThreatMind classifies network flows across 15 attack classes using **`LightGBM`** (selected automatically over the `0.878` XGBoost+LightGBM equal soft vote; measured results in section 8), flags anomalous flows via a **PyTorch Autoencoder** trained on benign traffic (strong on volumetric DoS, weak on most other families), delivers exact **SHAP TreeExplainer** attributions for the served model, grounds incident analysis in **a local 18-entry CVE/advisory corpus via ChromaDB**, and exposes an interactive **SOC analyst console (`/ui`)** alongside a **LangGraph ReAct agent**.

---

## Quick Start & Repo Layout

```bash
pip install -r requirements.txt
uvicorn src.serving.api:app --port 8000   # SOC console at /ui, OpenAPI at /docs
python -m pytest -q                       # Run unit & API integration tests
python scripts/make_results.py --check    # Verify Section 8 matches reports/*.json
```

| Path | Responsibility |
|---|---|
| `src/preprocessing/` | CICIDS2017 cleaning/deduplication (`spark_transforms.py`) & 11 derived flow features (`feature_engineering.py`) |
| `src/ml/` | XGBoost/LightGBM pipeline (`pipeline.py`), benign PyTorch Autoencoder (`autoencoder.py`), metrics (`evaluation.py`), training CLI (`train.py`) |
| `src/rag/` | NVD/local CVE ingestion (`ingest.py`) & ChromaDB + LLM retriever (`retriever.py`) |
| `src/agent/` | LangGraph ReAct state graph (`graph.py`), tools (`tools.py`), and prompts (`prompts.py`) |
| `src/serving/` | FastAPI gateway (`api.py`), Pydantic schemas (`schemas.py`), and SOC web console (`static/index.html`) |
| `monitoring/` | Symmetric KL prediction-score drift detector (`drift_detector.py`) |
| `scripts/` | Autoencoder per-class audit, API latency check, sample generator, and README results checker |
| `tests/` | Unit & integration tests (baseline: 30 passing) |

---

## Table of Contents

- [1. What This Project Does](#1-what-this-project-does)
- [2. Why It Was Built](#2-why-it-was-built)
- [3. System Architecture](#3-system-architecture)
- [4. Tech Stack & Libraries](#4-tech-stack--libraries)
- [5. Data](#5-data)
- [6. Step-by-Step Pipeline](#6-step-by-step-pipeline)
- [7. Problems Faced & How We Solved Them](#7-problems-faced--how-we-solved-them)
- [8. Results & Evaluation](#8-results--evaluation)
- [9. Project Structure](#9-project-structure)
- [10. Getting Started](#10-getting-started)
- [11. API Reference](#11-api-reference)
- [12. Deployment](#12-deployment)
- [13. Connected Portfolio Projects](#13-connected-portfolio-projects)
- [14. Limitations & Known Issues](#14-limitations--known-issues)
- [15. Roadmap / Future Expansion](#15-roadmap--future-expansion)
- [16. License & Disclaimer](#16-license--disclaimer)

---

## 1. What This Project Does

Given a raw network flow record or natural language security query, ThreatMind delivers:

- **15-Class Traffic Classification**: Classifies traffic as benign or one of 14 specific attack categories (DoS Hulk, PortScan, DDoS, Slowloris, Bot, Web Attacks, etc.), serving the top-performing `LightGBM` member (`0.897` Macro F1) by default.
- **Benign-Only Anomaly Detection**: Flags flows with high reconstruction error from a PyTorch Autoencoder trained only on benign traffic. It catches volumetric DoS traffic well and most other attack families poorly (section 8).
- **Real-Time SHAP Feature Attribution**: Computes exact Shapley feature values ($O(TLD)$) on the served classifier explaining why a flow was flagged.
- **CVE & NVD Grounded Retrieval (RAG)**: Queries a local 18-entry CVE and advisory corpus indexed in ChromaDB to retrieve exploit context and CVSS severity metrics.
- **Autonomous Multi-Tool Agent (LangGraph)**: Evaluates analyst prompts by chaining in-process ML prediction, cached singleton ChromaDB RAG retrieval, and NVD API v2.0 lookups behind `X-API-Key` authentication and rate limiting.
- **Interactive SOC Console & Live KL Drift Monitor**: Serves `/ui` for browser-based flow triage & SHAP visualization and `/monitoring/drift` for symmetric KL prediction-score drift detection.

---

## 2. Why It Was Built

- **Alert Fatigue in Security Operations Centers (SOC)**: IDS/IPS systems trigger thousands of daily alerts; ~95% are benign false positives. Analysts waste hours manually triaging alerts with no ML-driven prioritization.
- **Siloed Threat Intelligence**: Flow telemetry, anomaly scoring, and CVE vulnerability databases exist in disconnected tools with no unified reasoning layer.
- **Black-Box Detection Frustration**: Traditional intrusion detection models provide binary flags without explanations, making it difficult to justify escalation decisions to incident response leads.
- **No labels for new traffic types**: Signature rulesets need labelled attacks. A benign-only autoencoder needs none, but it only detects some families (section 8).

---

## 3. System Architecture

```text
┌────────────────────────────────────────────────────────────────────────┐
│                              DATA LAYER                                │
│                                                                        │
│   CICIDS2017 (~2.83M records) ──► CLI ETL     ──► pandas/DuckDB        │
│   Hand-written CVEs           ──► JSON load   ──► ChromaDB Vector Store│
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                              ML LAYER                                  │
│                                                                        │
│   Supervised Soft-Voting Ensemble     PyTorch Autoencoder (Unsupervised)│
│   ├── MedianImputer + StandardScaler  ├── FC(256→128→64→128→256→N)     │
│   ├── XGBoost (300 trees, depth=7)    ├── Trained on Benign-only flows │
│   ├── LightGBM (300 trees, depth=7)   ├── 95th percentile error cutoff │
│   └── SHAP TreeExplainer Attribution  └── Sigmoid normalized score     │
│                                                                        │
│   MLflow Experiment Tracking (models, parameters, PR curves, metrics)  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                           SERVING LAYER                                │
│                                                                        │
│   FastAPI Gateway (:8000)             In-process single-pass serving   │
│   ├── GET  /ui (SOC Console)          ├── Pure-NumPy feature builder   │
│   ├── POST /predict (15.9 ms p50)     ├── LightGBM + Autoencoder       │
│   ├── POST /agent/query (X-API-Key)   ├── Cached TreeExplainer         │
│   └── GET  /health, /metrics,         └── Rolling KL DriftDetector     │
│            /monitoring/drift                                           │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        RAG & AGENT LAYER                               │
│                                                                        │
│   LangGraph ReAct Agent (StateGraph loop: Reason ⇄ Act ⇄ Observe)       │
│   ├── Tool 1: ml_inference  ──► In-process predictor (HTTP fallback)   │
│   ├── Tool 2: rag_retrieval ──► ChromaDB + all-MiniLM-L6-v2 embeddings │
│   └── Tool 3: nvd_lookup    ──► NVD REST API v2.0                      │
│                                                                        │
│   LLM Backends: Groq (Llama 3.3 70B), Together AI, or local Ollama     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     INFRASTRUCTURE & CI/CD                             │
│                                                                        │
│   AWS Cloud: ECR + EC2 deploy scripts (untested)                       │
│   CI/CD: GitHub Actions (Lint → Test → Docker Build → ECR → EC2 Deploy)│
│   Observability: structlog → JSON application logs (stdout)            │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Tech Stack & Libraries

| Library / Tool | Version | Purpose | Rationale |
|---|---|---|---|
| **Python** | `>=3.10` (CI `3.12`) | Core backend runtime | Modern asynchronous programming and ML stack support |
| **XGBoost** | see `requirements.txt` | Gradient boosting classifier | High-performance multi-class tree classification with GPU/multithreading |
| **LightGBM** | see `requirements.txt` | Gradient boosting classifier | Fast histogram-based tree learning complementing XGBoost diversity |
| **PyTorch** | see `requirements.txt` | Deep learning autoencoder | Neural network framework for unsupervised bottleneck reconstruction |
| **scikit-learn** | see `requirements.txt` | Pipeline & soft-voting | `VotingClassifier(voting='soft')`, imputation, and evaluation metrics |
| **SHAP** | see `requirements.txt` | Explainability | `TreeExplainer` on the served classifier delivering exact class-specific Shapley values |
| **ChromaDB** | see `requirements.txt` | Vector database | Lightweight, persistent local-first vector store for CVE/NVD chunk embeddings |
| **Sentence-Transformers**| see `requirements.txt` | Dense embeddings | `all-MiniLM-L6-v2` generating 384-dim semantic embeddings |
| **LangGraph** | see `requirements.txt` | Agent orchestration | Multi-tool ReAct state graph with explicit tool calling loops |
| **Groq / Together / Ollama** | Dynamic | LLM inference backends | High-speed, free-tier LLM providers for threat synthesis |
| **MLflow** | see `requirements.txt` | Experiment registry | Centralized tracking for model parameters, artifacts, and PR curves |
| **pandas / DuckDB** | see `requirements.txt` | Data transformations | pandas cleaning & post-checkpoint deduplication; DuckDB for label statistics. PySpark is not used |
| **FastAPI** | see `requirements.txt` | REST API & SOC UI gateway | High-throughput async API serving `/predict`, `/agent/query`, `/monitoring/drift`, and `/ui` |
| **structlog** | see `requirements.txt` | Structured logging | JSON structured application logging |
| **pytest** | see `requirements.txt` | Automated testing | Comprehensive unit and integration test suite |

---

## 5. Data

### CICIDS2017 Benchmark Dataset

- **Source**: Canadian Institute for Cybersecurity (UNB).
- **Download**: <https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset> (not committed to this repo; place the 8 CSVs in `archive/`).
- **Capture window**: Monday 3 July to Friday 7 July 2017 (8 CSV files). Nothing newer, so results say nothing about current traffic.
- **Scale**: ~2.83 Million network flow records.
- **Features**: 78 base features (packet lengths, flow duration, IAT, flags, byte counts) + 11 engineered features = **89 total features**.
- **Classes (15 Categories)**: BENIGN, DoS Hulk, PortScan, DDoS, DoS GoldenEye, FTP-Patator, SSH-Patator, DoS Slowloris, DoS Slowhttptest, Bot, Web Attack (Brute Force, XSS, SQL Injection), Infiltration, Heartbleed.
- **Engineered Higher-Order Features**:
  - `pkt_asymmetry`: $(Fwd - Bwd) / Total$ (highlights one-directional SYN floods).
  - `byte_asymmetry`: $(FwdBytes - BwdBytes) / Total$ (distinguishes exfiltration from injection).
  - `total_pkts_per_s`: $Total / Duration$ (identifies high-frequency packet bursts).
  - `syn_flag_count_ratio`: $SYN / Total$ (fingerprints pure SYN floods).
  - `iat_cv`: $\sigma_{IAT} / \mu_{IAT}$ (quantifies inter-arrival time uniformity; bots exhibit near-zero CV).
  - `fwd_header_ratio`: $FwdHeaderLen / FwdPayload$ (detects header-only probe scans).

### NVD CVE RAG Corpus

- **Source**: 18 hand-written CVE/advisory entries in `data/cve_corpus/threat_intelligence_cves.json`. `src/rag/ingest.py` can also fetch from the NVD API v2.0, but the indexed corpus did not come from it.
- **Chunking**: 512 tokens (~2,048 characters) with 64-token overlap.
- **Embedding**: `all-MiniLM-L6-v2` (384-dimensional cosine vectors).
- **Indexed Entities**: CVE ID, CVSS score, severity tier, CWE mapping, and exploit descriptions.

---

## 6. Step-by-Step Pipeline

1. **Ingestion, Deduplication & Normalization (`src/preprocessing/spark_transforms.py`)**: Raw CICIDS2017 CSVs are placed in `archive/`; the current script normalizes headers to snake_case, drops duplicate `fwd_header_len2` & constant columns, removes exact and conflicting-label duplicate flows, and performs a stratified 80/20 split (the saved checkpoint and Section 8 metrics predate this deduplication step and were evaluated on a random 80/20 split with duplicates retained).
2. **Feature Engineering (`src/preprocessing/feature_engineering.py`)**: Derives 11 higher-order asymmetric and packet density metrics (`build_single_feature_vector` mirrors `add_flow_features` in pure NumPy at serving time).
3. **Classifier, Autoencoder & Drift Baseline Training (`src/ml/train.py`)**:
   - Fits `VotingClassifier` (XGBoost + LightGBM) with capped inverse-frequency class weights and records per-member Macro F1 so `/predict` automatically serves the strongest estimator (`lgb`, `0.897` Macro F1).
   - Trains PyTorch Autoencoder exclusively on benign traffic; computes 95th-percentile reconstruction threshold and persists `models/drift_baseline.json` on retrain (`src/serving/api.py` uses a built-in validation-score fallback histogram when absent).
4. **CVE Knowledge Base Ingestion (`src/rag/ingest.py`)**: Loads the local CVE corpus into ChromaDB (`threatmind_cves`).
5. **Inference, SOC Console & Drift Monitoring (`src/serving/api.py`)**: Exposes `/ui` (interactive SOC console), `/predict` (single-pass classification + Autoencoder + TreeSHAP in `15.9 ms` p50), `/monitoring/drift` (symmetric KL divergence), and `/agent/query` (`X-API-Key` protected LangGraph ReAct investigations).

---

## 7. Problems Faced & How We Solved Them

| Problem | Impact | How We Got Around It |
|---|---|---|
| **Extreme class imbalance** (BENIGN = 80% of 2.83M records) | Accuracy is dominated by BENIGN, so macro F1 is the honest metric; the rarest attack classes (Web Attack XSS, SQL Injection, Infiltration) score lowest (section 8) | Trained a **soft-voting ensemble** (XGBoost + LightGBM). It is not measurably better than its best member (section 8), and the rarest classes still score poorly; SMOTE and focal loss are on the roadmap, not done |
| **78 raw features with inconsistent column names** | Raw CICIDS2017 CSVs had leading/trailing spaces, mixed casing, and special characters in column headers | Built `spark_transforms.py` to **programmatically rename all columns to snake_case**, cast to numeric types, and replace `inf`/`NaN` values in a single pandas pass |
| **NVD API rate limiting** (5 req/30s without API key) | Fetching many CVEs without a key is slow; the indexed corpus here is 18 hand-written entries, so this limit was never the bottleneck | The ingester supports both the NVD API and a local `data/cve_corpus/` JSON folder; this project indexes the local corpus |
| **Detecting attacks without labels** | Supervised classifiers only know the attack classes present in the training labels | Trained a **PyTorch Autoencoder exclusively on benign traffic** — high reconstruction error flags some attack families (volumetric DoS) but not others; see section 8 |
| **Autoencoder threshold selection** | A too-low threshold produced floods of false positive alerts; a too-high threshold missed subtle intrusions | Set threshold at the **95th percentile of training reconstruction errors**, balancing sensitivity vs. false positive rate. Normalized anomaly scores via sigmoid: $\text{score} = 1 / (1 + \exp(-(e/\theta - 1)))$ |
| **SHAP on ensemble was computationally slow** | The API rebuilt the explainer on every request, which dominated latency | Build `shap.TreeExplainer` **once at startup** for the served classifier (default `lgb`, or `soft_vote` ensemble member) — fast enough for real-time per-request API explanations |
| **Spark is overkill for 2.8M rows on one machine** | A JVM and Spark install adds setup cost for little benefit at this size | `spark_transforms.py` is a pandas pipeline; DuckDB is used for label statistics. There is no PySpark code path and no environment flag |

---

## 8. Results & Evaluation

_Generated by `scripts/make_results.py` from `reports/run_record.json`, `reports/ae_per_class.csv` and `reports/api_check.json`. Do not edit by hand; rerun the script after retraining or API benchmarking._

**Run:** seed 42, 2026-12-03T07:15:47+00:00 UTC. Python 3.15.2, xgboost 3.4.1, lightgbm 4.7.0, scikit-learn 1.9.1, torch 2.15.0. Platform: Windows-11-10.0.26300-SP0.

**Data:** CICIDS2017 (captured 3-7 July 2017, Monday-Friday, per the dataset documentation), 2827876 rows after cleaning: 2262300 train / 565576 validation, 89 features (including 11 engineered). Split: random 80/20 shuffle, random_state=42, no de-duplication.

### Multi-class classifier (`LightGBM` served: 0.897 Macro F1 vs `0.878` soft vote)

| Class | Precision | Recall | F1 | Val support |
|---|:---:|:---:|:---:|---:|
| BENIGN | 1.00 | 1.00 | 1.00 | 454401 |
| DoS Hulk | 1.00 | 1.00 | 1.00 | 45906 |
| PortScan | 0.99 | 1.00 | 1.00 | 31672 |
| DDoS | 1.00 | 1.00 | 1.00 | 25806 |
| DoS GoldenEye | 1.00 | 0.99 | 1.00 | 1982 |
| FTP-Patator | 1.00 | 1.00 | 1.00 | 1558 |
| SSH-Patator | 1.00 | 1.00 | 1.00 | 1201 |
| DoS slowloris | 1.00 | 0.99 | 0.99 | 1086 |
| DoS Slowhttptest | 0.99 | 1.00 | 0.99 | 1120 |
| Bot | 0.86 | 0.75 | 0.80 | 393 |
| Web Attack - Brute Force | 0.79 | 0.83 | 0.81 | 323 |
| Web Attack - XSS | 0.45 | 0.37 | 0.41 | 114 |
| Web Attack - SQL Injection * | 1.00 | 0.25 | 0.40 | 4 |
| Infiltration * | 1.00 | 0.62 | 0.77 | 8 |
| Heartbleed * | 1.00 | 1.00 | 1.00 | 2 |

- Equal soft-vote Macro F1 **0.878** (weighted F1 0.999, accuracy 0.9989).
- Macro F1 by member: xgb 0.875, lgb 0.897; equal soft vote 0.878. Because **`lgb` (0.897)** outperforms the equal soft vote (`0.878`), the FastAPI `/predict` service and `TreeExplainer` serve **`lgb`** directly by default (`SERVED_MODEL=soft_vote` overrides).
- `*` = fewer than 50 validation rows; treat those scores as anecdotes, not measurements.
- Caveats: the saved 2.83M-row checkpoint comes from a random 80/20 split prior to porting exact + conflicting-label flow deduplication into `src/preprocessing/spark_transforms.py`; `destination_port` is included as a feature.

### Benign-only autoencoder (anomaly detector)

- ROC-AUC 0.875 (attack vs benign, validation).
- At the deployed threshold (95th percentile of benign training error, scaled inputs): F1 **0.557**, precision 0.695, recall 0.465.
- Best F1 with the threshold tuned on validation labels: 0.623 (optimistic; shown for reference). Flagging every flow would score 0.329 (attack share 19.7%).

Detection by traffic type (the autoencoder never saw any attack during training):

| Class | Val rows | Flagged at deployed threshold | AUC vs benign |
|---|---:|---:|:---:|
| BENIGN (false-positive rate) | 454401 | 5.0% | - |
| DoS Hulk | 45906 | 67.6% | 0.89 |
| PortScan | 31672 | 2.6% | 0.80 |
| DDoS | 25806 | 63.7% | 0.94 |
| DoS GoldenEye | 1982 | 76.4% | 0.96 |
| FTP-Patator | 1558 | 0.4% | 0.86 |
| SSH-Patator | 1201 | 0.1% | 0.67 |
| DoS slowloris | 1086 | 68.0% | 0.94 |
| DoS Slowhttptest | 1120 | 96.2% | 0.98 |
| Bot | 393 | 2.3% | 0.66 |
| Web Attack - Brute Force | 323 | 4.6% | 0.57 |
| Web Attack - XSS | 114 | 3.5% | 0.56 |
| Web Attack - SQL Injection | 4 | 0.0% | 0.68 |
| Infiltration | 8 | 75.0% | 0.96 |
| Heartbleed | 2 | 100.0% | 1.00 |

Detection varies sharply by attack family; see the table before describing this model as general zero-day detection.

### API check (`scripts/api_check.py`)

- `/predict` with raw CICIDS fields only (engineered features computed server-side in pure NumPy), in-process FastAPI TestClient, single-pass `imputer+scaler -> lgb -> Autoencoder -> TreeExplainer`, 30 calls: p50 **15.9 ms**, p95 **17.2 ms** (startup warm-up keeps first request at 26.0 ms). It is not a multi-client load test.

| True class | Predicted | Confidence | Autoencoder flag |
|---|---|:---:|:---:|
| BENIGN | BENIGN | 1.00 | no |
| DoS Hulk | DoS Hulk | 1.00 | yes |
| PortScan | PortScan | 1.00 | no |
| Web Attack - Brute Force | Web Attack - Brute Force | 0.81 | no |
| Infiltration | Infiltration | 0.97 | yes |

### Claim Table

| Claim | Evidence file | Caveat |
|---|---|---|
| Served `LightGBM` classifier achieves `0.897` Macro F1 (`0.878` equal soft vote, `0.999` weighted F1) across 15 CICIDS2017 classes | `reports/run_record.json`, `models/pipeline.joblib` | Saved checkpoint trained on 80/20 split; `spark_transforms.py` now deduplicates flows on rerun |
| Benign-only PyTorch Autoencoder achieves `0.875` ROC-AUC (`0.557` F1 at 95th-percentile benign threshold) | `reports/run_record.json`, `reports/ae_per_class.csv`, `models/autoencoder.pt` | Strong on volumetric DoS (`64–96%` flagged), weak on PortScan/Patator/Web attacks |
| Single-pass `/predict` serves classification + Autoencoder + 89-feature `TreeExplainer` in **15.9 ms p50** (17.2 ms p95) | `reports/api_check.json`, `src/serving/api.py` | Single-process `TestClient` benchmark on local CPU |
| Live KL score drift (`/monitoring/drift`), `X-API-Key` agent auth, and SOC web console (`/ui`) are wired and tested | `src/serving/api.py`, `monitoring/drift_detector.py`, `tests/integration/test_api.py` | 18-entry local CVE ChromaDB corpus; LLM calls require configured provider key |

### Reproduce

```bash
# raw CSVs (not in the repo) go in archive/, from the CIC-IDS2017 MachineLearningCSV download
python src/preprocessing/spark_transforms.py --input archive/ --output data/processed/
python src/ml/train.py
python scripts/ae_per_class.py
python scripts/api_check.py
python scripts/make_results.py --check
```

---

## 9. Project Structure

```text
ThreatMind/
├── .github/workflows/
│   └── ci_cd.yml                   # GitHub Actions CI/CD (ruff, black, make_results --check, pytest, Docker)
├── data/cve_corpus/
│   └── threat_intelligence_cves.json # 18-entry curated CVE/advisory RAG corpus
├── monitoring/
│   └── drift_detector.py           # Symmetric KL drift detector wired to /monitoring/drift
├── reports/
│   ├── run_record.json             # Saved training/eval metrics (source of truth for Section 8)
│   ├── ae_per_class.csv            # Autoencoder per-class detection rates
│   ├── api_check.json              # /predict latency & agreement benchmark
│   ├── api_sample.json             # Full sample request & response for POST /predict
│   ├── classification_report.txt   # Per-class classifier metrics
│   └── anomaly_pr_curve.png        # Autoencoder PR curve
├── scripts/
│   ├── ae_per_class.py             # Evaluate Autoencoder per attack family
│   ├── api_check.py                # Benchmark /predict latency & label agreement
│   ├── make_api_sample.py          # Generate reports/api_sample.json
│   └── make_results.py             # Regenerate / --check Section 8 from reports/*
├── src/
│   ├── preprocessing/
│   │   ├── spark_transforms.py     # pandas/DuckDB header cleanup, deduplication & split
│   │   └── feature_engineering.py  # 11 derived packet asymmetry and density features
│   ├── ml/
│   │   ├── pipeline.py             # sklearn Pipeline: VotingClassifier (XGB+LGB) + SHAP
│   │   ├── autoencoder.py          # PyTorch Autoencoder + AnomalyDetector wrapper
│   │   ├── evaluation.py           # AUC-PR, F1, classification reports, PR curves
│   │   └── train.py                # MLflow entry point
│   ├── rag/
│   │   ├── ingest.py               # NVD API fetch + local corpus → ChromaDB upsert
│   │   └── retriever.py            # ThreatRAG: ChromaDB retrieval + LLM synthesis
│   ├── agent/
│   │   ├── graph.py                # LangGraph StateGraph ReAct loop
│   │   ├── tools.py                # Tools: in-process ml_inference, singleton rag_retrieval, nvd_lookup
│   │   └── prompts.py              # System prompts & chain-of-thought templates
│   └── serving/
│       ├── api.py                  # FastAPI: /, /ui, /predict, /agent/query, /monitoring/drift, /health, /metrics
│       ├── schemas.py              # Pydantic request and response schemas
│       └── static/index.html       # Interactive SOC analyst web console
├── tests/
│   ├── unit/                       # Unit tests (agent tools, autoencoder, pipeline)
│   └── integration/                # API integration tests (12 tests in test_api.py)
├── docker/
│   └── Dockerfile.api              # Multi-stage Python 3.12 container
├── infra/
│   └── aws_setup.sh                # AWS S3, ECR, EC2 bootstrap template
├── .env.example                    # Environment variable template
├── docker-compose.yml              # Local orchestration (API + MLflow + optional Ollama)
├── fresh_clone_test.sh             # Clean-clone verification script
├── pyproject.toml                  # Ruff, Black, Pytest, and project metadata
├── requirements.txt                # Python dependencies
├── LICENSE                         # MIT License
└── README.md                       # Project documentation
```

---

## 10. Getting Started

### Prerequisites

- Python 3.10+ (tested on 3.12 in CI)
- Docker & Docker Compose (optional, for containerized run)
- LLM Provider API Key (Groq, Together AI, or local Ollama)

### 1. Environment Setup

```bash
git clone https://github.com/RaajitSingh1306/ThreatMind.git
cd ThreatMind

python -m venv venv
# Windows (PowerShell): .\venv\Scripts\Activate.ps1
# Linux / macOS:        source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # set LLM_PROVIDER and API key
```

### 2. Run Locally (API + SOC Console)

Saved model artifacts (`models/`) and vector index (`chroma_db/`) are ready to serve out of the box:

```bash
uvicorn src.serving.api:app --reload --port 8000
```

- SOC Analyst Console: `http://localhost:8000/ui`
- Swagger UI: `http://localhost:8000/docs`

Or run via Docker Compose (API + MLflow, plus optional local Ollama):

```bash
docker compose up --build
# With local Ollama LLM:
docker compose --profile ollama up --build
```

### 3. Verify & Test

```bash
python scripts/make_results.py --check
python -m pytest -q
ruff check src/ tests/ monitoring/
```

### 4. Retrain Models & Rebuild RAG Index (Optional)

```bash
# Place raw CICIDS2017 CSVs in archive/, then:
python src/preprocessing/spark_transforms.py --input archive/ --output data/processed/
python src/ml/train.py --experiment-name threatmind-v1
python src/rag/ingest.py --corpus-dir data/cve_corpus/ --collection threatmind_cves
```

---

## 11. API Reference

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Redirects to `/ui` |
| `GET` | `/ui` | Interactive SOC analyst console (preset flows, TreeSHAP bars, drift & agent runner) |
| `GET` | `/health` | Service liveness, loaded model status, served classifier (`lgb`), and drift readiness |
| `GET` | `/metrics` | Request counts, average + `p50`/`p95` latency, and error rate |
| `GET` | `/monitoring/drift` | Rolling symmetric KL divergence on predicted class probabilities |
| `POST` | `/predict` | Single-pass multi-class classification + Autoencoder anomaly score + TreeSHAP |
| `POST` | `/agent/query` | LangGraph ReAct threat investigation (`X-API-Key` required when `THREATMIND_API_KEY` is set; 20 RPM cap) |

### Sample Payload & Response (`POST /predict`)

Send raw CICIDS2017 fields in CSV units (`flow_duration` is in microseconds; missing keys default to `0.0`). Below is validation row 5 (`PortScan`), truncated to 6 of 78 fields — see [`reports/api_sample.json`](reports/api_sample.json) for the full request and response generated by `scripts/make_api_sample.py`:

```json
{
  "features": {
    "destination_port": 1984.0,
    "flow_duration": 44.0,
    "total_fwd_packets": 1.0,
    "total_bwd_packets": 1.0,
    "total_len_fwd_packets": 0.0,
    "total_len_bwd_packets": 6.0,
    "...": "..."
  }
}
```

Returned summary (`reports/api_sample.json`): `prediction: "PortScan"` (`label_id: 2`, `confidence: 1.0`), `anomaly_score: 0.3676` (`is_anomaly: false`), plus top-10 `shap_top_features` led by `init_win_bytes_fwd` (`+2.0478`), `byte_asymmetry` (`+1.9112`), and `total_len_fwd_packets` (`+1.2743`).

Serving check: on 20 random validation rows, `/predict` agreed with the training path on 20/20 labels (max confidence difference `0.0000`).

---

## 12. Deployment

### AWS Cloud Architecture
- **AWS S3 / ECR / EC2**: `infra/aws_setup.sh` is an unlaunched bootstrap template (no code reads/writes S3; ECR and EC2 stages have not been run against AWS).

### GitHub Actions CI/CD Pipeline
`.github/workflows/ci_cd.yml` runs on every push/PR:
`Lint (ruff + black --check)` $\rightarrow$ `make_results.py --check` & `pytest tests/` (unit + 12 integration tests) $\rightarrow$ `Docker Build` (on `main`) $\rightarrow$ `Push ECR` / `Deploy EC2` (skipped without AWS secrets).

---

## 13. Connected Portfolio Projects

- [Credit Default Predictor](https://github.com/RaajitSingh1306/Credit-Default-Predictor)
- [NSEI Daily Stock Pipeline](https://github.com/RaajitSingh1306/NSEI-Daily-Stock-Pipeline)
- [SEBI RAG Bot](https://github.com/RaajitSingh1306/sebi-rag-bot)
- [Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)

---

## 14. Limitations & Known Issues

See Section 8 for dataset split, rare-class support, Autoencoder family-specificity, and `lgb` selection caveats. Operational notes:

- **Static capture window**: CICIDS2017 was captured in July 2017 and does not reflect modern encrypted/C2 traffic patterns.
- **RAG corpus & LLM key**: the indexed ChromaDB corpus holds 18 curated CVE/advisory entries; `/agent/query` requires `GROQ_API_KEY`, `TOGETHER_API_KEY`, or a local Ollama instance.
- **Security**: set `THREATMIND_API_KEY` and `CORS_ORIGINS` in `.env` before exposing the API outside localhost.

---

## 15. Roadmap / Future Expansion

- [ ] **SMOTE / Focal Loss Implementation**: Rebalance minority attack distributions to improve recall on rare attack classes (XSS, SQL injection, Infiltration).
- [ ] **Streaming Kafka Ingestion**: Process live Zeek / Suricata network flows via Apache Kafka.
- [ ] **MITRE ATT&CK Knowledge Graph**: Construct graph relationships linking CVE vulnerabilities to ATT&CK tactics, techniques, and procedures (TTPs).
- [ ] **Multi-Turn Incident Investigation**: Add persistent session memory for continuous SOC analyst investigations.

---

## 16. License & Disclaimer

### License
This project is licensed under the [MIT License](LICENSE).

### Disclaimer
This software is intended strictly for cybersecurity defense research, educational modeling, and incident triage demonstration. It must not be utilized for malicious activities or unauthorized network intrusion.
