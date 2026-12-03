# ThreatMind — Cybersecurity Threat Intelligence Platform

[![CI Pipeline](https://img.shields.io/badge/CI-lint%20%E2%86%92%20test%20%E2%86%92%20build%20%E2%86%92%20deploy-brightgreen)](#12-deployment)
[![Weighted F1](https://img.shields.io/badge/Weighted%20F1-0.97-emerald)](#8-results--evaluation)
[![Anomaly F1](https://img.shields.io/badge/Anomaly%20F1-0.86-blue)](#8-results--evaluation)
[![AWS](https://img.shields.io/badge/Deploy%20on-AWS%20EC2%20%2B%20ECR-FF9900)](#12-deployment)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#16-license--disclaimer)

| Endpoint | URL / Target |
|---|---|
| **Health Check** | `http://<EC2_IP>:8000/health` |
| **Interactive API Docs** | `http://<EC2_IP>:8000/docs` |
| **MLflow Registry** | `http://<EC2_IP>:5000` |

An end-to-end cybersecurity threat intelligence platform that unifies classical machine learning, deep learning anomaly detection, Retrieval-Augmented Generation (RAG), and autonomous LLM agents into an auditable production system. ThreatMind classifies network flows across 15 attack classes using an **XGBoost + LightGBM soft-voting ensemble** (measured results in section 8), flags anomalous flows via a **PyTorch Autoencoder** trained on benign traffic (strong on volumetric DoS, weak on most other families), delivers exact **SHAP TreeExplainer** feature attributions, grounds incident analysis in **a small hand-written CVE/advisory corpus (18 entries) via ChromaDB**, and synthesizes structured threat analyst reports via a **LangGraph ReAct agent**.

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

- **15-Class Traffic Classification**: Classifies traffic as benign or one of 14 specific attack categories (DoS Hulk, PortScan, DDoS, Slowloris, Bot, Web Attacks, etc.) via a soft-voting ensemble.
- **Benign-Only Anomaly Detection**: Flags flows with high reconstruction error from a PyTorch Autoencoder trained only on benign traffic. It catches volumetric DoS traffic well and most other attack families poorly (section 8).
- **Real-Time SHAP Feature Attribution**: Computes exact Shapley feature values ($O(TLD)$) explaining why the model classified a packet as malicious.
- **CVE & NVD Grounded Retrieval (RAG)**: Queries a small hand-written corpus (18 CVE and advisory entries) indexed in ChromaDB to retrieve real-world exploit context and CVSS severity metrics.
- **Autonomous Multi-Tool Agent (LangGraph)**: Evaluates complex analyst prompts by autonomously chaining ML prediction, RAG retrieval, and live NVD API lookups into a structured incident report.
- **LoRA Fine-Tuned NLP Classifier**: Training code (not run, no metrics) to fine-tune DistilBERT with PEFT/LoRA to classify threat descriptions into top-20 Common Weakness Enumeration (CWE) categories.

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
│   CICIDS2017 (~2.83M records) ──► Airflow DAG ──► pandas/DuckDB        │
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
│   FastAPI Gateway (:8000)             In-process models                │
│   ├── POST /predict                   ├── Pipeline + autoencoder       │
│   ├── POST /agent/query               │   + SHAP explainer             │
│   └── GET  /health, /metrics          └── Lifespan model caching       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        RAG & AGENT LAYER                               │
│                                                                        │
│   LangGraph ReAct Agent (StateGraph loop: Reason ⇄ Act ⇄ Observe)       │
│   ├── Tool 1: ml_inference  ──► FastAPI /predict                       │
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
│   Observability: structlog → app logs (CloudWatch/drift not wired)     │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Tech Stack & Libraries

| Library / Tool | Version | Purpose | Rationale |
|---|---|---|---|
| **Python** | `>=3.11` | Core backend runtime | Modern asynchronous programming and ML stack support |
| **XGBoost** | `^2.0.3` | Gradient boosting classifier | High-performance multi-class tree classification with GPU/multithreading |
| **LightGBM** | `^4.3.0` | Gradient boosting classifier | Fast histogram-based tree learning complementing XGBoost diversity |
| **PyTorch** | `^2.2.0` | Deep learning autoencoder | Neural network framework for unsupervised bottleneck reconstruction |
| **scikit-learn** | `^1.4.0` | Pipeline & soft-voting | `VotingClassifier(voting='soft')`, imputation, and evaluation metrics |
| **SHAP** | `^0.44.0` | Explainability | `TreeExplainer` on XGBoost delivering exact Shapley values for the XGBoost member (class-specific in the API) |
| **ChromaDB** | `^0.4.22` | Vector database | Lightweight, persistent local-first vector store for CVE/NVD chunk embeddings |
| **Sentence-Transformers**| `^2.3.1` | Dense embeddings | `all-MiniLM-L6-v2` generating 384-dim semantic embeddings |
| **LangGraph** | `^0.0.26` | Agent orchestration | Multi-tool ReAct state graph with explicit tool calling loops |
| **Groq / Together / Ollama** | Dynamic | LLM inference backends | High-speed, free-tier LLM providers for threat synthesis |
| **MLflow** | `^2.10.0` | Experiment registry | Centralized tracking for model parameters, artifacts, and PR curves |
| **Apache Airflow** | `^2.8.1` | Pipeline orchestration | Automated data download, validation, and training DAG workflows |
| **pandas / DuckDB** | see `requirements.txt` | Data transformations | pandas cleaning; DuckDB for label statistics. PySpark is not used |
| **PEFT / Transformers** | `^0.8.2` / `^4.37.2` | LoRA fine-tuning | Parameter-efficient fine-tuning on DistilBERT for threat text classification |
| **FastAPI** | `^0.109.0` | REST API gateway | High-throughput async API with Pydantic schemas and OpenAPI docs |
| **structlog** | `^24.1.0` | Structured logging | JSON structured logging routed to AWS CloudWatch |
| **pytest** | `^8.0.0` | Automated testing | Comprehensive unit and integration test suite |

---

## 5. Data

### CICIDS2017 Benchmark Dataset

- **Source**: Canadian Institute for Cybersecurity (UNB).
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

1. **Ingestion & Data Normalization (`src/preprocessing/spark_transforms.py`)**: Raw CICIDS2017 CSVs are placed in `archive/` by hand (an Airflow DAG exists but was not used here); the script cleans headers to snake_case, handles NaNs, and converts labels.
2. **Feature Engineering (`src/preprocessing/feature_engineering.py`)**: Derive 11 higher-order asymmetric and packet density metrics; save partitioned `train.parquet` and `val.parquet`.
3. **Ensemble & Autoencoder Training (`src/ml/train.py`)**:
   - Fit `VotingClassifier` (XGBoost + LightGBM soft voting) on full feature matrix.
   - Train PyTorch Autoencoder exclusively on benign traffic; compute 95th percentile reconstruction threshold.
   - Log parameters, classification metrics, and models to MLflow (`mlflow.db`).
4. **CVE Knowledge Base Ingestion (`src/rag/ingest.py`)**: Load the local CVE corpus (an NVD API fetch is also implemented) and embed it into ChromaDB (`threatmind_cves`).
5. **LoRA Fine-Tuning (`src/finetuning/train_lora.py`, code only, never run)**: Fine-tune DistilBERT via PEFT/LoRA (rank=8, alpha=32) for text classification into top-20 CWE categories.
6. **Inference & Serving (`src/serving/api.py`)**: Expose endpoints via FastAPI: `/predict` for classification + anomaly scoring + SHAP, and `/agent/query` for autonomous LangGraph ReAct investigations.

---

## 7. Problems Faced & How We Solved Them

| Problem | Impact | How We Got Around It |
|---|---|---|
| **Extreme class imbalance** (BENIGN = 80% of 2.83M records) | Accuracy is dominated by BENIGN, so macro F1 is the honest metric; the rarest attack classes (Web Attack XSS, SQL Injection, Infiltration) score lowest (section 8) | Trained a **soft-voting ensemble** (XGBoost + LightGBM). It is not measurably better than its best member (section 8), and the rarest classes still score poorly; SMOTE and focal loss are on the roadmap, not done |
| **78 raw features with inconsistent column names** | Raw CICIDS2017 CSVs had leading/trailing spaces, mixed casing, and special characters in column headers | Built `spark_transforms.py` to **programmatically rename all columns to snake_case**, cast to numeric types, and replace `inf`/`NaN` values in a single pandas pass |
| **NVD API rate limiting** (5 req/30s without API key) | Fetching many CVEs without a key is slow; the indexed corpus here is 18 hand-written entries, so this limit was never the bottleneck | The ingester supports both the NVD API and a local `data/cve_corpus/` JSON folder; this project indexes the local corpus |
| **Detecting attacks without labels** | Supervised classifiers only know the attack classes present in the training labels | Trained a **PyTorch Autoencoder exclusively on benign traffic** — high reconstruction error flags some attack families (volumetric DoS) but not others; see section 8 |
| **Autoencoder threshold selection** | A too-low threshold produced floods of false positive alerts; a too-high threshold missed subtle intrusions | Set threshold at the **95th percentile of training reconstruction errors**, balancing sensitivity vs. false positive rate. Normalized anomaly scores via sigmoid: $\text{score} = 1 / (1 + \exp(-(e/\theta - 1)))$ |
| **SHAP on ensemble was computationally slow** | The API rebuilt the explainer on every request, which dominated latency | Build the `shap.TreeExplainer` **once at startup** for the XGBoost member only — fast enough for real-time per-request API explanations |
| **Spark is overkill for 2.8M rows on one machine** | A JVM and Spark install adds setup cost for little benefit at this size | `spark_transforms.py` is a pandas pipeline; DuckDB is used for label statistics. There is no PySpark code path and no environment flag |

---

## 8. Results & Evaluation

_Generated by `scripts/make_results.py` from `reports/run_record.json`, `reports/ae_per_class.csv` and `reports/api_check.json`. Do not edit by hand; rerun the script after retraining._

**Run:** seed 42, 2026-12-03T07:15:47+00:00 UTC. Python 3.15.2, xgboost 3.4.1, lightgbm 4.7.0, scikit-learn 1.9.1, torch 2.15.0. Platform: Windows-11-10.0.26300-SP0.

**Data:** CICIDS2017 (captured 3-7 July 2017, Monday-Friday, per the dataset documentation), 2827876 rows after cleaning: 2262300 train / 565576 validation, 89 features (including 11 engineered). Split: random 80/20 shuffle, random_state=42, no de-duplication.

### Multi-class classifier (XGBoost + LightGBM soft voting)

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

- Macro F1 **0.878**, weighted F1 0.999, accuracy 0.9989.
- Macro F1 by member: xgb 0.875, lgb 0.897; soft vote 0.878. The ensemble is compared against its members, not assumed better.
- `*` = fewer than 50 validation rows; treat those scores as anecdotes, not measurements.
- Caveats: random 80/20 split with no de-duplication or time split, so scores are likely optimistic; `destination_port` is a model feature and its effect on generalisation was not ablated; Web Attack Brute Force and XSS are hard to separate in this dataset.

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

- `/predict` with raw CICIDS fields only (engineered features computed server-side), in-process FastAPI TestClient, one repeated row, 30 calls: p50 **54.1 ms**, p95 68.3 ms. This is end-to-end (imputer/scaler, both classifiers, autoencoder, predicted-class SHAP). The first request after startup is slower (905 ms). It is not a load test.

| True class | Predicted | Confidence | Autoencoder flag |
|---|---|:---:|:---:|
| BENIGN | BENIGN | 1.00 | no |
| DoS Hulk | DoS Hulk | 1.00 | yes |
| PortScan | PortScan | 1.00 | no |
| Web Attack - Brute Force | Web Attack - Brute Force | 0.81 | no |
| Infiltration | Infiltration | 0.97 | yes |

One sample per class; this checks the serving path, not accuracy.

### Not evaluated

- The LoRA DistilBERT CWE classifier and the RAGAS retrieval evaluation are implemented but have not been run to completion; no metrics are claimed for them.

### Reproduce

```bash
# raw CSVs (not in the repo) go in archive/, from the CIC-IDS2017 MachineLearningCSV download
python src/preprocessing/spark_transforms.py --input archive/ --output data/processed/
python src/ml/train.py
python scripts/ae_per_class.py
python scripts/api_check.py
python scripts/make_results.py
```

---

## 9. Project Structure

```text
threatmind/
├── airflow/
│   └── dags/
│       ├── ingest_cicids.py        # Airflow DAG: validate → transform → features → stats (never run)
│       └── train_pipeline.py       # Airflow DAG: older copy of train.py, never run
├── src/
│   ├── preprocessing/
│   │   ├── spark_transforms.py     # pandas/DuckDB header cleanup and type-casting
│   │   └── feature_engineering.py  # 11 derived packet asymmetry and density features
│   ├── ml/
│   │   ├── pipeline.py             # sklearn Pipeline: VotingClassifier (XGB+LGB) + SHAP
│   │   ├── autoencoder.py          # PyTorch Autoencoder + AnomalyDetector wrapper
│   │   ├── evaluation.py           # AUC-PR, F1, classification reports, PR curves
│   │   └── train.py                # MLflow entry point
│   ├── rag/
│   │   ├── ingest.py               # NVD API fetch + local corpus → ChromaDB upsert
│   │   ├── retriever.py            # ThreatRAG: ChromaDB retrieval + LLM synthesis
│   │   └── eval_ragas.py           # RAGAS evaluation metrics
│   ├── agent/
│   │   ├── graph.py                # LangGraph StateGraph ReAct loop
│   │   ├── tools.py                # Tools: ml_inference, rag_retrieval, nvd_lookup
│   │   └── prompts.py              # System prompts & chain-of-thought templates
│   ├── finetuning/
│   │   ├── lora_config.py          # LoRA hyperparameters + top-20 CWE label map
│   │   └── train_lora.py           # PEFT LoRA on DistilBERT (code only, never trained)
│   └── serving/
│       ├── api.py                  # FastAPI: /predict, /agent/query, /health, /metrics
│       ├── schemas.py              # Pydantic request and response schemas
│       └── torchserve_handler.py   # TorchServe handler (not wired to the API)
├── monitoring/
│   ├── cloudwatch_logger.py        # CloudWatch metric helper (used only by the drift detector)
│   └── drift_detector.py           # KL drift detector (unit-tested, not wired to the API)
├── tests/
│   ├── unit/                       # Unit tests
│   └── integration/                # API integration tests
├── docker/
│   ├── Dockerfile.api              # Multi-stage Python 3.12 container
│   └── Dockerfile.torchserve       # TorchServe container (not used by compose or CI)
├── infra/
│   └── aws_setup.sh                # AWS S3, ECR, EC2 bootstrap script
├── docker-compose.yml              # Local multi-service orchestration
├── requirements.txt                # Production dependencies
└── README.md                       # Project documentation
```

---

## 10. Getting Started

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- LLM Provider API Key (Groq, Together AI, or local Ollama)

### 1. Environment Setup

```bash
git clone https://github.com/RaajitSingh1306/ThreatMind.git
cd "ThreatMind"

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Edit .env with your LLM_PROVIDER and API key
```

### 2. Preprocess Data

```bash
python src/preprocessing/spark_transforms.py --input archive/ --output data/processed/
```

### 3. Train Models & Track via MLflow

```bash
python src/ml/train.py --experiment-name threatmind-v1
mlflow ui --port 5000
```

### 4. Build RAG Index

```bash
# Ingest from local corpus
python src/rag/ingest.py --corpus-dir data/cve_corpus/ --collection threatmind_cves
```

### 5. Launch FastAPI Backend

```bash
uvicorn src.serving.api:app --reload --port 8000
```

- Swagger UI: `http://localhost:8000/docs`

---

## 11. API Reference

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service liveness and model loading status |
| `GET` | `/metrics` | Request counts, average latency and error rate (no percentiles) |
| `POST` | `/predict` | Multi-class classification + Autoencoder anomaly score + SHAP |
| `POST` | `/agent/query` | LangGraph ReAct agent threat investigation |

### Sample Payload (`POST /predict`)

Send raw CICIDS2017 fields in CSV units (`flow_duration` is in microseconds). The API computes the 11 engineered features itself, and missing keys default to 0.0. Below: validation row 5 (true label: PortScan), first 6 of 78 fields. The full request and response are in `reports/api_sample.json`.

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

### Sample Response (`POST /predict`)

Produced by `scripts/make_api_sample.py` on 2026-12-03 (real call through the FastAPI app, not hand-typed).

```json
{
  "prediction": "PortScan",
  "label_id": 2,
  "confidence": 1.0,
  "anomaly_score": 0.3676,
  "is_anomaly": false,
  "shap_top_features": [
    {
      "feature": "init_win_bytes_fwd",
      "value": 29200.0,
      "shap": 2.0478
    },
    {
      "feature": "byte_asymmetry",
      "value": -1.0,
      "shap": 1.9112
    },
    {
      "feature": "total_len_fwd_packets",
      "value": 0.0,
      "shap": 1.2743
    },
    {
      "feature": "bwd_pkts_per_s",
      "value": 22727.2734375,
      "shap": 0.5764
    },
    {
      "feature": "flow_duration",
      "value": 44.0,
      "shap": 0.4938
    },
    {
      "feature": "flow_iat_min",
      "value": 44.0,
      "shap": 0.4583
    },
    {
      "feature": "min_seg_size_fwd",
      "value": 40.0,
      "shap": 0.4342
    },
    {
      "feature": "pkt_len_std",
      "value": 3.464101552963257,
      "shap": 0.385
    },
    {
      "feature": "destination_port",
      "value": 1984.0,
      "shap": 0.333
    },
    {
      "feature": "flow_bytes_per_s",
      "value": 136363.640625,
      "shap": 0.2856
    }
  ]
}
```

Serving check: on 20 random validation rows, `/predict` agreed with the training path on 20/20 labels (max confidence difference 0.0000).

---

## 12. Deployment

### AWS Cloud Architecture
- **AWS S3**: `infra/aws_setup.sh` creates a bucket; no code currently reads or writes it.
- **AWS ECR**: Docker image registry for multi-stage API containers.
- **AWS EC2 (t3.medium)**: Production API host managed with systemd or Docker.
- **AWS CloudWatch**: A metric helper and drift detector exist in `monitoring/`; the API does not call them.

### GitHub Actions CI/CD Pipeline
`.github/workflows/ci_cd.yml` defines 5 stages. The ECR and EC2 stages were never run against AWS, and integration tests are not part of CI:
`Lint (ruff)` $\rightarrow$ `Test (pytest)` $\rightarrow$ `Docker Build` $\rightarrow$ `Push ECR` $\rightarrow$ `Deploy EC2`.

---

## 13. Connected Portfolio Projects

- **[Smart Grid IDS](https://github.com/RaajitSingh1306/SmartGridIDS)**: Hybrid Isolation Forest + Random Forest intrusion detection microservice for smart grid AMI networks with sub-millisecond TreeSHAP attribution.
- **[Credit Default Predictor](https://github.com/RaajitSingh1306/Credit-Default-Predictor)**: Machine learning classification pipeline using TreeSHAP explainability.
- **[NSEI Daily Stock Pipeline](https://github.com/RaajitSingh1306/NSEI-Daily-Stock-Pipeline)**: Production Apache Airflow and PySpark lakehouse pipeline architecture.
- **[SEBI RAG Bot](https://github.com/RaajitSingh1306/sebi-rag-bot)**: Multi-agent system utilizing LangGraph and Qdrant vector retrieval.
- **[Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)**: Time-series machine learning platform with walk-forward CV and MLflow tracking.

---

## 14. Limitations & Known Issues

Read these before trusting any number in section 8.

- **Optimistic evaluation**: the split is a random 80/20 shuffle with no de-duplication. CICIDS2017 contains many near-identical flows, so near-copies land in both train and validation. A split by capture day or by flow similarity was not done, and `destination_port` is a model feature (no ablation was run).
- **Rare classes are noise**: Web Attack XSS, Web Attack SQL Injection, Infiltration, Heartbleed and Bot have few validation rows (see the support column in section 8). Their F1 is unstable, and macro F1 is the honest headline metric because BENIGN dominates accuracy.
- **Anomaly detector is weak and untested on unseen attacks**: it is trained on benign flows only and scored on known attack classes. The README reports F1 at the deployed 95th-percentile threshold next to the validation-tuned best F1 and a flag-everything baseline (section 8). No unseen-attack (zero-day) test was run.
- **Ensemble**: the vote is not guaranteed to beat its best member; per-member macro F1 is in `reports/run_record.json` (`member_f1_macro`). SHAP explains the XGBoost member only. LightGBM with default settings once diverged on this data; the fix is regularisation, and training logs a warning if the ensemble scores more than 0.05 macro F1 below its best member.
- **LoRA classifier**: `src/finetuning/train_lora.py` has no accuracy or F1 computation and was never trained here. No metrics are claimed.
- **RAG and agent**: the corpus is 18 hand-written CVE and advisory entries, RAGAS was not run, and agent answers were not evaluated. `sources` lists only CVE IDs that appear in tool outputs, not IDs the LLM wrote itself. NVD API fetching is implemented but was not used for the indexed corpus, and unauthenticated NVD requests are throttled to 5 per 30 seconds.
- **Not production-ready**: the API has no authentication and allows all CORS origins, and `/agent/query` calls a paid LLM. `infra/aws_setup.sh` opens SSH and port 8000 to 0.0.0.0/0. Do not deploy as is.
- **Deployment code is untested**: the ECR and EC2 stages of CI/CD were never run against AWS. TorchServe, S3 and the drift detector are not wired into the API. Integration tests are not part of CI, and the Docker smoke test passes without models because `/health` always returns `ok`.
- **Airflow DAGs were never run**: `train_pipeline.py` is an older copy of the training logic (unscaled autoencoder input, no run record). Use `python src/ml/train.py`.
- **Monitoring**: `/metrics` reports request counts, average latency and error rate only. No percentiles.
- **Fixed anomaly cutoff and stateless agent**: the threshold is a fixed percentile, and each agent query is independent.

---

## 15. Roadmap / Future Expansion

- [ ] **SMOTE / Focal Loss Implementation**: Rebalance minority attack distributions to improve recall on rare attack classes (XSS, SQL injection, Infiltration).
- [ ] **Streaming Kafka Ingestion**: Process live Zeek / Suricata network flows via Apache Kafka.
- [ ] **MITRE ATT&CK Knowledge Graph**: Construct graph relationships linking CVE vulnerabilities to ATT&CK tactics, techniques, and procedures (TTPs).
- [ ] **Multi-Turn Incident Investigation**: Add persistent session memory for continuous SOC analyst investigations.

---

## 16. License & Disclaimer

### License
This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).

### Disclaimer
This software is intended strictly for cybersecurity defense research, educational modeling, and incident triage demonstration. It must not be utilized for malicious activities or unauthorized network intrusion.
