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
- **LoRA Fine-Tuned NLP Classifier**: Fine-tunes DistilBERT using Parameter-Efficient Fine-Tuning (PEFT/LoRA) to classify natural language threat descriptions into top-20 Common Weakness Enumeration (CWE) categories.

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
│   CICIDS2017 (~2.83M records) ──► Airflow DAG ──► PySpark/DuckDB       │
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
| **PySpark / DuckDB** | `^3.5.0` / `^0.9.2` | Data transformations | PySpark for production big data; DuckDB for lightweight local development |
| **PEFT / Transformers** | `^0.8.2` / `^4.37.2` | LoRA fine-tuning | Parameter-efficient fine-tuning on DistilBERT for threat text classification |
| **FastAPI** | `^0.109.0` | REST API gateway | High-throughput async API with Pydantic schemas and OpenAPI docs |
| **structlog** | `^24.1.0` | Structured logging | JSON structured logging routed to AWS CloudWatch |
| **pytest** | `^8.0.0` | Automated testing | Comprehensive unit and integration test suite |

---

## 5. Data

### CICIDS2017 Benchmark Dataset

- **Source**: Canadian Institute for Cybersecurity (UNB).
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
5. **LoRA Fine-Tuning (`src/finetuning/train_lora.py`)**: Fine-tune DistilBERT via PEFT/LoRA (rank=8, alpha=32) for text classification into top-20 CWE categories.
6. **Inference & Serving (`src/serving/api.py`)**: Expose endpoints via FastAPI: `/predict` for classification + anomaly scoring + SHAP, and `/agent/query` for autonomous LangGraph ReAct investigations.

---

## 7. Problems Faced & How We Solved Them

| Problem | Impact | How We Got Around It |
|---|---|---|
| **Extreme class imbalance** (BENIGN = 80% of 2.83M records) | Accuracy is dominated by BENIGN, so macro F1 is the honest metric; the rarest attack classes (Web Attack XSS, SQL Injection, Infiltration) score lowest (section 8) | Trained a **soft-voting ensemble** (XGBoost + LightGBM). It is not measurably better than its best member (section 8), and the rarest classes still score poorly; SMOTE and focal loss are on the roadmap, not done |
| **78 raw features with inconsistent column names** | Raw CICIDS2017 CSVs had leading/trailing spaces, mixed casing, and special characters in column headers | Built `spark_transforms.py` to **programmatically rename all columns to snake_case**, cast to numeric types, and replace `inf`/`NaN` values in a single PySpark/DuckDB vectorized pass |
| **NVD API rate limiting** (5 req/30s without API key) | Fetching many CVEs without a key is slow; the indexed corpus here is 18 hand-written entries, so this limit was never the bottleneck | The ingester supports both the NVD API and a local `data/cve_corpus/` JSON folder; this project indexes the local corpus |
| **Detecting attacks without labels** | Supervised classifiers only know the attack classes present in the training labels | Trained a **PyTorch Autoencoder exclusively on benign traffic** — high reconstruction error flags some attack families (volumetric DoS) but not others; see section 8 |
| **Autoencoder threshold selection** | A too-low threshold produced floods of false positive alerts; a too-high threshold missed subtle intrusions | Set threshold at the **95th percentile of training reconstruction errors**, balancing sensitivity vs. false positive rate. Normalized anomaly scores via sigmoid: $\text{score} = 1 / (1 + \exp(-(e/\theta - 1)))$ |
| **SHAP on ensemble was computationally slow** | The API rebuilt the explainer on every request, which dominated latency | Build the `shap.TreeExplainer` **once at startup** for the XGBoost member only — fast enough for real-time per-request API explanations |
| **PySpark dependency too heavy for local dev** (~1GB) | Local development required installing full Java/Hadoop Spark stacks just to run transforms | Implemented a **DuckDB fallback** (`DuckDB for local dev, PySpark for production`) that runs identical SQL transforms without JVM overhead, controlled via an environment flag |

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
python src/ml/train.py --experiment-name threatmind-v2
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
│       ├── ingest_cicids.py        # Airflow DAG: download → validate → PySpark clean → Parquet
│       └── train_pipeline.py       # Airflow DAG: load Parquet → train models → log to MLflow
├── src/
│   ├── preprocessing/
│   │   ├── spark_transforms.py     # PySpark/DuckDB header cleanup and type-casting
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
│   │   └── train_lora.py           # PEFT LoRA fine-tuning on DistilBERT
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

### 2. Preprocess Data (DuckDB Local Mode)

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

```json
{
  "features": {
    "flow_duration": 0.002,
    "total_fwd_packets": 1,
    "total_backward_packets": 0,
    "pkt_asymmetry": 1.0,
    "syn_flag_count_ratio": 1.0
  }
}
```

### Sample Response (`POST /predict`)

```json
{
  "prediction": "DoS",
  "confidence": 0.94,
  "anomaly_score": 0.73,
  "is_anomaly": true,
  "top_features": [
    {"feature": "pkt_asymmetry", "attribution": 0.38},
    {"feature": "syn_flag_count_ratio", "attribution": 0.29}
  ]
}
```

---

## 12. Deployment

### AWS Cloud Architecture
- **AWS S3**: `infra/aws_setup.sh` creates a bucket; no code currently reads or writes it.
- **AWS ECR**: Docker image registry for multi-stage API containers.
- **AWS EC2 (t3.medium)**: Production API host managed with systemd or Docker.
- **AWS CloudWatch**: A metric helper and drift detector exist in `monitoring/`; the API does not call them.

### GitHub Actions CI/CD Pipeline
The repository features a 5-stage automated GitHub Actions workflow (`.github/workflows/ci_cd.yml`):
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

- **Minority Attack Recall**: Rare attack types (Heartbleed, Infiltration, Web Attacks) have low sample representations in CICIDS2017, yielding lower minority recall.
- **NVD API Rate Limits**: Unauthenticated queries to the NVD API are throttled to 5 requests per 30 seconds.
- **Fixed Anomaly Cutoff**: The 95th percentile reconstruction error threshold is fixed; dynamic regime-adaptive cutoffs are not yet implemented.
- **Single-Turn Agent Conversations**: The LangGraph ReAct agent evaluates queries independently; multi-turn persistent incident tracking is currently stateless.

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
