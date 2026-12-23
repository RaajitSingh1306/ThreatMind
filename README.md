# ThreatMind — Cybersecurity Threat Intelligence Platform

**Status:** Partial   ·   **Demo:** none (runs locally at `http://localhost:8000/ui`; AWS deployment is designed only)   ·   **Repo:** [GitHub](https://github.com/RaajitSingh1306/ThreatMind)

Classifies network flows, flags anomalies via a benign-only PyTorch Autoencoder, explains alerts with exact `TreeSHAP`, and grounds incident triage in a local 18-entry CVE ChromaDB corpus. **Headline (deduplicated CICIDS2017, no `destination_port`, Mon–Thu train → Fri unseen-attack binary test, 614,846 flows):** served **`lgb_binary` reaches ROC-AUC `0.8855`, PR-AUC `0.8189`, F1 `0.5767`** (recall `0.4618`, Fri benign FPR `0.0780`; catches `79.4%` of unseen `DDoS` but only `1.4%` of `Bot` and `1.1%` of `PortScan`). The benign-only autoencoder reaches **ROC-AUC `0.8132`** (`0.4749` F1). See [Section 8](#8-results--evaluation) below.

## Problem

SOC analysts face thousands of daily network alerts with little context explaining *why* a flow was flagged or which vulnerabilities apply. This project supports **flow triage, anomaly flagging, SHAP explanation, and CVE lookup** inside a single local console (`/ui`) and API (`/predict`, `/agent/query`).

## Dataset

- **Flow dataset:** CICIDS2017 (`MachineLearningCSV`, captured 3–7 July 2017), ~2.83M raw rows (`2,827,876` after cleaning → **`2,519,404`** after exact + conflicting-label deduplication), **78 features** in the served model (after dropping `destination_port` and redundant zero-variance columns, including 11 engineered).
- **Target:** Binary attack vs benign (`0 = BENIGN`, `1 = ATTACK`, headline Mon–Thu → Fri served model) and 15 classes (`BENIGN` + 14 attack families, secondary 70/30 per-class evaluation).
- **RAG corpus:** Local 18-entry curated CVE/advisory JSON (`data/cve_corpus/threat_intelligence_cves.json`).
- **License:** CICIDS2017 academic/research terms (University of New Brunswick / Kaggle). Verify terms before redistribution.

## Data transformations

- **Preprocessing** (`scripts/retrain_honest.py`, `src/preprocessing/spark_transforms.py`): exact + conflicting-label deduplication removed **308,472** rows (`2,827,876 → 2,519,404`), dropped `destination_port` and redundant zero-variance columns, and added 11 derived flow features (`78` features total).
- **Headline split:** Day-based **Mon–Thu train → Fri test** (binary attack vs benign; Friday's `DDoS`, `PortScan`, and `Bot` are unseen attack families).
- **Secondary split:** **70/30 within-day row order** (no `Timestamp` column in CSVs) for per-class scores; 9 of 15 classes landed entirely or `< 20` on one side and are excluded from Macro F1.
- **Remaining caveat:** CICIDS2017 MachineLearningCSV files contain no `Timestamp` column, so within-day ordering relies on row position.

## Data limitations

- **No `Timestamp` column in CSVs:** CICIDS2017 MachineLearningCSV files start at `Destination Port`, so within-day ordering relies on row position rather than timestamps.
- **Unseen attacks outside DDoS:** On the held-out Friday split, the model detects `79.4%` of `DDoS` but only `1.4%` of `Bot` and `1.1%` of `PortScan` (with a `7.8%` benign FPR).
- **Attack blocks in 70/30 split:** 9 of 15 classes land completely (or `< 20` rows) on one side of a within-day 70/30 cut and are excluded from secondary Macro F1.
- **Small local RAG corpus:** Only 18 hand-curated CVE entries in ChromaDB (live NVD API v2.0 lookup requires network access).

## Approach

- **Baselines:** `xgb_binary` (ROC-AUC `0.8462`), equal `soft_vote` (`0.8598`), and benign-only PyTorch Autoencoder (`0.8132`).
- **Final served models:** **`lgb_binary`** (binary `0 = BENIGN`, `1 = ATTACK`, ROC-AUC `0.8855`, PR-AUC `0.8189`, F1 `0.5767` on Friday unseen attacks) + benign-only **PyTorch Autoencoder** (`FC 256→128→64→128→256→N`, 95th-percentile benign threshold).
- **Why chosen:** LightGBM was kept as the default served model family by prior convention (same fast cached `TreeExplainer` SHAP path), not selected by comparing Friday test scores. Both committed artifacts (`models/pipeline.joblib` 1.71 MB, `models/autoencoder.pt` 0.49 MB) load cleanly without raw CSVs.

## System design and implementation

```mermaid
flowchart LR
    A[CICIDS2017 CSVs] --> B[Clean & Engineer<br/>spark_transforms.py]
    B --> C[LightGBM + PyTorch AE<br/>src/ml/train.py]
    C --> D[FastAPI + TreeSHAP + KL Drift<br/>src/serving/api.py]
    E[CVE Corpus] --> F[ChromaDB RAG<br/>src/rag/]
    F --> G[LangGraph ReAct Agent<br/>src/agent/]
    G --> D
    D --> H[SOC Web Console /ui]
```

| Layer | Stack |
| --- | --- |
| ML & Explainability | Python, LightGBM, XGBoost, PyTorch, SHAP (`TreeExplainer`), MLflow |
| RAG & Agent | ChromaDB, LangGraph ReAct agent, NVD API v2.0 |
| Serving & Monitoring | FastAPI, Pydantic, symmetric KL drift detector (`monitoring/drift_detector.py`), static HTML `/ui` |

## Repository layout

```text
ThreatMind/
├── src/preprocessing/   # spark_transforms.py, feature_engineering.py
├── src/ml/              # pipeline.py, autoencoder.py, evaluation.py, train.py
├── src/rag/             # ingest.py, retriever.py (ChromaDB)
├── src/agent/           # LangGraph ReAct graph, tools, prompts
├── src/serving/         # FastAPI (api.py), schemas.py, SOC console (static/index.html)
├── monitoring/          # drift_detector.py (symmetric KL drift)
├── scripts/             # ae_per_class.py, api_check.py, make_results.py
├── reports/             # run_record.json, ae_per_class.csv, api_check.json
└── tests/               # Unit & integration tests
```

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify saved results & run tests
python scripts/make_results.py --check
python -m pytest -q

# 3. Launch API & SOC console locally
uvicorn src.serving.api:app --port 8000
# Open http://localhost:8000/ui or http://localhost:8000/docs
```

**Expected output:** `make_results.py --check` prints `PASS: ThreatMind README.md section 8 matches reports/*.json.`

## 8. Results & Evaluation

_Generated by `scripts/make_results.py` from `reports/honest_retrain.json`, `models/decision_threshold.json`, and `reports/api_check.json`. Do not edit by hand._

**Data:** CICIDS2017 (`2026-12-23T05:53:54+00:00`, `2827876` clean rows -> `2519404` after removing `308472` exact/conflicting duplicates, `78` features after dropping `destination_port` and redundant zero-variance columns).

### Headline: Mon-Thu train -> Fri test (unseen attack families, binary attack vs benign)

Threshold (`0.000029`) calibrated to 5% benign FPR on a 15% Mon-Thu validation slice (`n = 285684`) and persisted in `models/decision_threshold.json` for `/predict`. Test set: `614846` Friday flows (`220089` attacks, `394757` benign).

| Model | ROC-AUC | PR-AUC | Recall (Fri) | Benign FPR (Fri) | F1 (Fri) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`lgb_binary` (served)** | 0.8855 | 0.8189 | 0.4618 | 0.0780 | 0.5767 |
| `soft_vote` (LGB + XGB) | 0.8598 | 0.7922 | 0.3880 | 0.0752 | 0.5095 |
| `xgb_binary` | 0.8462 | 0.6984 | 0.3796 | 0.0736 | 0.5022 |
| `autoencoder` (benign-only) | 0.8132 | 0.6814 | 0.3800 | 0.1229 | 0.4749 |

Friday detection rate by unseen family (at the calibrated threshold): `DDoS` **79.4%** (`lgb`) / **64.0%** (`ae`), `Bot` **1.4%** / **2.4%**, `PortScan` **1.1%** / **1.8%**. **Unseen-attack detection mostly fails outside DDoS** (with a `7.8%` benign false-positive rate).

### Secondary: 70/30 within-day row order (per-class scores)

Because CICIDS2017 CSVs have no `Timestamp` column, row order was checked first. **9 of 15 classes** had `< 20` rows on one side and are excluded from Macro F1 (`DoS Hulk` (172717/0), `FTP-Patator` (5931/0), `DoS slowloris` (5384/0), `DoS Slowhttptest` (5228/0), `Web Attack - Brute Force` (1470/0), `Web Attack - XSS` (652/0), `Web Attack - Sql Injection` (21/0), `Infiltration` (32/4), `Heartbleed` (0/11)).

Across the **6 qualifying classes** (`BENIGN`, `PortScan`, `DDoS`, `DoS GoldenEye`, `SSH-Patator`, `Bot`): **`XGBoost`** Macro F1 **0.7954** (Weighted F1 **0.9943**); untuned multiclass `LightGBM` / `soft_vote` collapsed to Macro F1 0.1650.

### API check (`scripts/api_check.py`)

- `/predict` with raw CICIDS fields only (78 features computed/aligned server-side), in-process FastAPI `TestClient`, single-pass `imputer+scaler -> lgb_binary -> Autoencoder -> signed TreeExplainer`, 30 calls: p50 **59.0 ms**, p95 **127.2 ms** (startup warm-up keeps first request at 83.3 ms). It is not a multi-client load test.

### Claim Table

| Claim | Evidence file | Caveat |
|---|---|---|
| Served `lgb_binary` (`0 = BENIGN`, `1 = ATTACK`, threshold `0.000029`) reaches ROC-AUC `0.8855`, PR-AUC `0.8189`, F1 `0.5767` on unseen Friday flows | `reports/honest_retrain.json`, `models/pipeline.joblib`, `models/decision_threshold.json` | Unseen-attack detection mostly fails outside `DDoS` (`79.4%` DDoS, `1.4%` Bot, `1.1%` PortScan, `7.8%` FPR) |
| Benign-only PyTorch Autoencoder achieves `0.8132` ROC-AUC (`0.6814` PR-AUC, `0.4749` F1) on Friday unseen attacks | `reports/honest_retrain.json`, `models/autoencoder.pt` | `64.0%` DDoS vs `2.4%` Bot and `1.8%` PortScan at `12.3%` benign FPR |
| Single-pass `/predict` serves binary classification + Autoencoder + 78-feature signed `TreeExplainer` in **59.0 ms p50** (127.2 ms p95) | `reports/api_check.json`, `src/serving/api.py` | Single-process `TestClient` benchmark on local CPU |
| Live KL score drift (`/monitoring/drift`), `X-API-Key` agent auth, and SOC web console (`/ui`) are wired and tested | `src/serving/api.py`, `monitoring/drift_detector.py`, `tests/integration/test_api.py` | 18-entry local CVE ChromaDB corpus; LLM calls require configured provider key |

### Reproduce

```bash
# raw CICIDS2017 CSVs go in data/
python scripts/retrain_honest.py
python scripts/api_check.py
python scripts/make_results.py --check
```

---

## 9. Project limitations

- **Not deployed to AWS:** Infrastructure configs exist in `infra/` as designed-only artifacts.
- **No multi-client load test:** Latency benchmark is single-process `TestClient` only.
- **Overlaps with Smart Grid IDS:** Both projects use CIC-IDS-2017; ThreatMind covers network-flow triage (`lgb_binary` + PyTorch AE) + CVE RAG.

## Possible upgrades

1. **Retrain on deduplicated, day-based split** (e.g., Mon–Thu train, Fri test) using updated `spark_transforms.py` and drop `destination_port`.
2. **Replace autoencoder with Isolation Forest / flow-sequence model** for low-volume stealth attacks (`Patator`, `Bot`, `Web Attack`).
3. **Expand CVE corpus** via scheduled NVD API v2.0 sync rather than the 18-entry static JSON.
4. **Multi-client load benchmark** (Locust/k6) measuring `/predict` throughput under concurrency.
5. **Deploy end-to-end** with container health checks, auth rotation, and Prometheus alerts.

## License

[MIT License](LICENSE). Educational security research project; not for unauthorized network monitoring.
