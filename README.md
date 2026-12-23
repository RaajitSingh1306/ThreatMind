# ThreatMind — Cybersecurity Threat Intelligence Platform

**Status:** Partial   ·   **Demo:** none (runs locally at `http://localhost:8000/ui`; AWS deployment is designed only)   ·   **Repo:** [GitHub](https://github.com/RaajitSingh1306/ThreatMind)

Classifies network flows, flags anomalies via a benign-only PyTorch Autoencoder, explains alerts with exact `TreeSHAP`, and grounds incident triage in a local 18-entry CVE ChromaDB corpus. **Headline (deduplicated CICIDS2017, no `destination_port`, Mon–Thu train → Fri unseen-attack binary test, 614,846 flows):** served **`lgb_binary` reaches ROC-AUC `0.8855`, PR-AUC `0.8189`, F1 `0.5767`** (recall `0.4618`, Fri benign FPR `0.0780`; catches `79.4%` of unseen `DDoS` but only `1.4%` of `Bot` and `1.1%` of `PortScan`). The benign-only autoencoder reaches **ROC-AUC `0.8132`** (`0.4749` F1). See [Honest Retrain Results](#honest-retrain-results-deduplicated-no-destination_port) below.

## Problem

SOC analysts face thousands of daily network alerts with little context explaining *why* a flow was flagged or which vulnerabilities apply. This project supports **flow triage, anomaly flagging, SHAP explanation, and CVE lookup** inside a single local console (`/ui`) and API (`/predict`, `/agent/query`).

## Dataset

- **Flow dataset:** CICIDS2017 (`MachineLearningCSV`, captured 3–7 July 2017), ~2.83M rows (2,827,876 after cleaning), 89 features (including 11 engineered).
- **Target:** 15 classes (`BENIGN` + 14 attack families).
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

## Honest Retrain Results (deduplicated, no `destination_port`)

_Generated from `reports/honest_retrain.json` via `python scripts/retrain_honest.py` (`2,827,876 → 2,519,404` rows after removing `308,472` exact/conflicting duplicates; `78` features; `models/pipeline.joblib` and `models/autoencoder.pt` are committed so a fresh clone can serve without retraining)._

### Headline: Mon–Thu train → Fri test (unseen attacks, binary attack vs benign)

Threshold calibrated to 5% benign FPR on a 15% Mon–Thu validation slice. Test set: `614,846` Friday flows (`220,089` attacks, `394,757` benign).

| Model | ROC-AUC | PR-AUC | Recall (Fri) | Benign FPR (Fri) | F1 (Fri) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`lgb_binary` (served)** | **0.8855** | **0.8189** | 0.4618 | 0.0780 | **0.5767** |
| `soft_vote` (LGB + XGB) | 0.8598 | 0.7922 | 0.3880 | 0.0752 | 0.5095 |
| `xgb_binary` | 0.8462 | 0.6984 | 0.3796 | 0.0736 | 0.5022 |
| `autoencoder` (benign-only) | 0.8132 | 0.6814 | 0.3800 | 0.1229 | 0.4749 |

Friday detection rate by unseen family (at the 5% Mon–Thu benign-FPR threshold): `DDoS` **79.4%** (`lgb`) / **64.0%** (`ae`), `Bot` **1.4%** / **2.4%**, `PortScan` **1.1%** / **1.8%**. **Unseen-attack detection mostly fails outside DDoS** (with a `7.8%` benign false-positive rate).

**What the API serves:** `models/pipeline.joblib` is the **binary** `lgb_binary` model (`0 = BENIGN`, `1 = ATTACK`, selected by prior convention — LightGBM was already the default served family with fast `TreeExplainer` SHAP — not chosen by comparing Friday test scores). `POST /predict` maps class `1` to `"ATTACK"` when `_classes == [0, 1]`, and `TreeSHAP` explains the binary `ATTACK` vs `BENIGN` log-odds. All `30` offline/integration tests pass (`pytest -q`).

### Secondary: 70/30 within-day row order (per-class scores)

Because CICIDS2017 CSVs have no `Timestamp` column, row order was checked first. **9 of 15 classes** had `< 20` rows on one side and are excluded from Macro F1: `DoS Hulk` (172,717 / 0), `FTP-Patator` (5,931 / 0), `DoS slowloris` (5,384 / 0), `DoS Slowhttptest` (5,228 / 0), `Web Attack - Brute Force` (1,470 / 0), `Web Attack - XSS` (652 / 0), `Web Attack - Sql Injection` (21 / 0), `Infiltration` (32 / 4), `Heartbleed` (0 / 11).

Across the **6 qualifying classes** (`BENIGN`, `PortScan`, `DDoS`, `DoS GoldenEye`, `SSH-Patator`, `Bot`):
- **`XGBoost`:** Macro F1 **`0.7954`**, Weighted F1 **`0.9943`** (`BENIGN 0.9973`, `PortScan 0.9988`, `DDoS 0.9989`, `DoS GoldenEye 0.7962`, `SSH-Patator 0.9813`, `Bot 0.0000`).
- `LightGBM` / `soft_vote`: Macro F1 `0.1650`, Weighted F1 `0.8714` (collapsed under untuned default multiclass settings).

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

## 8. Legacy Run (Superseded — random 80/20 split with duplicates & `destination_port`)

> **Superseded:** The numbers below come from an older random 80/20 split *before* deduplication and dropping `destination_port`, and do **not** describe the current committed `models/pipeline.joblib` (which is the binary Mon–Thu → Fri `lgb_binary` model documented under [Honest Retrain Results](#honest-retrain-results-deduplicated-no-destination_port) above). Kept for historical comparison only.

_Generated previously by `scripts/make_results.py` from `reports/run_record.json`, `reports/ae_per_class.csv` and `reports/api_check.json`._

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
| Legacy `LightGBM` 15-class (superseded random split, not served) | `reports/run_record.json` | Inflated by 308k duplicate flows + `destination_port`; replaced by `reports/honest_retrain.json` above |
| Current served `lgb_binary` (Mon–Thu → Fri, deduplicated, no `destination_port`) | `reports/honest_retrain.json`, `models/pipeline.joblib` | Unseen-attack detection mostly fails outside `DDoS` (`79.4%` DDoS, `1.4%` Bot, `1.1%` PortScan, `7.8%` FPR) |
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

## 9. Project limitations

- **Not deployed to AWS:** Infrastructure configs exist in `infra/` as designed-only artifacts.
- **No multi-client load test:** `15.9 ms` p50 latency is single-process `TestClient` only.
- **Overlaps with Smart Grid IDS:** Both projects use CIC-IDS-2017; ThreatMind covers 15-class SOC triage + RAG.

## Possible upgrades

1. **Retrain on deduplicated, day-based split** (e.g., Mon–Thu train, Fri test) using updated `spark_transforms.py` and drop `destination_port`.
2. **Replace autoencoder with Isolation Forest / flow-sequence model** for low-volume stealth attacks (`Patator`, `Bot`, `Web Attack`).
3. **Expand CVE corpus** via scheduled NVD API v2.0 sync rather than the 18-entry static JSON.
4. **Multi-client load benchmark** (Locust/k6) measuring `/predict` throughput under concurrency.
5. **Deploy end-to-end** with container health checks, auth rotation, and Prometheus alerts.

## License

[MIT License](LICENSE). Educational security research project; not for unauthorized network monitoring.
