# Engineering & Agent Handoff — Predictive Maintenance as a Service

**Last Updated:** 2026-12-13  
**Git HEAD (WSL workspace):** `5ab39b1` (`main`, synced with `origin/main`)  
**Workspace Root:** `/home/ubuntu/dva-project/predictive-maintenance-manufacturing-system`

This document equips an incoming developer or AI agent with the exact system architecture, completed milestones, verified metrics, current runtime/git state, non-obvious caveats, and recommended next steps so work can resume immediately without re-auditing the repository.

---

## 1. Project Overview

This repository implements an end-to-end **IoT Predictive Maintenance as a Service (PaaS)** platform for Smart Factory (Industry 4.0) monitoring, built as a university Digital Transformation capstone project (**Project 2: AI Business Model + IoT**).

- **Core Capability:** Streams simulated turbofan sensor telemetry (**NASA C-MAPSS** `FD001`–`FD004`) over **Eclipse Mosquitto (MQTT)** and **Apache Kafka (KRaft)** into **TimescaleDB (PostgreSQL 15)**, computes rolling/frequency features, predicts **Remaining Useful Life (RUL)** using trained **PyTorch LSTM** models + operating-regime normalizers, triggers **Alert Engine** & **Grafana Unified Alerting** warnings, and enforces **3-tier PaaS subscriptions** (`Basic`, `Pro`, `Enterprise`) via `X-API-Key` quotas.
- **Commercial + Academic Layers:** Includes an interactive control & proof web portal (`/portal`), modeled Business Model Canvas / ROI / unit-economics documentation, a comprehensive project report, and a 15-slide plain-English corporate presentation (`.pptx`).

---

## 2. System Architecture & Design Decisions

### 2.1 End-to-End Pipeline

```text
NASA C-MAPSS Telemetry / Edge Devices
  │  MQTT topic: sensors/turbofan/<equipment_id>
  ▼
Eclipse Mosquitto (pm-mosquitto, :1883)
  │
  ▼  mqtt_to_kafka_bridge.py (pm-mqtt-bridge)
Apache Kafka KRaft (pm-kafka, :9092 internal / :29092 external)
  ├─ topic: raw_sensor_data
  │     ▼
  │  Stream Processor (pm-stream-processor, :8002)
  │     ├─ Persists raw telemetry ────────▶ TimescaleDB (sensor_readings)
  │     ├─ Computes rolling & FFT features ─▶ TimescaleDB (engineered_features)
  │     └─ Publishes raw + features ──────▶ Kafka (processed_features)
  │                                            ▼
  │                                   Inference Service (pm-inference-api, :8000)
  │                                      ├─ Buffers 30-cycle window per machine
  │                                      ├─ Runs PyTorch LSTM + ConditionNormalizer (FD001-FD004)
  │                                      ├─ Enforces X-API-Key tier limits & machine quotas
  │                                      └─ Writes predictions ─▶ TimescaleDB (predictions)
  │                                                             + Kafka (failure_predictions)
  │                                                                 ▼
  │                                                        Alert Engine (pm-alert-engine, :8001)
  │                                                           └─ Persists alerts ─▶ TimescaleDB (alerts)
  ▼
Prometheus (pm-prometheus, :9090) & Grafana 11 (pm-grafana, :3000)
  ├─ Queries TimescaleDB hypertables (predictions, sensor_readings, alerts)
  └─ Evaluates Unified Alerting rules (< 24 critical, < 50 warning) ─▶ /alerts/grafana-webhook
```

### 2.2 Database Schema Highlights (`infra/timescaledb/init-db/02-create-tables.sql`)
- **Hypertables:** `sensor_readings`, `engineered_features`, `feature_store` (`7 days` chunks), `predictions`.
- **Relational Tables:** `equipment`, `alerts`, `alert_rules`, `maintenance_logs`, `model_registry`, `training_runs`, `drift_logs`.

### 2.3 Key Architectural Trade-Offs
- **KRaft Kafka over Zookeeper:** Uses `apache/kafka:3.7.0` in single-node KRaft mode, saving an entire JVM service and staying well within a 12 GB Oracle Cloud VM RAM budget.
- **TimescaleDB over InfluxDB:** Keeps time-series telemetry hypertables alongside relational alert/equipment/maintenance tables in standard PostgreSQL SQL, simplifying Grafana panels and operational joins.
- **Offline GPU Training → Lightweight CPU Serving:** Models train locally (`ml/train_rul.py`) and export compact artifacts (`artifacts/FD001`–`FD004`), allowing containers to serve on **CPU-only PyTorch (`>=2.2.0`)** (`~180 MB` wheel instead of `~4–5 GB` NVIDIA CUDA libs).
- **Mosquitto MQTT Edge Decoupling:** Shop-floor publishers talk lightweight MQTT (`services/mqtt_bridge/mqtt_publisher.py`) and bridge into internal Kafka rather than putting Kafka clients directly on edge devices.

---

## 3. Repository Structure

| Path | Responsibility |
|---|---|
| `ml/rul_model.py` | Shared `ConditionNormalizer`, `select_active_sensors`, `LSTMNet`, `RUL_CAP=125`, `WINDOW=30`, artifact I/O |
| `ml/train_rul.py` | Offline training & evaluation across `FD001`–`FD004` (Random Forest vs. PyTorch LSTM) |
| `artifacts/FD001..FD004/` | Exported inference bundles (`lstm_model.pt`, `normalizer.joblib`, `metadata.json`) |
| `results/` | Verified benchmark CSVs (`all_subsets_summary.csv`, `results_FD00*.csv`) & evaluation plots (`*.png`) |
| `archive/CMaps/` | Raw NASA C-MAPSS train/test/RUL text files (`FD001`–`FD004`) and NASA PDF |
| `notebooks/01_data_exploration.ipynb` | Exploratory Data Analysis notebook on `FD001` |
| `services/mqtt_bridge/` | Mosquitto config (`mosquitto/`), `mqtt_publisher.py`, `mqtt_to_kafka_bridge.py`, `Dockerfile` |
| `services/stream_processor/` | Kafka consumer (`raw_sensor_data`), rolling/FFT feature extractor (`pipeline.py`), TimescaleDB writer (`:8002`) |
| `services/inference_service/` | FastAPI RUL & PaaS API (`api/main.py`, `api/auth.py`, `api/schemas.py`, `api/metrics.py`), `models/`, `consumer/`, and control portal (`web/portal.html`, `web/samples.json`) |
| `services/alerting/` | Kafka consumer (`failure_predictions`), rule evaluation (`rules/alert_rules.py`), DB persistence, webhook & REST endpoints (`api.py`, `:8001`) |
| `infra/timescaledb/init-db/` | Init scripts `01`–`05`: extensions, tables/hypertables, indexes, retention policies, seed data |
| `infra/grafana/` | Provisioned datasources, `predictive_maintenance_dashboard.json`, Unified Alerting rules (`provisioning/alerting/`) |
| `infra/prometheus/prometheus.yml` | Scrape configuration for inference, stream processor, and alerting metrics |
| `infra/cloud/` | TLS reverse-proxy templates (`nginx.conf.example`, `Caddyfile.example`) |
| `tests/` | `43` unit & integration tests (`pytest.ini` configured cleanly) |
| `docs/` | `architecture.md`, `db-schema.md`, `business-model.md`, `deployment-oracle.md`, `project-report.md`, `presentation-deck.md`, `Predictive_Maintenance_Final_Presentation.pptx` |
| `docker-compose.yml` | Standard local 10-service Compose definition (`DB_HOST_PORT=5433`, `MQTT_RATE_HZ=5.0`) |
| `docker-compose.prod.yml` | Production Oracle Cloud override (internal-only brokers/DBs, `127.0.0.1:8100`/`3100` binds, `mem_limit` caps, `rate=2.0`, Grafana subpath healthcheck) |
| `.env.example` | Template environment overrides (`DB_*`, `KAFKA_BOOTSTRAP_SERVERS`, `TENANT_KEYS`, `ADMIN_API_KEYS`, `GRAFANA_*`) |

---

## 4. Completed Tasks & Verified Outcomes

### 4.1 ML Pipeline & Multi-Regime Engineering
- Trained both **Random Forest (`200` trees, 10-cycle rolling mean/std)** and **2-layer PyTorch LSTM (`hidden=64`, `dropout=0.2`, `30`-cycle sequences)** across all four subsets using an engine-level **85/15 train/val split** (zero test leakage).
- Solved multi-regime sensor scale jumps in `FD002` & `FD004` inside `ConditionNormalizer` (`ml/rul_model.py`): drops any sensor with min within-regime std `< 1e-5`, clusters operating conditions `(op1, op2, op3)` via `KMeans(k=6)`, and fits per-cluster `MinMaxScaler` clipped to `[-0.25, 1.25]` at inference.
- **Verified Test Results (`results/all_subsets_summary.csv`, single seed `42`, `RUL_CAP = 125`):**

| Subset | Regimes / Faults | Test Engines | Random Forest (`MAE / RMSE / NASA`) | PyTorch LSTM (`MAE / RMSE / NASA`) |
|---|---|---:|---:|---:|
| **FD001** | 1 / 1 | 100 | 13.61 / 19.92 / 1920.6 | **9.57 / 13.06 / 261.8** |
| **FD002** | 6 / 1 | 259 | 12.04 / 15.99 / 1357.3 | **10.61 / 14.46 / 878.9** |
| **FD003** | 1 / 2 | 100 | 14.27 / 20.68 / 2174.8 | **10.26 / 13.49 / 273.4** |
| **FD004** | 6 / 2 | 248 | 13.95 / 19.56 / 3156.4 | **10.88 / 15.19 / 1038.6** |

### 4.2 FastAPI Service, PaaS Tier Enforcement & Portal
- **Endpoints (`services/inference_service/api/main.py`):**
  - Public: `/`, `/portal`, `/demo/samples`, `/demo/alerts`, `/health`, `/metrics`, `/docs`, `/redoc`, `/openapi.json`
  - Authenticated tenant routes (`X-API-Key`): `/tenant/usage`, `/models`, `/predict/rul`, `/predict/health`, `/predict/batch`
  - Admin routes (`ADMIN_API_KEYS`): `/models/reload`, `/train`
- **Live Tier Enforcement (`TIER_LIMITS` in `services/inference_service/api/auth.py`):**
  - `basic`: `30 req/min`, max `5` machines, `FD001` only, batch disabled (`HTTP 403`)
  - `pro`: `120 req/min`, max `50` machines, `FD001`–`FD004`, batch enabled
  - `enterprise`: `1,000 req/min`, unlimited machines, `FD001`–`FD004`, batch enabled
- **Interactive Portal (`web/portal.html` + `web/samples.json`):** Allows browser demonstration of unseen C-MAPSS engines (`FD001_E1` true RUL `112`, near-failure `#34`, etc.), live sensor slider stress testing with MC-Dropout confidence intervals, instant `Basic` vs. `Pro` `HTTP 403` verification, and embedded Grafana access.

### 4.3 Streaming, Alerting & Grafana Fixes
- Added Dockerfiles and container env overrides for `mqtt-bridge`, `mqtt-publisher`, `stream-processor`, `alert-engine`, and `inference-api`.
- Fixed raw sensor forwarding in `stream_processor/pipeline.py`, disabled 5-minute alert aggregation delay (`aggregation.enabled: false` in `services/alerting/config/alert_config.yaml`) so triggered alerts persist immediately to TimescaleDB, and exposed Alert Engine routes (`/alerts`, `/alerts/evaluate`, `/alerts/{id}/acknowledge`, `/alerts/{id}/resolve`, `/alerts/statistics`, `/health`, `/alerts/grafana-webhook`).
- Provisioned Grafana SQL dashboard (`infra/grafana/predictive_maintenance_dashboard.json`) and Unified Alerting rules (`pm-rul-critical` `< 24` cycles, `pm-rul-warning` `< 50` cycles).

### 4.4 Cloud Deployment, Documentation & Presentation
- Created production compose override (`docker-compose.prod.yml`), reverse-proxy templates (`infra/cloud/`), Oracle Cloud runbook (`docs/deployment-oracle.md`), and fixed two `aarch64` Docker build issues (`Dockerfile` switches to CPU-only PyTorch wheel and pre-installs `filelock`, `typing-extensions`, `sympy`, `networkx`, `jinja2`, `fsspec` from PyPI to prevent CUDA disk exhaustion and `flit_core` build failures).
- Deployed live stack on Oracle Cloud ARM64 (`ubuntu@minecraft-vnic-1`) at **`https://pm.shrrewd.me`** (`/portal`, `/grafana/`, `/docs`, `/health`) via Nginx + Certbot TLS, verified with all 10 containers healthy inside `~2.3 GiB` total system RAM.
- Authored business case & deliverables: `docs/business-model.md`, `docs/project-report.md`, `docs/architecture.md`, `docs/db-schema.md`, plus simplified 15-slide corporate presentation `docs/Predictive_Maintenance_Final_Presentation.pptx` and timing guide `docs/presentation-deck.md`.

---

## 5. Current State (Verified as of 2026-12-13)

- **Git Status (WSL):**
  - Branch: `main`, commit `5ab39b1` (`added ppt`) matches `origin/main`.
  - Untracked files on WSL: `docs/Session_Technical_Summary.pdf` and this `HANDOFF.md` (not yet committed/pushed).
- **Automated Tests:**
  - `python3 -m pytest -q` passes **`43/43` tests** (`16` in `test_alert_rules.py`, `13` in `test_inference_engine.py`, `4` in `test_phase3_pipeline.py`, `10` in `test_pytorch_api_tiers.py`) with `13` non-fatal deprecation warnings (`opentelemetry`, `starlette` testclient, Pydantic v1-style `class Config` in `schemas.py`).
- **Local WSL Runtime:**
  - WSL containers (`docker-compose.yml`, `--rate 5.0`) were observed running locally (`uvicorn api.main:app`, `run_alert_engine.py`, `mqtt_publisher.py`, `mqtt_to_kafka_bridge.py`).
  - Note: accessing the local Docker daemon on WSL requires `sudo` (current user is not in the `docker` group).
- **Oracle Cloud VM (`ubuntu@minecraft-vnic-1`):**
  - Project clone lives at `~/predictive-maintenance-paas-project`, behind Nginx site `/etc/nginx/sites-available/pm.shrrewd.me`. Verify live container state over SSH before making changes there; note that commit `5ab39b1` (presentation files only) did not require pulling onto the cloud VM.

---

## 6. Critical Gotchas & Project Constraints

1. **In-Memory Quota State (`TenantQuotaManager`):**
   - `TenantQuotaManager` in `services/inference_service/api/auth.py` stores sliding 60s request timestamps and active `machine_id` sets in process memory guarded by `threading.Lock()`.
   - **Do not run Uvicorn with `--workers > 1`** without first migrating counters/sets to Redis or TimescaleDB, or per-worker limits will diverge.
2. **Volume-Mounted Code & Artifacts in Compose (`docker-compose.yml` lines 188–193):**
   - `inference-api` mounts `./services/inference_service:/app`, `./ml/rul_model.py:/opt/pm/rul_model.py:ro`, and `./artifacts:/opt/pm/artifacts:ro` with `PYTHONPATH=/app:/opt/pm`. Edits to `ml/rul_model.py` or `services/inference_service/` directly affect the running container upon restart without always rebuilding, whereas cloud deployments without source-matched edits require `git pull` + container restart/rebuild.
3. **PyTorch CPU Dockerfile Install Order (`services/inference_service/Dockerfile`):**
   - Do **not** remove the pre-install line (`filelock typing-extensions sympy networkx jinja2 fsspec`) before `pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"`, or ARM64/slim builds fail trying to build `typing_extensions` from sdist (`flit_core` missing on PyTorch's CPU index).
4. **PostgreSQL Host Port Remap:**
   - Local Compose maps host port **`5433` → container `5432`** (`DB_HOST_PORT:-5433`) to avoid colliding with any local Postgres instance; inside Docker Compose network containers still use `timescaledb:5432`.
5. **Grafana Subpath Routing (`docker-compose.prod.yml`):**
   - In production, Grafana serves from `/grafana/` (`GF_SERVER_SERVE_FROM_SUB_PATH=true`), while locally it serves from `/` (`http://localhost:3000`). Do not remove the dual healthcheck fallback in `docker-compose.prod.yml`.
6. **Security, Academic Honesty & Attribution Rules:**
   - **Never commit `.env`, real GitHub PATs, or production passwords.** Notice `.env.example` contains demo keys only (`basic-demo-key`, `pro-demo-key`, `ent-demo-key`, `admin-demo-key`).
   - Do **not** add upstream template repo links/mentions back into `README.md` (explicitly removed per user request).
   - Keep benchmark caveats explicit (`RUL` capped at `125`, single seed `42`, compared against own Random Forest baseline) and always label pricing/ROI/break-even numbers as **modeled assumptions**.

---

## 7. Quick Command Reference

```bash
# Run full automated test suite (WSL host)
python3 -m pytest -q

# Retrain & re-export ML models/plots across all 4 C-MAPSS subsets
python3 ml/train_rul.py --subsets FD001 FD002 FD003 FD004 --epochs 60

# Local WSL Docker stack (uses docker-compose.yml, rate=5.0 Hz)
sudo docker compose up -d --build
sudo docker compose ps
sudo docker compose down                     # use `-v --rmi local` only to wipe volumes/images

# Oracle Cloud Docker stack (run inside ~/predictive-maintenance-paas-project on VM)
sudo docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
sudo docker compose -f docker-compose.yml -f docker-compose.prod.yml ps
sudo docker compose -f docker-compose.yml -f docker-compose.prod.yml down
```

---

## 8. Recommended Next Steps

1. **Repo Housekeeping (WSL):**
   - Review untracked `docs/Session_Technical_Summary.pdf` and `HANDOFF.md`; commit/push to `origin/main` (avoiding force-pushes or leaking tokens in git remote URLs).
2. **Presentation Finalization (`docs/Predictive_Maintenance_Final_Presentation.pptx`):**
   - Confirm Slide 1 team roster (`Ashish Verma`, `Devesh Singh`, `Jayant` vs. earlier draft roster `Ajay Sori`, `Ashish Verma`, `Mokshda Dubey`) matches the official submission group.
   - Insert live browser screenshots into the dashed placeholder frames on **Slide 9** (`https://pm.shrrewd.me/portal`, Tab 1) and **Slide 10** (`https://pm.shrrewd.me/grafana/`).
3. **Production Hardening (Post-Capstone / Scale-Out):**
   - Persist `TenantQuotaManager` state into Redis or TimescaleDB so `inference-api` can scale beyond 1 worker process cleanly.
   - Add automated data-drift detection and pilot calibration workflows connecting the existing `drift_logs` / `training_runs` tables and `POST /train` endpoint.
   - Migrate Pydantic v1 `class Config` blocks in `services/inference_service/api/schemas.py` to `ConfigDict` (`model_config`) and update Starlette/OpenTelemetry imports to clear pytest deprecation warnings.
