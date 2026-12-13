# Predictive Maintenance as a Service (Industry 4.0)

An end-to-end IoT predictive maintenance platform that ingests turbofan sensor streams over **MQTT** and **Apache Kafka**, persists telemetry in **TimescaleDB**, predicts **Remaining Useful Life (RUL)** with a trained **PyTorch LSTM** model, enforces **PaaS subscription tiers** via FastAPI, and triggers real-time alerts in **Grafana** and an **Alert Engine**.

Built for a university **Digital Transformation** final project (**Project 2: IoT Predictive Maintenance for Smart Factory — AI Business Model + IoT**).

---

## Key Capabilities

- **ML Pipeline ([`ml/`](ml)):** PyTorch LSTM + Random Forest RUL models trained across all four NASA C-MAPSS subsets (`FD001`–`FD004`), featuring within-regime sensor filtering, per-operating-condition `KMeans` + `MinMaxScaler` normalization for multi-regime `FD002`/`FD004`, engine-level train/val checkpointing, and exportable CPU inference bundles (`artifacts/`).
- **IoT Ingestion & Stream Processing ([`services/mqtt_bridge/`](services/mqtt_bridge), [`services/stream_processor/`](services/stream_processor)):** Eclipse Mosquitto MQTT broker, C-MAPSS sensor publisher, MQTT-to-Kafka bridge, single-node KRaft Kafka (`apache/kafka:3.7.0`), rolling time-domain & FFT feature extraction, and TimescaleDB hypertable persistence.
- **Inference API, Portal & PaaS Tiers ([`services/inference_service/`](services/inference_service)):** FastAPI service loading trained PyTorch CPU artifacts directly, supporting `sensor_1..21` / `op_setting_1..3` aliasing, 30-cycle live buffering, MC-Dropout confidence intervals, `/portal` (`Overview`, `Inference`, `Monitoring`, `Plans`), and enforced `basic` / `pro` / `enterprise` API-key quotas (`GET /tenant/usage`).
- **Dashboards & Alerting ([`infra/grafana/`](infra/grafana), [`services/alerting/`](services/alerting)):** TimescaleDB-backed Grafana dashboard (`now-4m` window, `5s` refresh, per-pass reset, and a 15-sensor dropdown selector), provisioned Grafana Unified Alerting rules (`< 24` critical, `< 50` warning), and an Alert Engine persisting alerts to TimescaleDB.
- **Multi-Arch Docker & Cloud Deployment ([`docker-compose.yml`](docker-compose.yml), [`docker-compose.prod.yml`](docker-compose.prod.yml)):** Slim `amd64`/`arm64` containers with memory caps and Nginx/Caddy TLS reverse-proxy templates for Oracle Cloud.

---

## Architecture

```
C-MAPSS Telemetry ─▶ Mosquitto (MQTT :1883) ─▶ mqtt-bridge ─▶ Kafka KRaft (:9092)
                                                                     │
      ┌──────────────────────────────────────────────────────────────┘
      ▼
Stream Processor ─▶ TimescaleDB (:5433 host / :5432 internal)
      │                ▲
      ▼ (processed_features)
PyTorch Inference API (:8000) ─▶ Kafka (failure_predictions) ─▶ Alert Engine (:8001)
      │                                                              ▲
      └──────────────────────────▶ Grafana (:3000) ──────────────────┘
                                   (TimescaleDB panels + Unified Alerting)
```

See [`docs/architecture.md`](docs/architecture.md), [`docs/db-schema.md`](docs/db-schema.md), [`docs/deployment-oracle.md`](docs/deployment-oracle.md), [`docs/business-model.md`](docs/business-model.md), [`docs/project-report.md`](docs/project-report.md), and [`docs/presentation-deck.md`](docs/presentation-deck.md) ([`.pptx`](docs/Predictive_Maintenance_Final_Presentation.pptx)) for complete documentation.

---

## Repository Structure

```
.
├── docker-compose.yml              # Slim multi-arch stack (Mosquitto, KRaft Kafka, TimescaleDB, FastAPI, Grafana, etc.)
├── requirements.txt                # Host dependencies for ML training, notebook, and pytest
├── pytest.ini                      # Pytest configuration
├── .env.example                    # Example environment overrides
├── archive/CMaps/                  # NASA C-MAPSS dataset (FD001-FD004) + NASA PDF
├── artifacts/                      # Saved PyTorch LSTM weights, normalizers, and metadata (FD001-FD004)
├── ml/
│   ├── rul_model.py                # Shared LSTMNet, ConditionNormalizer, and artifact I/O
│   └── train_rul.py                # Training & evaluation script across FD001-FD004
├── notebooks/
│   └── 01_data_exploration.ipynb   # Exploratory Data Analysis on C-MAPSS FD001
├── results/                        # Evaluation CSV summaries and PNG plots (FD001-FD004)
├── services/
│   ├── mqtt_bridge/                # Mosquitto config, MQTT publisher, and MQTT->Kafka bridge
│   ├── stream_processor/           # Kafka consumer -> feature extraction -> TimescaleDB
│   ├── inference_service/          # FastAPI PyTorch RUL API, PaaS tiers, Kafka prediction pipeline
│   ├── alerting/                   # Alert rule evaluation, TimescaleDB persistence, Grafana webhook
│   └── shared/                     # Structured JSON logging
├── infra/
│   ├── timescaledb/init-db/        # SQL hypertables (1h chunks, 2h retention), indexes, continuous aggregates, seed data
│   ├── grafana/                    # Datasources, dashboard JSON, Unified Alerting YAML rules
│   └── prometheus/                 # Prometheus scrape targets
└── tests/                          # Unit and pipeline tests (43 passing tests)
```

---

## ML Model Results (NASA C-MAPSS, `FD001`–`FD004`)

Evaluated on the official test sets (`RUL` capped at `125` cycles, single seed `42`, compared against our own Random Forest baseline):

| Subset | Conditions / Faults | Test Engines | Random Forest (MAE / RMSE / NASA) | PyTorch LSTM (MAE / RMSE / NASA) |
|---|---|---:|---:|---:|
| **FD001** | 1 cond, 1 fault | 100 | 13.61 / 19.92 / 1920.6 | **9.57 / 13.06 / 261.8** |
| **FD002** | 6 cond, 1 fault | 259 | 12.04 / 15.99 / 1357.3 | **10.61 / 14.46 / 878.9** |
| **FD003** | 1 cond, 2 faults | 100 | 14.27 / 20.68 / 2174.8 | **10.26 / 13.49 / 273.4** |
| **FD004** | 6 cond, 2 faults | 248 | 13.95 / 19.56 / 3156.4 | **10.88 / 15.19 / 1038.6** |

Full tables and plots are stored in [`results/all_subsets_summary.csv`](results/all_subsets_summary.csv) and [`results/subset_comparison.png`](results/subset_comparison.png).

---

## Quick Start

### 1. Run the Full Streaming Stack (Docker Compose)

```bash
docker compose up -d --build
```
*(Use `sudo docker compose up -d --build` if your user is not in the `docker` group. Note: TimescaleDB binds host port `5433` by default to avoid colliding with a local Postgres `5432`.)*

Verify health and live streaming data:

```bash
docker compose ps
curl -s http://localhost:8000/health | python3 -m json.tool
curl -s http://localhost:8001/alerts | python3 -m json.tool
```

Service URLs:
- **Web Portal (Fleet Overview + Inference + Embedded Grafana + Plans):** `http://localhost:8000/portal`
- **Inference API (Swagger):** `http://localhost:8000/docs`
- **Grafana Dashboards & Alerts:** `http://localhost:3000` (`admin` / `admin`)
- **Alert Engine API:** `http://localhost:8001/alerts`
- **Prometheus:** `http://localhost:9090`

### 2. PaaS Subscription Tiers & Demo Keys

Configured via `TENANT_KEYS` in [`docker-compose.yml`](docker-compose.yml):

| Tier | Demo `X-API-Key` | Rate Limit | Max Machines | Batch API | Allowed Subsets |
|---|---|---:|---:|---:|---|
| **Basic** | `basic-demo-key` | 30 req/min | 5 | No | `FD001` |
| **Pro** | `pro-demo-key` | 120 req/min | 50 | Yes | `FD001`–`FD004` |
| **Enterprise** | `ent-demo-key` | 1000 req/min | Unlimited | Yes | `FD001`–`FD004` |

Check live quota consumption:
```bash
curl -s http://localhost:8000/tenant/usage -H "X-API-Key: basic-demo-key" | python3 -m json.tool
```

### 3. Train ML Models Locally

```bash
python3 ml/train_rul.py --subsets FD001 FD002 FD003 FD004 --epochs 60
```

### 4. Run Automated Tests

```bash
python3 -m pytest
```

---

## License

Released under the [MIT License](LICENSE).
