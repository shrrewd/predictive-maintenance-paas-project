# IoT Predictive Maintenance as a Service (Industry 4.0)

**Digital Transformation Final Project Report — Project 2 (AI Business Model + IoT)**

---

## 1. Executive Summary

Manufacturing plants lose substantial revenue to unplanned equipment breakdowns and premature, calendar-based part replacements. While predictive maintenance using Machine Learning (ML) can estimate equipment **Remaining Useful Life (RUL)** before failure, small and midsize factories rarely possess the streaming infrastructure, MLOps expertise, or upfront capital to build such platforms internally.

This project delivers **Predictive Maintenance as a Service (PaaS)**: an end-to-end IoT telemetry pipeline and subscription API built on the NASA C-MAPSS turbofan benchmark (`FD001`–`FD004`). Live sensor streams flow from **Eclipse Mosquitto (MQTT)** through **Apache Kafka (KRaft)** and a Python **Stream Processor** into **TimescaleDB**, where a trained **PyTorch LSTM** model predicts RUL and triggers real-time **Grafana** and **Alert Engine** warnings. Access is monetized via three enforced API-key tiers (**Basic**, **Pro**, and **Enterprise**). Across all four C-MAPSS subsets, the PyTorch LSTM achieved **9.57–10.88 cycles MAE** on unseen test engines, reducing late-prediction NASA penalties by **1.5× to 8.0×** versus a Random Forest baseline.

---

## 2. Problem Statement & Business Motivation

### 2.1 Why Fixed-Schedule Maintenance Fails
In industrial operations, maintenance typically falls into two flawed extremes:
1. **Reactive maintenance** ("run to failure"): causes emergency line stoppages, overtime labor, and collateral machine damage.
2. **Preventive (calendar-based) maintenance**: replaces healthy components at fixed intervals.

Exploratory analysis of NASA's `FD001` dataset (`100` engines run to failure, `20,631` cycles) illustrates why fixed intervals fail mathematically: observed engine lifespans vary from **128 to 362 cycles** (mean **~206 cycles**). Any fixed servicing threshold set conservatively early (e.g., 125 cycles) wastes up to two-thirds of remaining part life on durable units, while a threshold near the mean (200 cycles) allows shorter-lived units to fail catastrophically before inspection.

### 2.2 The SME Adoption Gap & PaaS Opportunity
Deploying real-time predictive maintenance requires integrating industrial messaging (MQTT/Kafka), time-series persistence, sequence deep learning, alerting, and dashboards. Packaging this stack as a multi-tenant **Platform-as-a-Service (PaaS)** converts heavy upfront CapEx into a predictable monthly OpEx subscription accessible via lightweight MQTT edge gateways and REST API keys.

---

## 3. Data Understanding & Exploratory Findings (`NASA C-MAPSS`)

We utilized all four subsets of the NASA Commercial Modular Aero-Propulsion System Simulation (**C-MAPSS**) dataset (`archive/CMaps/`):

| Subset | Operating Regimes | Fault Modes | Train Engines | Test Engines | Active Sensors Kept |
|---|---:|---|---:|---:|---:|
| **FD001** | 1 | 1 (HPC degradation) | 100 | 100 | 15 |
| **FD002** | 6 | 1 (HPC degradation) | 260 | 259 | 15 |
| **FD003** | 1 | 2 (HPC + Fan) | 100 | 100 | 16 |
| **FD004** | 6 | 2 (HPC + Fan) | 249 | 248 | 16 |

Each record contains `26` columns (`engine`, `cycle`, `3` operating settings `op1`–`op3`, and `21` sensors `s1`–`s21`), with zero missing or duplicate rows. Because RUL is not explicitly stored:
- **Training RUL** is computed as `max_cycle_of_engine - current_cycle`, capped at **`125` cycles** (`RUL_CAP = 125`) because healthy engines exhibit flat sensor signatures early in life.
- **Test sets** contain truncated trajectories cut off prior to failure, evaluated against hidden ground-truth files (`RUL_FD001.txt`–`RUL_FD004.txt`, also clipped at `125` for consistent evaluation).

In `FD001`, six sensors (`s1`, `s5`, `s10`, `s16`, `s18`, `s19`) are constant and carry zero information. Among active sensors, absolute correlation with RUL is strongest for **`s11`** (HPC static pressure, `0.70`), **`s4`** (LPT outlet temperature, `0.68`), **`s12`** (fuel flow ratio, `0.67`), **`s7`** (`0.66`), **`s15`** (`0.64`), and **`s21`** (`0.64`). Aligning engine trajectories backward from failure confirms a flat healthy baseline followed by accelerating monotonic drift in the final ~80–100 cycles.

---

## 4. Machine Learning Design & Verified Benchmarks

### 4.1 Baseline vs. Sequence Architecture
To justify deep learning complexity rather than deploying a black box uncritically, we trained two models per subset ([`ml/train_rul.py`](../ml/train_rul.py), [`ml/rul_model.py`](../ml/rul_model.py)):
1. **Random Forest Regressor (Baseline):** `200` trees (`max_depth=20`) using 10-cycle per-engine rolling mean and standard deviation features. Provides interpretable feature importances (`results/rf_feature_importance_FD001.png`, confirming `s4`, `s9`, `s11`, `s21`, `s15` as key wear drivers).
2. **2-Layer PyTorch LSTM:** `64` hidden units (`dropout=0.2`), `30`-cycle sliding windows, `Adam` (`lr=1e-3`, `weight_decay=1e-4`), normalized target (`RUL / 125`) and gradient clipping (`1.0`) to prevent training plateaus, plus an **85% / 15% engine-level train/validation split** restoring the best validation checkpoint (zero test-set leakage).

### 4.2 Solving Multi-Regime Flight Variance (`FD002` & `FD004`)
In `FD002` and `FD004`, engines switch across `6` altitude/Mach/throttle operating regimes, causing raw sensor values to jump by orders of magnitude across flight conditions rather than degradation. An initial experiment using per-regime `StandardScaler` produced extreme z-score spikes (down to `-51.9` on `s10`) because `s1`, `s5`, `s10`, `s16`, `s18`, `s19` had zero variance within individual regimes, causing severe LSTM overfitting (`train RMSE = 2.89`, `FD002 test MAE = 14.43`).

We resolved this in `ConditionNormalizer` (`ml/rul_model.py`) by:
1. Dropping any sensor whose minimum within-regime standard deviation fell below `1e-5` (`select_active_sensors`).
2. Clustering operating settings (`op1`–`op3`) with `KMeans(k=6)` and fitting a bounded **`MinMaxScaler` per regime** (`[-0.25, 1.25]` clipping at inference).

### 4.3 Evaluation Results (`FD001`–`FD004`)
Evaluated on all `707` unseen test engines (`RUL` capped at `125`, single random seed `42`):

| Subset | Model | MAE (cycles) | RMSE (cycles) | NASA Score |
|---|---|---:|---:|---:|
| **FD001** | Random Forest | 13.61 | 19.92 | 1920.6 |
| **FD001** | **PyTorch LSTM** | **9.57** | **13.06** | **261.8** |
| **FD002** | Random Forest | 12.04 | 15.99 | 1357.3 |
| **FD002** | **PyTorch LSTM** | **10.61** | **14.46** | **878.9** |
| **FD003** | Random Forest | 14.27 | 20.68 | 2174.8 |
| **FD003** | **PyTorch LSTM** | **10.26** | **13.49** | **273.4** |
| **FD004** | Random Forest | 13.95 | 19.56 | 3156.4 |
| **FD004** | **PyTorch LSTM** | **10.88** | **15.19** | **1038.6** |

*See `results/subset_comparison.png` and `results/pred_vs_true_FD001.png`–`FD004.png`.* Because the NASA scoring metric penalizes **late predictions** (predicting more life than remains) exponentially (`exp(d/10) - 1`), the LSTM's **1.5× to 8.0× lower NASA score** directly reduces unplanned factory breakdown risk.

*Academic honesty caveat:* Results reflect a single seed (`42`) and `RUL` capped at `125`. Because the upstream MIT reference repository published no accuracy numbers and used an unrunnable TensorFlow pipeline, claims are benchmarked solely against our own verified Random Forest baseline.

---

## 5. System Architecture & Engineering Choices

### 5.1 End-to-End Streaming Pipeline
```
C-MAPSS Publisher ─▶ Eclipse Mosquitto (MQTT :1883) ─▶ MQTT-Kafka Bridge
   ─▶ Apache Kafka KRaft (raw_sensor_data) ─▶ Stream Processor
   ─▶ TimescaleDB (sensor_readings, engineered_features) + Kafka (processed_features)
   ─▶ PyTorch Inference Service (:8000, 30-cycle buffer + REST API + /portal)
   ─▶ Kafka (failure_predictions) + TimescaleDB (predictions)
   ─▶ Alert Engine (:8001, alerts table) & Grafana (:3000, dashboards + Unified Alerting)
```

### 5.2 Key Architectural Trade-Offs
- **MQTT + KRaft Kafka Bridge:** Edge devices use lightweight MQTT (`eclipse-mosquitto:2`), bridged into Kafka (`apache/kafka:3.7.0` in **KRaft mode**) for durable partitioned processing without Zookeeper overhead.
- **TimescaleDB over InfluxDB:** Chosen to store high-frequency sensor hypertables (`sensor_readings`, `predictions`) alongside relational tables (`equipment`, `alerts`, `maintenance_logs`) in standard SQL/PostgreSQL, simplifying Grafana queries and operational joins.
- **Offline GPU Training, Lightweight CPU Serving:** Training runs locally on an NVIDIA RTX 3070 Ti and exports compact `< 500 KB` bundles (`lstm_model.pt` + `normalizer.joblib` + `metadata.json`), allowing container inference on CPU in ~38 ms without TensorFlow/MLflow/MinIO overhead.
- **Upstream Attribution & Fixes:** Built on the MIT-licensed [`devwithmohit/predictive-maintenance-manufacturing-system`](https://github.com/devwithmohit/predictive-maintenance-manufacturing-system) skeleton, retaining its stream feature extractor, TimescaleDB DDL, and alerting rules while replacing TensorFlow/Zookeeper/MinIO/Redis/Airflow, adding MQTT + PyTorch + PaaS tiers, and fixing upstream bugs (`POSTGRES_INITDB_ARGS` `initdb` failure, broken Grafana Flux/table queries, relative container imports, and 5-minute alert aggregation delays).

---

## 6. Cloud Deployment Architecture (Oracle Cloud Target)

To run alongside an existing personal website inside an **Oracle Cloud Always-Free 12 GB VM** (`arm64` or `x86_64`), [`docker-compose.prod.yml`](../docker-compose.prod.yml) applies strict security and resource bounds:
- **Multi-Arch Images:** All upstream containers (`eclipse-mosquitto:2`, `apache/kafka:3.7.0`, `timescale/timescaledb:latest-pg15`, `grafana/grafana:11.0.0`, `prom/prometheus:latest`, `python:3.10-slim`) support both `amd64` and `arm64`.
- **Memory Caps:** Combined container `mem_limit` ceilings total **~4.06 GB** (`~2.0–2.5 GB` steady-state RSS), leaving **> 7 GB** free for the host OS and existing website.
- **Minimal Attack Surface:** Internal brokers and databases publish zero host ports; only Grafana (`127.0.0.1:3000`) and FastAPI/Portal (`127.0.0.1:8000`) bind locally behind an HTTPS reverse proxy (Caddy/Nginx templates in `infra/cloud/`).

---

## 7. Business Model, Pricing & ROI Impact

### 7.1 Multi-Tenant PaaS Implementation
Rather than leaving the business model purely on slides, [`services/inference_service/api/auth.py`](../services/inference_service/api/auth.py) enforces three live tiers via `X-API-Key` (`GET /tenant/usage` exposes live quota consumption):

| Tier | Modeled Price | Rate Limit | Max Machines | Models | Batch API |
|---|---:|---:|---:|---|---|
| **Basic** | **\$199 / mo** | 30 req/min | 5 | `FD001` only | Blocked (`HTTP 403`) |
| **Pro** | **\$699 / mo** | 120 req/min | 50 | `FD001`–`FD004` | Enabled |
| **Enterprise** | **\$2,499 / mo** | 1,000 req/min | Unlimited | `FD001`–`FD004` + custom | Enabled |

### 7.2 Business Model Canvas Summary
- **Customers:** SME discrete manufacturers & Tier-2/3 industrial suppliers operating 5–200 rotating machines without internal MLOps teams.
- **Value Proposition:** Condition-based RUL alerts replace fixed schedules and prevent unplanned downtime with zero ML CapEx.
- **Channels & Partnerships:** Direct B2B sales, IIoT gateway integrators, and self-serve portal onboarding (`/portal`).
- **Revenue & Costs:** Recurring tiered MRR offset by low per-tenant cloud compute (`~\$25–\$250/mo` variable COGS at scale) and shared platform ops.

### 7.3 Modeled ROI & Break-Even *(Illustrative Assumptions)*
- **Customer ROI (20-machine plant on Pro at \$699/mo):** Year-1 cost including `\$1,500` edge gateway setup is `\$9,888`. Under a conservative assumption of preventing **one** `\$15,000` unplanned breakdown plus `\$3,000` saved in avoided premature servicing (`\$18,000/yr` gross benefit), the factory achieves **82.0% Year-1 ROI** (`6.6-month` payback) and **114.6% Year-2+ ROI**.
- **Provider Break-Even:** Assuming commercial variable COGS of `\$25 / \$75 / \$250` per tenant (`89.3%` blended gross margin across a 50% Basic / 40% Pro / 10% Enterprise mix, `ARPU = \$629.00/mo`, contribution `\$561.50/mo`) against `\$7,000/mo` fixed operating costs (shared cloud/GPU, engineering support, sales), the platform reaches break-even at **13 paying customers** (or **12 Pro-only customers**).

---

## 8. Verification, Limitations & Future Work

### 8.1 Verified System Checks
- **Automated Test Suite:** `43/43` unit and API tests pass (`python3 -m pytest`), covering `AlertRuleEngine`, `InferenceEngine`, MQTT-to-alert pipeline flow, `/portal`, and `Basic`/`Pro`/`Enterprise` quota enforcement (`401`, `403`, `429`).
- **Live End-to-End Docker Stack:** Verified all `10` containers healthy, live MQTT→Kafka→TimescaleDB ingestion (`1,525+` readings, `1,139+` PyTorch predictions across `ENGINE_0001`–`ENGINE_0005`), triggered alerts (`rul_critical`, `rul_warning`, `health_imminent_failure`), and provisioned Grafana Unified Alerting rules (`pm-rul-critical`, `pm-rul-warning`).

### 8.2 Limitations & Next Steps
1. **Simulated Data Domain:** NASA C-MAPSS models turbofan degradation rather than specific plant pumps or CNC spindles; real industrial deployments require pilot data calibration and domain adaptation.
2. **In-Memory Quota State:** `TenantQuotaManager` currently tracks rate windows and active machines in memory; multi-worker horizontal scaling should move counters into TimescaleDB or Redis.
3. **Automated Drift & Retraining:** Offline retraining works via `ml/train_rul.py`, while automated production drift detection and zero-downtime model promotion remain future enhancements.
