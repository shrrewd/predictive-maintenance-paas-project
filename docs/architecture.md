# System Architecture — Predictive Maintenance as a Service

## End-to-End Pipeline

```
NASA C-MAPSS / Factory Edge Devices
        │
        ▼ (MQTT sensors/turbofan/<equipment_id>)
Eclipse Mosquitto (:1883)
        │
        ▼ (mqtt_to_kafka_bridge.py)
Apache Kafka KRaft (:9092 internal / :29092 external)
  ├─ topic: raw_sensor_data
  │       │
  │       ▼
  │  Stream Processor (services/stream_processor)
  │    ├─ Writes raw telemetry -> TimescaleDB (sensor_readings)
  │    ├─ Computes rolling time-domain & FFT features -> TimescaleDB (engineered_features)
  │    └─ Publishes raw + engineered features -> Kafka (processed_features)
  │                                                   │
  │                                                   ▼
  │                                      Inference Service (services/inference_service :8000)
  │                                        ├─ Buffers 30-cycle sliding window per machine
  │                                        ├─ Runs PyTorch LSTM + ConditionNormalizer (FD001-FD004)
  │                                        ├─ Enforces PaaS API-key tier quotas (Basic/Pro/Enterprise)
  │                                        └─ Writes RUL predictions -> TimescaleDB (predictions)
  │                                                                     + Kafka (failure_predictions)
  │                                                                               │
  │                                                                               ▼
  │                                                                  Alert Engine (services/alerting :8001)
  │                                                                    └─ Persists alerts -> TimescaleDB (alerts)
  ▼
Grafana (:3000) + Prometheus (:9090)
  ├─ Queries TimescaleDB hypertables (predictions, sensor_readings, alerts)
  └─ Evaluates Unified Alerting rules (< 24 critical, < 50 warning) -> webhook to Alert Engine
```

## Design Decisions

- **KRaft Kafka over Zookeeper:** Removes the separate Zookeeper container, reducing memory footprint and startup complexity for single-VM cloud hosting.
- **TimescaleDB over InfluxDB:** Keeps SQL compatibility for relational tables (`equipment`, `alerts`, `maintenance_logs`) alongside time-series hypertables (`sensor_readings`, `predictions`).
- **PyTorch LSTM + Per-Condition Scaling:** Single-regime subsets (`FD001`, `FD003`) use global `MinMaxScaler`, while 6-regime subsets (`FD002`, `FD004`) cluster flight operating settings (`KMeans`) and normalize sensors per regime.
- **Offline Training, Lightweight Serving:** Heavy training runs on local GPU (`ml/train_rul.py`) and exports compact `.pt` + `.joblib` artifacts (`artifacts/<subset>/`) for CPU inference in containers.
