"""Tests for Phase 3 MQTT bridge, stream processor forwarding, Grafana configs, and end-to-end RUL alerting."""

import importlib.util
import json
from pathlib import Path
import sys
import types
from unittest.mock import MagicMock

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVICES_ROOT = REPO_ROOT / "services"
INFRA_ROOT = REPO_ROOT / "infra"


def _install_stub_if_missing(module_name: str, attrs: dict):
    """Allow importing MQTT/Kafka modules in unit tests without optional broker client libs."""
    if module_name in sys.modules:
        return
    try:
        __import__(module_name)
    except ImportError:
        mod = types.ModuleType(module_name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[module_name] = mod


_install_stub_if_missing("kafka", {"KafkaProducer": MagicMock, "KafkaConsumer": MagicMock})
_install_stub_if_missing("kafka.errors", {"KafkaError": Exception})
_install_stub_if_missing("paho", {})
_install_stub_if_missing("paho.mqtt", {})
_install_stub_if_missing("paho.mqtt.client", {"Client": MagicMock, "MQTTMessage": object})
_install_stub_if_missing("psycopg2", {"connect": MagicMock})
_install_stub_if_missing("psycopg2.pool", {"ThreadedConnectionPool": MagicMock})
_install_stub_if_missing("psycopg2.extras", {"execute_values": MagicMock})

from mqtt_bridge.mqtt_publisher import build_mqtt_message, load_cmapss_rows
from mqtt_bridge.mqtt_to_kafka_bridge import parse_mqtt_payload


def _load_stream_processor_cls():
    """Import StreamProcessor cleanly with stream_processor ahead of colliding package names."""
    sp_dir = str(SERVICES_ROOT / "stream_processor")
    orig_path = list(sys.path)
    # Remove any cached colliding top-level modules from other services
    saved_mods = {}
    for prefix in ("consumer", "features", "writer", "publisher", "metrics"):
        for k in list(sys.modules):
            if k == prefix or k.startswith(f"{prefix}."):
                saved_mods[k] = sys.modules.pop(k)
    try:
        import importlib
        sys.path.insert(0, sp_dir)
        importlib.invalidate_caches()
        spec = importlib.util.spec_from_file_location(
            "sp_pipeline", SERVICES_ROOT / "stream_processor" / "pipeline.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod.StreamProcessor
    finally:
        sys.path[:] = orig_path
        for prefix in ("consumer", "features", "writer", "publisher", "metrics"):
            for k in list(sys.modules):
                if k == prefix or k.startswith(f"{prefix}."):
                    sys.modules.pop(k, None)
        sys.modules.update(saved_mods)


@pytest.mark.unit
class TestMQTTBridge:
    def test_build_and_parse_mqtt_payload_roundtrip(self):
        df = load_cmapss_rows(str(REPO_ROOT / "archive" / "CMaps"), "FD001", [1])
        assert len(df) > 30
        msg = build_mqtt_message(df.iloc[0], "FD001")
        assert msg["equipment_id"] == "ENGINE_0001"
        assert msg["data_source"] == "cmapss"
        assert len(msg["sensors"]) == 21
        assert len(msg["operating_settings"]) == 3

        key, parsed = parse_mqtt_payload(
            json.dumps(msg).encode("utf-8"), "sensors/turbofan/ENGINE_0001"
        )
        assert key == "ENGINE_0001"
        assert parsed["ingest_protocol"] == "mqtt"
        assert parsed["mqtt_topic"] == "sensors/turbofan/ENGINE_0001"

    def test_parse_rejects_bad_payloads(self):
        assert parse_mqtt_payload(b"{not-json", "sensors/x") is None
        assert parse_mqtt_payload(b'{"sensors": {}}', "sensors/x") is None


@pytest.mark.unit
class TestEndToEndMQTTToAlerts:
    def test_cmapss_stream_to_pytorch_lstm_and_alert_rules(self):
        StreamProcessor = _load_stream_processor_cls()
        from services.inference_service.models.model_manager import ModelManager
        from services.inference_service.models.inference_engine import InferenceEngine
        from services.alerting.rules.alert_rules import AlertRuleEngine

        processor = StreamProcessor(
            config_path=str(SERVICES_ROOT / "stream_processor" / "config" / "processor_config.yaml"),
            mock_mode=True,
        )
        df = load_cmapss_rows(str(REPO_ROOT / "archive" / "CMaps"), "FD001", [1])

        # Feed last 35 cycles (approaching failure) through MQTT -> StreamProcessor
        for _, row in df.tail(35).iterrows():
            mqtt_msg = build_mqtt_message(row, "FD001")
            _, kafka_raw = parse_mqtt_payload(
                json.dumps(mqtt_msg).encode("utf-8"),
                "sensors/turbofan/ENGINE_0001",
            )
            processor.process_message(kafka_raw)

        assert processor.stats["messages_processed"] == 35
        assert len(processor.writer.sensor_readings) == 35
        assert len(processor.publisher.messages) == 35

        published_sample = processor.publisher.messages[-1]
        assert "sensor_4" in published_sample["features"]
        assert "op_setting_1" in published_sample["features"]

        mgr = ModelManager()
        mgr.load_all_pytorch_bundles(REPO_ROOT / "artifacts", default_subset="FD001")
        bundle = mgr.get_rul_bundle("FD001")
        engine = InferenceEngine(sequence_length=30, n_features=15)

        rul = None
        for env in processor.publisher.messages:
            arr = engine.append_and_preprocess(bundle, env["features"], env["equipment_id"])
            rul, _ = engine.predict_rul(bundle, arr)

        assert rul is not None and rul < 10.0

        real_alert_cfg = yaml.safe_load(
            (SERVICES_ROOT / "alerting" / "config" / "alert_config.yaml").read_text()
        )
        rule_engine = AlertRuleEngine(real_alert_cfg)
        alerts = rule_engine.evaluate({"equipment_id": "ENGINE_0001", "rul": rul})
        severities = {a.severity.value for a in alerts}
        assert "critical" in severities


@pytest.mark.unit
class TestInfraConfigsValid:
    def test_yaml_and_json_configs_parse(self):
        yaml_paths = [
            REPO_ROOT / "docker-compose.yml",
            INFRA_ROOT / "grafana" / "provisioning" / "datasources" / "datasource.yaml",
            INFRA_ROOT / "grafana" / "provisioning" / "alerting" / "alert_rules.yaml",
            INFRA_ROOT / "grafana" / "provisioning" / "alerting" / "contact_points.yaml",
            INFRA_ROOT / "grafana" / "provisioning" / "alerting" / "notification_policies.yaml",
            INFRA_ROOT / "prometheus" / "prometheus.yml",
        ]
        for path in yaml_paths:
            data = yaml.safe_load(path.read_text())
            assert data is not None, f"Empty YAML: {path}"

        compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
        assert "mosquitto" in compose["services"]
        assert "mqtt-bridge" in compose["services"]
        assert "kafka" in compose["services"]
        assert "zookeeper" not in compose["services"]

        dash = json.loads(
            (INFRA_ROOT / "grafana" / "predictive_maintenance_dashboard.json").read_text()
        )
        raw_sqls = [
            t.get("rawSql", "")
            for p in dash["panels"]
            for t in p.get("targets", [])
        ]
        assert any("FROM predictions" in sql for sql in raw_sqls)
        assert any("FROM alerts" in sql for sql in raw_sqls)
        assert not any("alert_history" in sql for sql in raw_sqls)
