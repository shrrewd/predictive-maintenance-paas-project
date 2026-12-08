"""Unit and API tests for PyTorch RUL serving and PaaS tenant tier enforcement."""

import os
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from services.inference_service.api import auth
from services.inference_service.api.main import app


REPO_ROOT = Path(__file__).resolve().parents[2]
CMAPS_COLS = ["engine", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def _load_real_sequence(subset: str = "FD001", engine_id: int = 1, n_rows: int = 30):
    df = pd.read_csv(
        REPO_ROOT / "archive" / "CMaps" / f"test_{subset}.txt",
        sep=r"\s+",
        header=None,
        names=CMAPS_COLS,
    )
    eng = df[df["engine"] == engine_id].tail(n_rows)
    feature_cols = ["op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    return eng[feature_cols].to_dict(orient="records")


@pytest.fixture
def api_client(monkeypatch):
    monkeypatch.setenv("ENABLE_KAFKA_PIPELINE", "false")
    monkeypatch.setenv("ENABLE_REDIS_CHECK", "false")
    monkeypatch.setenv("ARTIFACTS_DIR", str(REPO_ROOT / "artifacts"))
    monkeypatch.setenv(
        "TENANT_KEYS",
        "key-basic:acme-basic:basic,key-pro:beta-pro:pro,key-ent:mega-ent:enterprise",
    )
    monkeypatch.setenv("ADMIN_API_KEYS", "key-admin")
    auth.reload_keys()
    auth.quota_manager.reset()

    with TestClient(app) as client:
        yield client

    monkeypatch.delenv("TENANT_KEYS", raising=False)
    monkeypatch.delenv("ADMIN_API_KEYS", raising=False)
    auth.reload_keys()
    auth.quota_manager.reset()


@pytest.mark.unit
class TestPyTorchRULInference:
    def test_predict_rul_fd001_with_confidence(self, api_client):
        seq = _load_real_sequence("FD001", engine_id=1, n_rows=30)
        resp = api_client.post(
            "/predict/rul",
            headers={"X-API-Key": "key-pro"},
            json={
                "data": {"equipment_id": "ENG-001", "sequence": seq},
                "subset": "FD001",
                "return_confidence": True,
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert 0.0 <= body["rul_cycles"] <= 125.0
        assert body["health_status"] in {"healthy", "warning", "critical", "imminent_failure"}
        assert "pytorch-FD001" in body["model_version"]
        assert body["confidence_interval"] is not None
        assert body["confidence_interval"]["lower"] <= body["confidence_interval"]["upper"]

    def test_predict_rul_fd004_multi_regime(self, api_client):
        seq = _load_real_sequence("FD004", engine_id=1, n_rows=30)
        resp = api_client.post(
            "/predict/rul",
            headers={"X-API-Key": "key-pro"},
            json={
                "data": {"equipment_id": "ENG-004", "sequence": seq},
                "subset": "FD004",
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert 0.0 <= body["rul_cycles"] <= 125.0
        assert "pytorch-FD004" in body["model_version"]

    def test_sensor_alias_mapping_works(self, api_client):
        raw_seq = _load_real_sequence("FD001", engine_id=2, n_rows=10)
        aliased_seq = [
            {
                **{f"sensor_{i}": row[f"s{i}"] for i in range(1, 22)},
                "setting_1": row["op1"],
                "setting_2": row["op2"],
                "setting_3": row["op3"],
            }
            for row in raw_seq
        ]
        resp = api_client.post(
            "/predict/rul",
            headers={"X-API-Key": "key-basic"},
            json={"data": {"equipment_id": "ENG-ALIAS", "sequence": aliased_seq}},
        )
        assert resp.status_code == 200, resp.text
        assert 0.0 <= resp.json()["rul_cycles"] <= 125.0


@pytest.mark.unit
class TestTenantTierEnforcement:
    def test_missing_or_invalid_key_rejected(self, api_client):
        resp = api_client.get("/tenant/usage")
        assert resp.status_code == 401
        resp2 = api_client.get("/tenant/usage", headers={"X-API-Key": "wrong"})
        assert resp2.status_code == 401

    def test_basic_tier_blocks_batch_and_fd004(self, api_client):
        seq = _load_real_sequence("FD001", engine_id=1, n_rows=5)
        r_batch = api_client.post(
            "/predict/batch",
            headers={"X-API-Key": "key-basic"},
            json={"sequences": [{"equipment_id": "M1", "sequence": seq}]},
        )
        assert r_batch.status_code == 403

        r_fd004 = api_client.post(
            "/predict/rul",
            headers={"X-API-Key": "key-basic"},
            json={"data": {"equipment_id": "M1", "sequence": seq}, "subset": "FD004"},
        )
        assert r_fd004.status_code == 403

    def test_basic_tier_enforces_five_machine_limit(self, api_client):
        seq = _load_real_sequence("FD001", engine_id=1, n_rows=5)
        for i in range(1, 6):
            r = api_client.post(
                "/predict/rul",
                headers={"X-API-Key": "key-basic"},
                json={"data": {"equipment_id": f"M-{i}", "sequence": seq}},
            )
            assert r.status_code == 200

        r6 = api_client.post(
            "/predict/rul",
            headers={"X-API-Key": "key-basic"},
            json={"data": {"equipment_id": "M-6", "sequence": seq}},
        )
        assert r6.status_code == 403

    def test_basic_tier_enforces_rate_limit(self, api_client):
        seq = _load_real_sequence("FD001", engine_id=1, n_rows=5)
        # 1st..30th requests allowed (limit=30/min)
        for _ in range(30):
            r = api_client.post(
                "/predict/rul",
                headers={"X-API-Key": "key-basic"},
                json={"data": {"equipment_id": "M-1", "sequence": seq}},
            )
            assert r.status_code == 200

        r31 = api_client.post(
            "/predict/rul",
            headers={"X-API-Key": "key-basic"},
            json={"data": {"equipment_id": "M-1", "sequence": seq}},
        )
        assert r31.status_code == 429

    def test_pro_tier_batch_and_usage_snapshot(self, api_client):
        seq = _load_real_sequence("FD002", engine_id=1, n_rows=10)
        r = api_client.post(
            "/predict/batch",
            headers={"X-API-Key": "key-pro"},
            json={
                "subset": "FD002",
                "sequences": [
                    {"equipment_id": "P-1", "sequence": seq},
                    {"equipment_id": "P-2", "sequence": seq},
                ],
            },
        )
        assert r.status_code == 200, r.text
        assert r.json()["batch_size"] == 2

        usage = api_client.get("/tenant/usage", headers={"X-API-Key": "key-pro"})
        assert usage.status_code == 200
        u = usage.json()
        assert u["tier"] == "pro"
        assert u["monitored_machines_count"] == 2
        assert u["max_machines"] == 50

    def test_admin_only_reload_enforcement(self, api_client):
        r_pro = api_client.post("/models/reload", headers={"X-API-Key": "key-pro"})
        assert r_pro.status_code == 403
        r_admin = api_client.post("/models/reload", headers={"X-API-Key": "key-admin"})
        assert r_admin.status_code == 200

    def test_web_portal_and_demo_samples_public(self, api_client):
        r_portal = api_client.get("/portal")
        assert r_portal.status_code == 200
        assert "Predictive Maintenance as a Service" in r_portal.text

        r_samples = api_client.get("/demo/samples")
        assert r_samples.status_code == 200
        samples = r_samples.json()
        assert len(samples) == 4
        assert {s["subset"] for s in samples} == {"FD001", "FD004"}
