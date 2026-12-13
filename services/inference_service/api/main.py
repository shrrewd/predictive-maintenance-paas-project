"""
FastAPI application and endpoints
"""

import os
from pathlib import Path
import time
import logging
from datetime import datetime
from typing import List, Dict
from contextlib import asynccontextmanager

try:
    from shared.logging_config import configure_logging

    configure_logging(service_name="inference-api")
except ImportError:
    pass  # fallback to default logging when shared module unavailable

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request as StarletteRequest
from starlette.responses import Response as StarletteResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import yaml

from .schemas import (
    RULPredictionRequest,
    RULPredictionResponse,
    HealthPredictionRequest,
    HealthPredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthCheckResponse,
    DependencyStatus,
    ModelInfo,
    TenantUsageResponse,
)
from .error_handler import register_error_handlers, APIError
from .auth import TenantContext, quota_manager, verify_api_key
from .metrics import (
    router as metrics_router,
    INFERENCE_REQUESTS_TOTAL,
    INFERENCE_LATENCY_SECONDS,
    PREDICTION_RUL_HOURS,
)
try:
    from ..models.model_manager import model_manager
    from ..models.inference_engine import InferenceEngine
    from ..consumer import KafkaPredictionPipeline
except ImportError:
    from models.model_manager import model_manager
    from models.inference_engine import InferenceEngine
    from consumer import KafkaPredictionPipeline


logger = logging.getLogger(__name__)

# Service startup time
SERVICE_START_TIME = time.time()
CONFIG = {}
kafka_pipeline: KafkaPredictionPipeline = None  # type: ignore

# Rate limiter (keyed by client IP)
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown"""
    # Startup
    logger.info("Starting inference service...")

    # Load configuration
    global CONFIG
    cfg_candidates = [
        Path("inference_service/config/inference_config.yaml"),
        Path("config/inference_config.yaml"),
        Path(__file__).resolve().parents[1] / "config" / "inference_config.yaml",
    ]
    loaded_cfg = False
    for cfg_path in cfg_candidates:
        if cfg_path.exists():
            with open(cfg_path, "r") as f:
                CONFIG = yaml.safe_load(f) or {}
            loaded_cfg = True
            break
    if not loaded_cfg:
        logger.warning("Config file not found. Using defaults.")
        CONFIG = {
            "service": {"name": "inference-service", "version": "1.0.0"},
            "pytorch_rul": {"default_subset": "FD001"},
            "models": {},
            "api": {"cors_origins": ["*"]},
        }

    # Initialize model manager
    try:
        model_manager.initialize(CONFIG)
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")

    # Start Kafka prediction pipeline (background thread unless disabled)
    global kafka_pipeline
    if os.environ.get("ENABLE_KAFKA_PIPELINE", "true").lower() == "true":
        try:
            kafka_pipeline = KafkaPredictionPipeline(
                config=CONFIG,
                model_manager=model_manager,
                inference_engine=inference_engine,
            )
            kafka_pipeline.start()
            logger.info("Kafka prediction pipeline started")
        except Exception as e:
            logger.warning(f"Kafka pipeline not started: {e}")

    yield

    # Shutdown
    logger.info("Shutting down inference service...")
    if kafka_pipeline:
        kafka_pipeline.stop()
    model_manager.stop_polling()


# Create FastAPI app
app = FastAPI(
    title="Predictive Maintenance Inference API",
    description="Real-time inference API for RUL prediction and health classification",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    dependencies=[Depends(verify_api_key)],
)

# Register standardised error handlers & request-ID middleware
register_error_handlers(app)

# Register rate limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Prometheus metrics router (no auth required)
app.include_router(metrics_router)

# Add CORS middleware
_cors_env = os.environ.get("CORS_ORIGINS", "").strip()
_cors_origins = (
    [o.strip() for o in _cors_env.split(",") if o.strip()]
    if _cors_env
    else CONFIG.get("api", {}).get(
        "cors_origins", ["http://localhost:3000", "http://localhost:8000", "http://localhost:8080"]
    )
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# Security headers middleware
class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: StarletteRequest, call_next):
        response: StarletteResponse = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = (
            "max-age=31536000; includeSubDomains"
        )
        response.headers["Cache-Control"] = "no-store"
        return response


app.add_middleware(SecurityHeadersMiddleware)

# Initialize inference engine
inference_engine = InferenceEngine(
    sequence_length=CONFIG.get("preprocessing", {}).get("sequence_length", 50),
    n_features=150,
    normalization=CONFIG.get("preprocessing", {}).get("normalization", "standard"),
)


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "service": "Predictive Maintenance Inference API",
        "version": "1.0.0",
        "status": "running",
        "portal": "/portal",
        "docs": "/docs",
    }


@app.get("/portal", response_class=HTMLResponse, include_in_schema=False)
async def web_portal():
    """Serve the interactive Predictive Maintenance Control Portal."""
    portal_path = Path(__file__).resolve().parents[1] / "web" / "portal.html"
    html = portal_path.read_text(encoding="utf-8")
    grafana_url = os.environ.get("GRAFANA_PUBLIC_URL", "").strip()
    html = html.replace("__GRAFANA_PUBLIC_URL__", grafana_url)
    return HTMLResponse(content=html)


@app.get("/demo/samples", include_in_schema=False)
async def demo_samples():
    """Return real unseen C-MAPSS test engine snapshots for the portal playground."""
    import json

    samples_path = Path(__file__).resolve().parents[1] / "web" / "samples.json"
    return json.loads(samples_path.read_text(encoding="utf-8"))


@app.get("/demo/alerts", include_in_schema=False)
async def demo_alerts(limit: int = 15):
    """Proxy recent alerts from internal alert-engine so production needs no public :8001 port."""
    import asyncio
    import json
    import urllib.request

    alert_url = os.environ.get("ALERT_ENGINE_URL", "http://alert-engine:8001").rstrip("/")

    def _fetch():
        req = urllib.request.Request(f"{alert_url}/alerts?limit={limit}")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        return await asyncio.to_thread(_fetch)
    except Exception as exc:
        logger.debug("Alert-engine proxy unavailable: %s", exc)
        return {"total": 0, "alerts": [], "error": str(exc)}


def _get_db_connection(connect_timeout: int = 3):
    """Open a TimescaleDB connection using environment or YAML defaults."""
    import psycopg2

    db_cfg = CONFIG.get("timescaledb", {})
    return psycopg2.connect(
        host=os.environ.get("DB_HOST", db_cfg.get("host", "timescaledb")),
        port=int(os.environ.get("DB_PORT", db_cfg.get("port", 5432))),
        dbname=os.environ.get(
            "DB_NAME", db_cfg.get("database", "predictive_maintenance")
        ),
        user=os.environ.get("DB_USER", db_cfg.get("user", "pmuser")),
        password=os.environ.get("DB_PASSWORD", db_cfg.get("password", "pmpassword")),
        connect_timeout=connect_timeout,
    )


def _format_machine_name(equipment_id: str) -> str:
    """Turn technical IDs like ENGINE_0002 into 'Engine #2' for non-technical views."""
    if equipment_id.startswith("ENGINE_") and equipment_id[7:].isdigit():
        return f"Engine #{int(equipment_id[7:])}"
    return equipment_id


def _classify_plain_status(rul_cycles: float, health_status: str) -> tuple:
    """Map predicted RUL to alert-aligned status badge & recommendation (<24 Critical, 24-49 Warning, 50+ Normal)."""
    if rul_cycles is None:
        status_norm = (health_status or "").lower()
        if status_norm == "imminent_failure":
            return ("urgent", "Critical", "Schedule immediate inspection")
        if status_norm in ("warning", "critical"):
            return ("watch", "Warning", "Plan maintenance soon")
        return ("normal", "Normal", "Operating normally")
    if rul_cycles < 24:
        return ("urgent", "Critical", "Schedule immediate inspection")
    if rul_cycles < 50:
        return ("watch", "Warning", "Plan maintenance soon")
    return ("normal", "Normal", "Operating normally")


@app.get("/demo/overview", include_in_schema=False)
async def demo_overview():
    """Return a plain-English fleet overview for non-technical portal viewers."""
    import asyncio

    def _fetch_overview():
        conn = _get_db_connection(connect_timeout=3)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT p.equipment_id,
                           p.rul_cycles,
                           p.health_status,
                           p.confidence,
                           p.time,
                           COALESCE(e.location, 'Factory_Floor_1') AS location,
                           COALESCE(p.inline_actual_rul, sr.actual_rul) AS actual_rul
                    FROM (
                        SELECT DISTINCT ON (equipment_id)
                            equipment_id,
                            rul_cycles,
                            health_status,
                            confidence,
                            time,
                            (input_features->>'_actual_rul')::float AS inline_actual_rul
                        FROM predictions
                        ORDER BY equipment_id, time DESC
                    ) p
                    LEFT JOIN equipment e ON p.equipment_id = e.equipment_id
                    LEFT JOIN LATERAL (
                        SELECT (metadata->>'rul')::float AS actual_rul
                        FROM sensor_readings sr
                        WHERE sr.equipment_id = p.equipment_id
                          AND sr.time <= p.time
                          AND sr.metadata ? 'rul'
                        ORDER BY sr.time DESC
                        LIMIT 1
                    ) sr ON p.inline_actual_rul IS NULL
                    """
                )
                rows = cur.fetchall()

                cur.execute(
                    "SELECT COUNT(*) FROM alerts WHERE status = 'triggered'"
                )
                active_alerts = int(cur.fetchone()[0])

                cur.execute(
                    """
                    SELECT equipment_id, severity, message, triggered_at
                    FROM alerts
                    ORDER BY triggered_at DESC
                    LIMIT 6
                    """
                )
                alert_rows = cur.fetchall()
        finally:
            conn.close()

        machines = []
        healthy_count = 0
        watch_count = 0
        urgent_count = 0
        rul_values = []
        actual_values = []
        abs_errors = []

        for equip_id, rul_raw, health_status, conf, ts, location, actual_raw in rows:
            rul_val = round(float(rul_raw or 0.0), 1)
            rul_values.append(rul_val)
            actual_val = round(float(actual_raw), 1) if actual_raw is not None else None
            if actual_val is not None:
                actual_values.append(actual_val)
                abs_errors.append(abs(rul_val - min(actual_val, 125.0)))

            tier, label, action = _classify_plain_status(rul_val, health_status)
            if tier == "urgent":
                urgent_count += 1
            elif tier == "watch":
                watch_count += 1
            else:
                healthy_count += 1

            machines.append(
                {
                    "equipment_id": equip_id,
                    "display_name": _format_machine_name(equip_id),
                    "location": str(location).replace("_", " "),
                    "rul_cycles": rul_val,
                    "actual_rul": actual_val,
                    "tier": tier,
                    "status_label": label,
                    "action": action,
                    "confidence_pct": round(float(conf or 0.0) * 100),
                    "last_updated": ts.isoformat() if ts else None,
                }
            )

        machines.sort(key=lambda m: m["equipment_id"])
        total = len(machines)
        avg_rul = round(sum(rul_values) / total, 1) if total else 0.0
        avg_actual_rul = (
            round(sum(actual_values) / len(actual_values), 1)
            if actual_values
            else None
        )
        avg_error_cycles = (
            round(sum(abs_errors) / len(abs_errors), 1) if abs_errors else None
        )

        recent_alerts = [
            {
                "equipment_id": eq_id,
                "display_name": _format_machine_name(eq_id),
                "severity": sev,
                "message": msg,
                "timestamp": ts.isoformat() if ts else None,
            }
            for eq_id, sev, msg, ts in alert_rows
        ]

        return {
            "available": True,
            "summary": {
                "total_machines": total,
                "healthy_count": healthy_count,
                "watch_count": watch_count,
                "urgent_count": urgent_count,
                "avg_rul_cycles": avg_rul,
                "avg_actual_rul": avg_actual_rul,
                "avg_error_cycles": avg_error_cycles,
                "active_alerts": active_alerts,
            },
            "machines": machines,
            "recent_alerts": recent_alerts,
        }

    try:
        return await asyncio.to_thread(_fetch_overview)
    except Exception as exc:
        logger.debug("Overview DB query unavailable: %s", exc)
        return {
            "available": False,
            "summary": {
                "total_machines": 0,
                "healthy_count": 0,
                "watch_count": 0,
                "urgent_count": 0,
                "avg_rul_cycles": 0.0,
                "active_alerts": 0,
            },
            "machines": [],
            "recent_alerts": [],
        }


@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """
    Health check endpoint

    Returns service status, model availability, and dependency health.
    """
    uptime = time.time() - SERVICE_START_TIME
    deps: Dict[str, DependencyStatus] = {}
    overall = "healthy"

    # --- TimescaleDB check ---
    try:
        _t0 = time.time()
        conn = _get_db_connection(connect_timeout=3)
        conn.close()
        deps["timescaledb"] = DependencyStatus(
            name="timescaledb",
            status="healthy",
            latency_ms=round((time.time() - _t0) * 1000, 2),
        )
    except Exception as exc:
        deps["timescaledb"] = DependencyStatus(
            name="timescaledb",
            status="unhealthy",
            details=str(exc)[:200],
        )
        overall = "degraded"

    # --- Kafka check ---
    try:
        from kafka import KafkaConsumer as _KC

        _t0 = time.time()
        bootstrap = os.environ.get(
            "KAFKA_BOOTSTRAP_SERVERS",
            CONFIG.get("kafka", {}).get("bootstrap_servers", "kafka:29092"),
        )
        _kc = _KC(bootstrap_servers=bootstrap, request_timeout_ms=3000)
        _kc.topics()
        _kc.close()
        deps["kafka"] = DependencyStatus(
            name="kafka",
            status="healthy",
            latency_ms=round((time.time() - _t0) * 1000, 2),
        )
    except Exception as exc:
        deps["kafka"] = DependencyStatus(
            name="kafka",
            status="unhealthy",
            details=str(exc)[:200],
        )
        overall = "degraded"

    # --- Redis check (optional; disabled in slim stack) ---
    if os.environ.get("ENABLE_REDIS_CHECK", "false").lower() == "true":
        try:
            import redis as _redis

            _t0 = time.time()
            r = _redis.Redis(
                host=os.environ.get(
                    "REDIS_HOST", CONFIG.get("redis", {}).get("host", "redis")
                ),
                port=int(
                    os.environ.get("REDIS_PORT", CONFIG.get("redis", {}).get("port", 6379))
                ),
                socket_timeout=3,
            )
            r.ping()
            r.close()
            deps["redis"] = DependencyStatus(
                name="redis",
                status="healthy",
                latency_ms=round((time.time() - _t0) * 1000, 2),
            )
        except Exception as exc:
            deps["redis"] = DependencyStatus(
                name="redis",
                status="unhealthy",
                details=str(exc)[:200],
            )
            overall = "degraded"

    # --- Model status ---
    model_info = model_manager.get_model_info()
    any_model_loaded = any(model_info.values()) if model_info else False
    if not any_model_loaded:
        overall = "degraded"

    # --- Kafka pipeline ---
    pipeline_status = (
        "running"
        if kafka_pipeline and getattr(kafka_pipeline, "_running", False)
        else "stopped"
    )
    deps["kafka_pipeline"] = DependencyStatus(
        name="kafka_pipeline",
        status="healthy" if pipeline_status == "running" else "unknown",
        details=pipeline_status,
    )

    return HealthCheckResponse(
        status=overall,
        version=CONFIG.get("service", {}).get("version", "1.0.0"),
        models_loaded=model_info,
        uptime=uptime,
        timestamp=datetime.utcnow(),
        dependencies=deps,
    )


@app.get("/tenant/usage", response_model=TenantUsageResponse)
async def get_tenant_usage(tenant: TenantContext = Depends(verify_api_key)):
    """Return the authenticated tenant's subscription tier and live quota usage."""
    return TenantUsageResponse(**quota_manager.get_usage(tenant))


@app.get("/models", response_model=List[ModelInfo])
async def list_models():
    """
    List all available models and their metadata
    """
    models_metadata = model_manager.list_models()

    return [
        ModelInfo(
            name=metadata["name"],
            version=metadata["version"],
            type=metadata["type"],
            loaded=metadata.get("loaded", False),
            last_updated=metadata.get("loaded_at"),
            performance_metrics=metadata.get("performance_metrics"),
        )
        for metadata in models_metadata.values()
    ]


@app.post("/models/reload")
@limiter.limit("5/hour")
async def reload_models(request: Request, model_key: str = None):
    """
    Reload models from MLflow registry or local paths.

    If ``model_key`` is provided, only that model is reloaded.
    Otherwise all configured models are reloaded.
    """
    try:
        if model_key:
            model_manager.reload_model(model_key)
            return {"status": "ok", "reloaded": [model_key]}
        else:
            reloaded = []
            for key in list(model_manager.list_models().keys()):
                try:
                    model_manager.reload_model(key)
                    reloaded.append(key)
                except Exception as exc:
                    logger.warning("Failed to reload %s: %s", key, exc)
            return {"status": "ok", "reloaded": reloaded}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Model reload error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Reload failed: {exc}")


@app.post("/predict/rul", response_model=RULPredictionResponse)
@limiter.limit("1000/minute")
async def predict_rul(
    payload: RULPredictionRequest,
    request: Request,
    tenant: TenantContext = Depends(verify_api_key),
):
    """
    Predict Remaining Useful Life (RUL)

    Uses trained PyTorch LSTM model (for C-MAPSS subsets FD001-FD004) to predict
    equipment RUL from sensor sequence. Enforces tenant tier quotas.
    """
    quota_manager.check_subset_access(tenant, payload.subset)
    quota_manager.check_machine_quota(tenant, [payload.data.equipment_id])

    try:
        model = model_manager.get_rul_bundle(payload.subset)
        if model is None:
            raise APIError(
                status_code=503,
                error="model_unavailable",
                message=f"LSTM model for {payload.subset} not loaded",
            )

        if hasattr(model, "net"):
            sequence = inference_engine.preprocess_cmapss_sequence(
                model, payload.data.sequence, payload.data.equipment_id
            )
        else:
            sequence = inference_engine.preprocess_sequence(
                payload.data.sequence, payload.data.equipment_id
            )

        _rul_start = time.time()
        rul, confidence_interval = inference_engine.predict_rul(
            model, sequence, return_confidence=payload.return_confidence
        )
        INFERENCE_LATENCY_SECONDS.labels(model="lstm").observe(time.time() - _rul_start)
        INFERENCE_REQUESTS_TOTAL.labels(model="lstm", status="success").inc()

        health_status = inference_engine.get_health_status_from_rul(rul)
        PREDICTION_RUL_HOURS.labels(equipment_id=payload.data.equipment_id).set(
            rul * 0.5
        )

        model_metadata = (
            model_manager.get_model_metadata(f"lstm_{payload.subset}")
            or model_manager.get_model_metadata("lstm")
            or {}
        )
        model_version = model_metadata.get("version", "unknown")

        std_val = confidence_interval.get("std") if confidence_interval else None
        rul_cap = float(getattr(model, "rul_cap", 125) or 125)
        pred_confidence = (
            round(max(0.5, min(0.99, 1.0 - float(std_val) / max(rul_cap, 1.0))), 3)
            if std_val is not None
            else None
        )

        return RULPredictionResponse(
            equipment_id=payload.data.equipment_id,
            rul_cycles=rul,
            rul_hours=round(rul * 0.5, 2),
            anomaly_score=None,
            health_status=health_status,
            confidence=pred_confidence,
            confidence_interval=confidence_interval,
            timestamp=datetime.utcnow(),
            model_version=model_version,
            recommendations=inference_engine.get_recommendations(rul, health_status),
        )

    except APIError:
        INFERENCE_REQUESTS_TOTAL.labels(model="lstm", status="error").inc()
        raise
    except Exception as e:
        INFERENCE_REQUESTS_TOTAL.labels(model="lstm", status="error").inc()
        logger.error(f"RUL prediction error: {e}")
        raise APIError(
            status_code=500,
            error="prediction_error",
            message=f"RUL prediction failed: {str(e)}",
        )


@app.post("/predict/health", response_model=HealthPredictionResponse)
@limiter.limit("1000/minute")
async def predict_health(
    payload: HealthPredictionRequest,
    request: Request,
    tenant: TenantContext = Depends(verify_api_key),
):
    """
    Predict Health Status

    Uses Random Forest to classify equipment health from current sensor readings.
    """
    quota_manager.check_machine_quota(tenant, [payload.data.equipment_id])
    try:
        # Get model
        model = model_manager.get_model("random_forest")
        if model is None:
            raise APIError(
                status_code=503,
                error="model_unavailable",
                message="Random Forest model not loaded",
            )

        # Preprocess
        features = inference_engine.preprocess_features(
            payload.data.features, payload.data.equipment_id
        )

        # Predict (instrumented)
        _health_start = time.time()
        predicted_class, confidence, probabilities = inference_engine.predict_health(
            model, features, return_probabilities=payload.return_probabilities
        )
        INFERENCE_LATENCY_SECONDS.labels(model="random_forest").observe(
            time.time() - _health_start
        )
        INFERENCE_REQUESTS_TOTAL.labels(model="random_forest", status="success").inc()

        # Get model version
        model_metadata = model_manager.get_model_metadata("random_forest")
        model_version = model_metadata.get("version", "unknown")

        # Health status code mapping
        status_codes = {
            "healthy": 0,
            "warning": 1,
            "critical": 2,
            "imminent_failure": 3,
        }

        return HealthPredictionResponse(
            equipment_id=payload.data.equipment_id,
            health_status=predicted_class,
            health_status_code=status_codes.get(predicted_class),
            probabilities=probabilities,
            anomaly_score=None,
            confidence=confidence,
            timestamp=datetime.utcnow(),
            model_version=model_version,
        )

    except APIError:
        INFERENCE_REQUESTS_TOTAL.labels(model="random_forest", status="error").inc()
        raise
    except Exception as e:
        INFERENCE_REQUESTS_TOTAL.labels(model="random_forest", status="error").inc()
        logger.error(f"Health prediction error: {e}")
        raise APIError(
            status_code=500,
            error="prediction_error",
            message=f"Health prediction failed: {str(e)}",
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
@limiter.limit("1000/minute")
async def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
    tenant: TenantContext = Depends(verify_api_key),
):
    """
    Batch RUL Predictions

    Process multiple equipment sequences in a single request (Pro/Enterprise tiers).
    """
    quota_manager.check_batch_access(tenant)
    quota_manager.check_subset_access(tenant, payload.subset)
    quota_manager.check_machine_quota(
        tenant, [s.equipment_id for s in payload.sequences]
    )

    try:
        model = model_manager.get_rul_bundle(payload.subset)
        if model is None:
            raise APIError(
                status_code=503,
                error="model_unavailable",
                message=f"LSTM model for {payload.subset} not loaded",
            )

        start_time = time.time()
        predictions = []

        model_metadata = (
            model_manager.get_model_metadata(f"lstm_{payload.subset}")
            or model_manager.get_model_metadata("lstm")
            or {}
        )
        model_version = model_metadata.get("version", "unknown")

        for seq_data in payload.sequences:
            try:
                if hasattr(model, "net"):
                    sequence = inference_engine.preprocess_cmapss_sequence(
                        model, seq_data.sequence, seq_data.equipment_id
                    )
                else:
                    sequence = inference_engine.preprocess_sequence(
                        seq_data.sequence, seq_data.equipment_id
                    )

                rul, _ = inference_engine.predict_rul(
                    model, sequence, return_confidence=False
                )
                health_status = inference_engine.get_health_status_from_rul(rul)

                predictions.append(
                    RULPredictionResponse(
                        equipment_id=seq_data.equipment_id,
                        rul_cycles=rul,
                        rul_hours=round(rul * 0.5, 2),
                        health_status=health_status,
                        timestamp=datetime.utcnow(),
                        model_version=model_version,
                    )
                )
            except Exception as e:
                logger.error(f"Failed to process {seq_data.equipment_id}: {e}")
                continue

        processing_time_ms = (time.time() - start_time) * 1000

        return BatchPredictionResponse(
            results=predictions,
            batch_size=len(predictions),
            processing_time_ms=processing_time_ms,
            timestamp=datetime.utcnow(),
        )

    except APIError:
        raise
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise APIError(
            status_code=500,
            error="prediction_error",
            message=f"Batch prediction failed: {str(e)}",
        )


@app.post("/train")
@limiter.limit("2/hour")
async def trigger_training(request: Request, model_type: str = "all"):
    """
    Trigger model retraining.

    This is an admin-only endpoint (requires ADMIN_API_KEY).
    Runs a retraining check asynchronously.

    Args:
        model_type: Which model to retrain — "lstm", "rf", or "all".
    """
    import threading

    valid_types = {"lstm", "rf", "all"}
    if model_type not in valid_types:
        raise APIError(
            status_code=400,
            error="invalid_model_type",
            message=f"model_type must be one of {valid_types}",
        )

    def _run_retrain():
        try:
            logger.info("Manual retraining triggered for model_type=%s", model_type)
            # Import retraining pipeline if available
            try:
                import sys
                from pathlib import Path

                sys.path.insert(
                    0,
                    str(Path(__file__).resolve().parent.parent.parent / "ml_pipeline"),
                )
                from retrain.retrain_pipeline import RetrainingPipeline

                pipeline = RetrainingPipeline()
                pipeline.trigger_retraining(
                    reason=f"Manual trigger via API (model_type={model_type})"
                )
                logger.info("Retraining completed successfully")
            except ImportError:
                logger.warning("ml_pipeline not available — retraining skipped")
        except Exception:
            logger.exception("Retraining failed")

    thread = threading.Thread(target=_run_retrain, daemon=True)
    thread.start()

    return {
        "status": "accepted",
        "message": f"Retraining triggered for model_type={model_type}. Running in background.",
        "timestamp": datetime.utcnow().isoformat(),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=CONFIG.get("service", {}).get("host", "0.0.0.0"),
        port=CONFIG.get("service", {}).get("port", 8000),
        workers=CONFIG.get("service", {}).get("workers", 4),
    )
