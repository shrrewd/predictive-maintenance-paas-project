"""
Model Manager — Load and cache models for inference.

Supports three loading strategies:
  1. **PyTorch RUL bundles** (primary) — loads trained ``lstm_model.pt``,
     ``normalizer.joblib``, and ``metadata.json`` from ``artifacts/<SUBSET>``.
  2. **MLflow Model Registry** (optional) — loads registered models when MLflow
     is installed and configured.
  3. **Local TensorFlow / pickle files** (legacy fallback).
"""

import logging
import os
import pickle
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Resolve repo-root rul_model.py without duplicating architecture/normalizer code
_THIS_DIR = Path(__file__).resolve()
for _candidate in [Path("/opt/pm")] + [p / "ml" for p in _THIS_DIR.parents] + list(_THIS_DIR.parents):
    _rm = _candidate / "rul_model.py"
    if _rm.exists() and _rm.stat().st_size > 0:
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

try:
    import torch
    from rul_model import ConditionNormalizer, LSTMNet, load_artifacts
except ImportError as exc:
    torch = None  # type: ignore
    ConditionNormalizer = None  # type: ignore
    LSTMNet = None  # type: ignore
    load_artifacts = None  # type: ignore
    logger.warning("PyTorch/rul_model unavailable: %s", exc)

try:
    import tensorflow as tf
except ImportError:
    tf = None  # type: ignore

try:
    import mlflow
    from mlflow.tracking import MlflowClient
except ImportError:
    mlflow = None  # type: ignore
    MlflowClient = None  # type: ignore


@dataclass
class PyTorchRULBundle:
    """Loaded PyTorch LSTM model paired with its fitted ConditionNormalizer and metadata."""

    subset: str
    net: Any
    normalizer: Any
    metadata: Dict[str, Any]

    @property
    def sensors(self):
        return self.metadata["sensors"]

    @property
    def window_size(self) -> int:
        return int(self.metadata.get("window_size", 30))

    @property
    def rul_cap(self) -> int:
        return int(self.metadata.get("rul_cap", 125))


def _resolve_artifacts_root(configured_dir: Optional[str] = None) -> Optional[Path]:
    """Find the artifacts directory across host dev and Docker container layouts."""
    candidates = []
    env_dir = os.environ.get("ARTIFACTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    if configured_dir:
        candidates.append(Path(configured_dir))
    candidates.extend(
        [Path("/opt/pm/artifacts"), Path("/app/artifacts")]
        + [p / "artifacts" for p in _THIS_DIR.parents]
        + [Path("artifacts")]
    )
    for path in candidates:
        if path.exists() and path.is_dir() and any(path.iterdir()):
            return path
    return None


class ModelManager:
    """
    Manages model loading, caching, and lifecycle.
    Singleton — one instance across the process.
    """

    _instance = None
    _models: Dict[str, Any] = {}
    _model_metadata: Dict[str, Dict[str, Any]] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, "initialized") and self.initialized:
            return
        self.initialized = False
        self._config: Dict[str, Any] = {}
        self._poll_thread: Optional[threading.Thread] = None
        self._poll_running = False
        self._mlflow_client: Optional[Any] = None
        self._mlflow_poll_interval = 60

    def initialize(self, config: Dict[str, Any]) -> None:
        if self.initialized:
            logger.info("Model manager already initialized")
            return

        self._config = config
        logger.info("Initializing model manager...")

        # 1. Load PyTorch RUL artifact bundles (FD001-FD004) if present
        pytorch_cfg = config.get("pytorch_rul", {})
        artifacts_root = _resolve_artifacts_root(pytorch_cfg.get("artifacts_dir"))
        default_subset = os.environ.get(
            "DEFAULT_RUL_SUBSET", pytorch_cfg.get("default_subset", "FD001")
        )
        if artifacts_root is not None and load_artifacts is not None:
            self.load_all_pytorch_bundles(artifacts_root, default_subset=default_subset)

        # 2. Optional MLflow connection (only if explicitly enabled & installed)
        mlflow_cfg = config.get("mlflow", {})
        self._mlflow_uri = mlflow_cfg.get(
            "tracking_uri",
            os.environ.get("MLFLOW_TRACKING_URI", ""),
        )
        self._mlflow_poll_interval = mlflow_cfg.get("poll_interval_seconds", 60)
        if mlflow is not None and self._mlflow_uri:
            try:
                mlflow.set_tracking_uri(self._mlflow_uri)
                self._mlflow_client = MlflowClient(self._mlflow_uri)
                logger.info("MLflow client connected — %s", self._mlflow_uri)
            except Exception as exc:
                logger.warning("MLflow unavailable, using local artifacts: %s", exc)

        # 3. Load any configured fallback models not already loaded by PyTorch bundles
        for model_key, model_cfg in config.get("models", {}).items():
            if not model_cfg.get("warm_start", False):
                continue
            if model_key == "lstm_rul" and self.is_loaded("lstm"):
                continue
            self._load_model(model_key, model_cfg)

        self.initialized = True
        self._start_polling()
        logger.info("Model manager initialized successfully")

    def load_all_pytorch_bundles(
        self, artifacts_root: Path, default_subset: str = "FD001"
    ) -> None:
        """Load every available C-MAPSS subset bundle from artifacts_root."""
        for subset in ("FD001", "FD002", "FD003", "FD004"):
            sub_dir = artifacts_root / subset
            if not (sub_dir / "lstm_model.pt").exists():
                continue
            try:
                bundle = self.load_pytorch_rul_model(sub_dir, subset=subset)
                if subset == default_subset or "lstm" not in self._models:
                    self._models["lstm"] = bundle
                    self._model_metadata["lstm"] = self._model_metadata[f"lstm_{subset}"].copy()
            except Exception as exc:
                logger.error("Failed to load PyTorch RUL bundle %s: %s", subset, exc)

    def load_pytorch_rul_model(
        self, artifact_dir: Path, subset: str = "FD001"
    ) -> PyTorchRULBundle:
        """Load one trained PyTorch LSTM + ConditionNormalizer bundle."""
        if load_artifacts is None:
            raise ImportError("PyTorch/rul_model is required to load RUL bundles")
        net, normalizer, metadata = load_artifacts(Path(artifact_dir), device="cpu")
        bundle = PyTorchRULBundle(
            subset=subset,
            net=net,
            normalizer=normalizer,
            metadata=metadata,
        )
        key = f"lstm_{subset}"
        lstm_metrics = metadata.get("metrics", {}).get("LSTM", {})
        self._models[key] = bundle
        self._model_metadata[key] = {
            "name": f"PyTorch LSTM RUL ({subset})",
            "version": f"pytorch-{subset}-ep{metadata.get('epochs', 60)}",
            "type": "lstm",
            "loaded": True,
            "loaded_at": datetime.utcnow(),
            "path": str(artifact_dir),
            "source": "pytorch_artifacts",
            "performance_metrics": {
                "mae": lstm_metrics.get("MAE"),
                "rmse": lstm_metrics.get("RMSE"),
                "nasa_score": lstm_metrics.get("NASA_score"),
            },
        }
        logger.info("Loaded PyTorch LSTM bundle for %s from %s", subset, artifact_dir)
        return bundle

    def get_rul_bundle(self, subset: str = "FD001") -> Optional[Any]:
        """Return subset-specific PyTorch bundle if loaded, else default 'lstm' model."""
        return self._models.get(f"lstm_{subset}") or self._models.get("lstm")

    def _load_model(self, model_key: str, model_cfg: Dict) -> None:
        """Try MLflow registry first; fall back to local path."""
        registry_name = model_cfg.get("registry_name")
        registry_stage = model_cfg.get("registry_stage", "Production")
        model_type = model_cfg.get("type", self._infer_type(model_key))

        if self._mlflow_client and registry_name:
            try:
                self._load_from_mlflow(
                    model_key, registry_name, registry_stage, model_cfg
                )
                return
            except Exception as exc:
                logger.warning(
                    "MLflow load failed for %s (%s/%s): %s — trying local path",
                    model_key,
                    registry_name,
                    registry_stage,
                    exc,
                )

        local_path = model_cfg.get("path")
        if local_path and Path(local_path).exists():
            try:
                if model_type == "lstm":
                    self.load_lstm_model(
                        local_path,
                        model_cfg.get("name", model_key),
                        model_cfg.get("version", "local"),
                    )
                else:
                    self.load_sklearn_model(
                        local_path,
                        model_cfg.get("name", model_key),
                        model_cfg.get("version", "local"),
                        model_key=model_key,
                    )
                return
            except Exception as exc:
                logger.warning("Local load skipped/failed for %s: %s", model_key, exc)

        if model_key not in self._model_metadata:
            self._model_metadata[model_key] = {
                "name": model_cfg.get("name", model_key),
                "version": model_cfg.get("version", "unknown"),
                "type": model_type,
                "loaded": False,
                "error": "No model source available",
            }

    def _load_from_mlflow(
        self,
        model_key: str,
        registry_name: str,
        stage: str,
        model_cfg: Dict,
    ) -> None:
        model_uri = f"models:/{registry_name}/{stage}"
        model = mlflow.pyfunc.load_model(model_uri)
        versions = self._mlflow_client.get_latest_versions(
            registry_name, stages=[stage]
        )
        version_str = versions[0].version if versions else "unknown"

        self._models[model_key] = model
        self._model_metadata[model_key] = {
            "name": model_cfg.get("name", model_key),
            "version": version_str,
            "type": self._infer_type(model_key),
            "loaded": True,
            "loaded_at": datetime.utcnow(),
            "source": "mlflow",
            "registry_name": registry_name,
            "registry_stage": stage,
            "mlflow_uri": model_uri,
        }

    def load_lstm_model(self, model_path: str, model_name: str, version: str):
        if tf is None:
            raise ImportError("tensorflow not installed")
        model = tf.keras.models.load_model(model_path)
        self._models["lstm"] = model
        self._model_metadata["lstm"] = {
            "name": model_name,
            "version": version,
            "type": "lstm",
            "loaded": True,
            "loaded_at": datetime.utcnow(),
            "path": model_path,
            "source": "local",
        }
        return model

    def load_sklearn_model(
        self,
        model_path: str,
        model_name: str,
        version: str,
        model_key: str = "random_forest",
    ):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        self._models[model_key] = model
        self._model_metadata[model_key] = {
            "name": model_name,
            "version": version,
            "type": "random_forest",
            "loaded": True,
            "loaded_at": datetime.utcnow(),
            "path": model_path,
            "source": "local",
        }
        return model

    def _start_polling(self):
        if not self._mlflow_client:
            return
        self._poll_running = True
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()

    def _poll_loop(self):
        while self._poll_running:
            time.sleep(self._mlflow_poll_interval)
            try:
                self._check_for_new_versions()
            except Exception as exc:
                logger.warning("Polling error: %s", exc)

    def _check_for_new_versions(self):
        for model_key, meta in list(self._model_metadata.items()):
            registry_name = meta.get("registry_name")
            stage = meta.get("registry_stage", "Production")
            if not registry_name or not self._mlflow_client:
                continue
            versions = self._mlflow_client.get_latest_versions(
                registry_name, stages=[stage]
            )
            if versions and versions[0].version != meta.get("version"):
                model_cfg = self._config.get("models", {}).get(model_key, {})
                self._load_from_mlflow(model_key, registry_name, stage, model_cfg)

    def stop_polling(self):
        self._poll_running = False
        if self._poll_thread:
            self._poll_thread.join(timeout=5)

    def get_model(self, model_key: str) -> Optional[Any]:
        return self._models.get(model_key)

    def get_model_metadata(self, model_key: str) -> Optional[Dict[str, Any]]:
        return self._model_metadata.get(model_key)

    def list_models(self) -> Dict[str, Dict[str, Any]]:
        return self._model_metadata.copy()

    def reload_model(self, model_key: str) -> None:
        meta = self._model_metadata.get(model_key)
        if not meta:
            raise ValueError(f"Model {model_key} not found")
        if meta.get("source") == "pytorch_artifacts":
            subset = model_key.replace("lstm_", "") if model_key.startswith("lstm_") else "FD001"
            self.load_pytorch_rul_model(Path(meta["path"]), subset=subset)
            return
        model_cfg = self._config.get("models", {}).get(model_key, {})
        if model_cfg:
            self._load_model(model_key, model_cfg)
        elif meta.get("source") == "local":
            if meta["type"] == "lstm":
                self.load_lstm_model(meta["path"], meta["name"], meta["version"])
            else:
                self.load_sklearn_model(
                    meta["path"], meta["name"], meta["version"], model_key=model_key
                )

    def unload_model(self, model_key: str) -> None:
        if model_key in self._models:
            del self._models[model_key]
            if model_key in self._model_metadata:
                self._model_metadata[model_key]["loaded"] = False
                self._model_metadata[model_key]["unloaded_at"] = datetime.utcnow()

    def is_loaded(self, model_key: str) -> bool:
        return model_key in self._models and self._models[model_key] is not None

    def get_model_info(self) -> Dict[str, bool]:
        return {k: v.get("loaded", False) for k, v in self._model_metadata.items()}

    @staticmethod
    def _infer_type(model_key: str) -> str:
        if "lstm" in model_key.lower():
            return "lstm"
        return "random_forest"


# Global singleton
model_manager = ModelManager()
