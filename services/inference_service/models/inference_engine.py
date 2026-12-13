"""
Inference Engine - Core preprocessing and RUL/health prediction logic.
Supports both trained PyTorch LSTM bundles (with ConditionNormalizer) and
legacy/mocked scikit-learn or Keras models.
"""

from collections import deque
import logging
import threading
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    import torch
except ImportError:
    torch = None  # type: ignore

logger = logging.getLogger(__name__)

# Accept both short C-MAPSS names (s2, op1) and data_loader names (sensor_2, setting_1)
_ALIAS_MAP: Dict[str, str] = {
    **{f"sensor_{i}": f"s{i}" for i in range(1, 22)},
    "setting_1": "op1",
    "setting_2": "op2",
    "setting_3": "op3",
    "op_setting_1": "op1",
    "op_setting_2": "op2",
    "op_setting_3": "op3",
    "operational_setting_1": "op1",
    "operational_setting_2": "op2",
    "operational_setting_3": "op3",
    # Mapped names from CMAPSSSensorMapper
    "temp_fan_inlet": "s1",
    "temperature": "s2",
    "temp_hpc_outlet": "s3",
    "temp_lpt_outlet": "s4",
    "pressure_fan_inlet": "s5",
    "pressure_bypass": "s6",
    "pressure": "s7",
    "rpm": "s8",
    "rpm_core": "s9",
    "engine_pressure_ratio": "s10",
    "pressure_static_hpc": "s11",
    "fuel_flow_ratio": "s12",
    "rpm_corrected_fan": "s13",
    "rpm_corrected_core": "s14",
    "bypass_ratio": "s15",
    "fuel_air_ratio": "s16",
    "bleed_enthalpy": "s17",
    "fan_speed_demand": "s18",
    "corrected_fan_speed_demand": "s19",
    "coolant_bleed_hpt": "s20",
    "coolant_bleed_lpt": "s21",
}


def canonicalize_reading(reading: Dict[str, float]) -> Dict[str, float]:
    """Normalize sensor/operating-setting aliases to op1..op3 and s1..s21."""
    out: Dict[str, float] = {}
    for key, value in reading.items():
        canon = _ALIAS_MAP.get(key, key)
        if canon not in out:
            out[canon] = float(value)
    return out


class InferenceEngine:
    """
    Core inference engine for RUL and health predictions.
    Handles preprocessing, rolling stream buffering, prediction, and postprocessing.
    """

    def __init__(
        self,
        sequence_length: int = 50,
        n_features: int = 150,
        normalization: str = "standard",
    ):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.normalization = normalization
        self.scaler = StandardScaler()
        self._buffers: Dict[str, Deque[Dict[str, float]]] = {}
        self._buffer_lock = threading.Lock()

        self.rul_thresholds = {
            "healthy": 100,
            "warning": 50,
            "critical": 30,
            "imminent": 10,
        }
        self.health_classes = ["healthy", "warning", "critical", "imminent_failure"]

    def preprocess_sequence(
        self, sequence: List[Dict[str, float]], equipment_id: str
    ) -> np.ndarray:
        """Preprocess generic feature_0..feature_N sequence for legacy/mock models."""
        try:
            features = [
                [reading.get(f"feature_{i}", 0.0) for i in range(self.n_features)]
                for reading in sequence
            ]
            arr = np.array(features, dtype=np.float32)

            if len(arr) < self.sequence_length:
                padding = np.zeros(
                    (self.sequence_length - len(arr), self.n_features),
                    dtype=np.float32,
                )
                arr = np.vstack([padding, arr])
            elif len(arr) > self.sequence_length:
                arr = arr[-self.sequence_length :]

            if self.normalization == "standard" and hasattr(self.scaler, "mean_"):
                arr = self.scaler.transform(arr)

            return arr.reshape(1, self.sequence_length, self.n_features)
        except Exception as e:
            logger.error(f"Preprocessing failed for {equipment_id}: {e}")
            raise

    def preprocess_cmapss_sequence(
        self,
        bundle: Any,
        sequence: List[Dict[str, float]],
        equipment_id: str,
    ) -> np.ndarray:
        """Normalize a sequence of C-MAPSS readings using the bundle's ConditionNormalizer."""
        if not sequence:
            raise ValueError(f"Empty sensor sequence for {equipment_id}")

        rows = [canonicalize_reading(r) for r in sequence]
        needed_cols = ["op1", "op2", "op3"] + list(bundle.sensors)
        df = pd.DataFrame([{c: r.get(c, 0.0) for c in needed_cols} for r in rows])

        df_norm = bundle.normalizer.transform(df)
        vals = df_norm[bundle.sensors].values.astype(np.float32)

        win = bundle.window_size
        if len(vals) < win:
            pad = np.repeat(vals[:1], win - len(vals), axis=0)
            vals = np.vstack([pad, vals])
        elif len(vals) > win:
            vals = vals[-win:]

        return vals.reshape(1, win, len(bundle.sensors))

    def append_and_preprocess(
        self,
        bundle: Any,
        reading: Dict[str, float],
        equipment_id: str,
        reset: bool = False,
    ) -> np.ndarray:
        """Buffer a single live reading per equipment_id and return a 30-cycle window."""
        with self._buffer_lock:
            buf = self._buffers.get(equipment_id)
            if buf is None or buf.maxlen != bundle.window_size:
                buf = deque(maxlen=bundle.window_size)
                self._buffers[equipment_id] = buf
            elif reset:
                buf.clear()
            buf.append(reading)
            seq = list(buf)
        return self.preprocess_cmapss_sequence(bundle, seq, equipment_id)

    def preprocess_features(
        self, features: Dict[str, float], equipment_id: str
    ) -> np.ndarray:
        """Preprocess single-timestep features for Random Forest."""
        try:
            feature_vector = [
                features.get(f"feature_{i}", 0.0) for i in range(self.n_features)
            ]
            arr = np.array(feature_vector, dtype=np.float32).reshape(1, -1)
            if self.normalization == "standard" and hasattr(self.scaler, "mean_"):
                arr = self.scaler.transform(arr)
            return arr
        except Exception as e:
            logger.error(f"Preprocessing failed for {equipment_id}: {e}")
            raise

    def predict_rul(
        self,
        model: Any,
        sequence: np.ndarray,
        return_confidence: bool = False,
    ) -> Tuple[float, Optional[Dict[str, float]]]:
        """Predict RUL using either a PyTorchRULBundle or a Keras/mock .predict() model."""
        if hasattr(model, "net") and hasattr(model, "rul_cap"):
            return self._predict_pytorch_rul(model, sequence, return_confidence)

        try:
            prediction = model.predict(sequence, verbose=0)
            rul = float(prediction[0][0])
            rul = max(0.0, min(rul, 200.0))

            confidence_interval = None
            if return_confidence:
                predictions = np.array(
                    [float(model.predict(sequence, verbose=0)[0][0]) for _ in range(10)]
                )
                confidence_interval = {
                    "lower": float(np.percentile(predictions, 2.5)),
                    "upper": float(np.percentile(predictions, 97.5)),
                    "std": float(np.std(predictions)),
                }
            return rul, confidence_interval
        except Exception as e:
            logger.error(f"RUL prediction failed: {e}")
            raise

    def _predict_pytorch_rul(
        self,
        bundle: Any,
        sequence: np.ndarray,
        return_confidence: bool = False,
    ) -> Tuple[float, Optional[Dict[str, float]]]:
        if torch is None:
            raise ImportError("PyTorch is not installed")

        x = torch.tensor(sequence, dtype=torch.float32)
        bundle.net.eval()
        with torch.no_grad():
            rul = float(bundle.net(x).item() * bundle.rul_cap)
        rul = max(0.0, min(rul, float(bundle.rul_cap)))

        confidence_interval = None
        if return_confidence:
            # Enable dropout layers for Monte Carlo uncertainty estimation
            bundle.net.train()
            samples = []
            with torch.no_grad():
                for _ in range(15):
                    val = float(bundle.net(x).item() * bundle.rul_cap)
                    samples.append(max(0.0, min(val, float(bundle.rul_cap))))
            bundle.net.eval()
            arr = np.array(samples)
            std = float(np.std(arr))
            confidence = round(max(0.5, min(0.99, 1.0 - std / max(bundle.rul_cap, 1))), 3)
            confidence_interval = {
                "lower": round(float(np.percentile(arr, 2.5)), 2),
                "upper": round(float(np.percentile(arr, 97.5)), 2),
                "std": round(std, 2),
                "confidence": confidence,
            }

        return round(rul, 2), confidence_interval

    def predict_health(
        self, model: Any, features: np.ndarray, return_probabilities: bool = False
    ) -> Tuple[str, float, Optional[Dict[str, float]]]:
        """Predict health status using Random Forest."""
        try:
            prediction = model.predict(features)
            predicted_class = self.health_classes[int(prediction[0])]
            probabilities_array = model.predict_proba(features)[0]
            confidence = float(np.max(probabilities_array))

            probabilities = None
            if return_probabilities:
                probabilities = {
                    cls: float(prob)
                    for cls, prob in zip(self.health_classes, probabilities_array)
                }
            return predicted_class, confidence, probabilities
        except Exception as e:
            logger.error(f"Health prediction failed: {e}")
            raise

    def get_health_status_from_rul(self, rul: float) -> str:
        """Determine health status from RUL."""
        if rul >= self.rul_thresholds["healthy"]:
            return "healthy"
        elif rul >= self.rul_thresholds["warning"]:
            return "warning"
        elif rul >= self.rul_thresholds["critical"]:
            return "critical"
        else:
            return "imminent_failure"

    def batch_predict_rul(
        self, model: Any, sequences: List[np.ndarray]
    ) -> List[float]:
        """Batch RUL prediction for either PyTorchRULBundle or Keras/mock models."""
        if hasattr(model, "net") and hasattr(model, "rul_cap"):
            if torch is None:
                raise ImportError("PyTorch is not installed")
            batch = np.vstack(sequences)
            model.net.eval()
            with torch.no_grad():
                preds = model.net(torch.tensor(batch, dtype=torch.float32)).numpy() * model.rul_cap
            return [round(max(0.0, min(float(v), float(model.rul_cap))), 2) for v in preds]

        batch = np.vstack(sequences)
        predictions = model.predict(batch, verbose=0)
        return [max(0.0, min(float(pred[0]), 200.0)) for pred in predictions]

    def validate_input(
        self, features: Dict[str, float], equipment_id: str
    ) -> Tuple[bool, Optional[str]]:
        """Validate input features."""
        if not equipment_id or not isinstance(equipment_id, str):
            return False, "Invalid equipment_id"
        if len(features) != self.n_features:
            return False, f"Expected {self.n_features} features, got {len(features)}"
        for key, value in features.items():
            if not isinstance(value, (int, float)):
                return False, f"Feature {key} must be numeric"
            if np.isnan(value) or np.isinf(value):
                return False, f"Feature {key} contains NaN or Inf"
        return True, None

    @staticmethod
    def get_recommendations(rul: float, health_status: str) -> List[str]:
        """Generate actionable recommendations based on RUL and health status."""
        recommendations: List[str] = []
        if health_status == "imminent_failure":
            recommendations.append("URGENT: Schedule immediate maintenance or shutdown")
            recommendations.append(f"Equipment has only ~{rul:.0f} cycles remaining")
        elif health_status == "critical":
            hours = rul * 0.5
            recommendations.append(f"Schedule maintenance within {hours:.0f} hours")
            recommendations.append("Increase monitoring frequency to 5-minute intervals")
        elif health_status == "warning":
            recommendations.append("Plan maintenance in the next scheduled window")
            recommendations.append("Monitor sensor trends for accelerating degradation")
        else:
            recommendations.append("No action required — equipment operating normally")
        return recommendations
