"""
Shared RUL model architecture, condition-aware preprocessing, and artifact I/O.
Used by both offline training (train_rul.py) and online FastAPI inference.
"""

import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler, StandardScaler

COLS = ["engine", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
OP_COLS = ["op1", "op2", "op3"]
RUL_CAP = 125
WINDOW = 30


class ConditionNormalizer:
    """
    Normalizes C-MAPSS sensor columns globally (single operating condition)
    or per operating-condition cluster (multi-regime subsets like FD002/FD004).
    """

    def __init__(self, sensors: List[str], n_regimes: int = 1):
        self.sensors = list(sensors)
        self.n_regimes = n_regimes
        self.op_scaler: Optional[StandardScaler] = None
        self.kmeans: Optional[KMeans] = None
        self.sensor_scalers: Dict[int, object] = {}

    @staticmethod
    def detect_regimes(df: pd.DataFrame) -> int:
        """Estimate discrete operating regimes from rounded operating settings."""
        unique_ops = df[OP_COLS].round(0).drop_duplicates()
        return 6 if len(unique_ops) > 1 else 1

    def fit(self, df: pd.DataFrame) -> "ConditionNormalizer":
        """Fit operating-condition clusters (if >1 regime) and sensor scalers."""
        if self.n_regimes <= 1:
            self.sensor_scalers = {0: MinMaxScaler().fit(df[self.sensors].values)}
            return self

        self.op_scaler = StandardScaler().fit(df[OP_COLS].values)
        ops_scaled = self.op_scaler.transform(df[OP_COLS].values)
        self.kmeans = KMeans(n_clusters=self.n_regimes, random_state=42, n_init=10).fit(ops_scaled)
        regimes = self.kmeans.predict(ops_scaled)

        self.sensor_scalers = {}
        for regime_id in range(self.n_regimes):
            mask = regimes == regime_id
            if not np.any(mask):
                raise ValueError(f"Operating regime {regime_id} has zero training rows")
            self.sensor_scalers[regime_id] = MinMaxScaler().fit(df.loc[mask, self.sensors].values)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of df with normalized sensor columns."""
        out = df.copy()
        if self.n_regimes <= 1:
            out[self.sensors] = self.sensor_scalers[0].transform(out[self.sensors].values)
            return out

        assert self.op_scaler is not None and self.kmeans is not None
        ops_scaled = self.op_scaler.transform(out[OP_COLS].values)
        regimes = self.kmeans.predict(ops_scaled)
        vals = out[self.sensors].values.astype(np.float64, copy=True)

        for regime_id, scaler in self.sensor_scalers.items():
            mask = regimes == regime_id
            if np.any(mask):
                vals[mask] = np.clip(scaler.transform(vals[mask]), -0.25, 1.25)

        out[self.sensors] = vals
        return out


def select_active_sensors(df: pd.DataFrame, n_regimes: int) -> List[str]:
    """Select sensors with meaningful variance (globally or across all operating regimes)."""
    all_sensors = COLS[5:]
    if n_regimes <= 1:
        return [s for s in all_sensors if df[s].std() > 1e-6]

    op_scaler = StandardScaler().fit(df[OP_COLS].values)
    ops_scaled = op_scaler.transform(df[OP_COLS].values)
    regimes = KMeans(n_clusters=n_regimes, random_state=42, n_init=10).fit_predict(ops_scaled)
    min_regime_std = df.groupby(regimes)[all_sensors].std().min()
    return [s for s in all_sensors if min_regime_std[s] > 1e-5]


class LSTMNet(nn.Module):
    """Two-layer LSTM with MLP regression head for RUL prediction."""

    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def pad_or_trim_window(vals: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Pad short sequences by repeating the first reading, or take the latest window."""
    if len(vals) < window:
        pad = np.repeat(vals[:1], window - len(vals), axis=0)
        return np.vstack([pad, vals])
    return vals[-window:]


def make_windows(
    df: pd.DataFrame,
    sensors: List[str],
    window: int = WINDOW,
    with_target: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build sliding windows (training) or final-cycle windows (test/inference) per engine."""
    X, y = [], []
    for _, engine_df in df.groupby("engine"):
        vals = engine_df[sensors].values
        if with_target:
            tgt = engine_df["RUL"].values
            if len(vals) < window:
                pad_len = window - len(vals)
                vals = np.vstack([np.repeat(vals[:1], pad_len, axis=0), vals])
                tgt = np.concatenate([np.repeat(tgt[:1], pad_len), tgt])
            for i in range(window, len(vals) + 1):
                X.append(vals[i - window : i])
                y.append(tgt[i - 1])
        else:
            X.append(pad_or_trim_window(vals, window))

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32) if with_target else None
    return X_arr, y_arr


def save_artifacts(
    output_dir: Path,
    net: LSTMNet,
    normalizer: ConditionNormalizer,
    metadata: Dict,
) -> None:
    """Save PyTorch weights, normalizer, and metadata JSON to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": net.state_dict(),
        "n_features": net.n_features,
        "hidden_size": net.hidden_size,
        "num_layers": net.num_layers,
        "dropout": net.dropout,
    }
    torch.save(checkpoint, output_dir / "lstm_model.pt")
    joblib.dump(normalizer, output_dir / "normalizer.joblib")
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def load_artifacts(artifact_dir: Path, device: str = "cpu") -> Tuple[LSTMNet, ConditionNormalizer, Dict]:
    """Load saved PyTorch LSTM model, ConditionNormalizer, and metadata JSON."""
    ml_dir = str(Path(__file__).resolve().parent)
    if ml_dir not in sys.path:
        sys.path.insert(0, ml_dir)
    checkpoint = torch.load(artifact_dir / "lstm_model.pt", map_location=device)
    net = LSTMNet(
        n_features=checkpoint["n_features"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"],
    ).to(device)
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()

    normalizer = joblib.load(artifact_dir / "normalizer.joblib")
    with open(artifact_dir / "metadata.json", "r") as f:
        metadata = json.load(f)
    return net, normalizer, metadata
