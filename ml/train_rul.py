"""
Train and evaluate Random Forest & PyTorch LSTM models on NASA C-MAPSS subsets
(FD001-FD004), saving trained LSTM artifacts, evaluation CSVs, and plots.

Run from repo root:
  python3 train_rul.py --subsets FD001 FD002 FD003 FD004 --epochs 60
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor

from rul_model import (
    COLS,
    RUL_CAP,
    WINDOW,
    ConditionNormalizer,
    LSTMNet,
    make_windows,
    save_artifacts,
    select_active_sensors,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "archive" / "CMaps"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
RESULTS_DIR = REPO_ROOT / "results"


def load_subset(subset: str) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load train, test, and capped ground-truth RUL for one C-MAPSS subset."""
    train = pd.read_csv(DATA_DIR / f"train_{subset}.txt", sep=r"\s+", header=None, names=COLS)
    test = pd.read_csv(DATA_DIR / f"test_{subset}.txt", sep=r"\s+", header=None, names=COLS)
    true_rul = pd.read_csv(DATA_DIR / f"RUL_{subset}.txt", header=None, names=["rul"])["rul"].values
    train["RUL"] = (train.groupby("engine")["cycle"].transform("max") - train["cycle"]).clip(upper=RUL_CAP)
    true_rul = np.clip(true_rul, 0, RUL_CAP)
    return train, test, true_rul


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute asymmetric NASA PHM08 scoring function (lower is better)."""
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def evaluate_predictions(subset: str, model_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Compute MAE, RMSE, and NASA score and print a concise line."""
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    score = nasa_score(y_true, y_pred)
    print(f"[{subset}] {model_name:14s} MAE={mae:6.2f}  RMSE={rmse:6.2f}  NASA={score:10.1f}")
    return {
        "subset": subset,
        "model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "NASA_score": round(score, 2),
        "n_test_engines": int(len(y_true)),
    }


def add_rolling_features(df: pd.DataFrame, sensors: List[str], window: int = 10) -> pd.DataFrame:
    """Compute per-engine rolling mean and standard deviation features for Random Forest."""
    out = df.copy()
    grouped = out.groupby("engine")
    extra_cols = {}
    for s in sensors:
        extra_cols[f"{s}_mean"] = grouped[s].transform(lambda x: x.rolling(window, min_periods=1).mean())
        extra_cols[f"{s}_std"] = grouped[s].transform(lambda x: x.rolling(window, min_periods=1).std()).fillna(0.0)
    return pd.concat([out, pd.DataFrame(extra_cols, index=out.index)], axis=1)


def train_random_forest(
    train_norm: pd.DataFrame,
    test_norm: pd.DataFrame,
    sensors: List[str],
) -> Tuple[np.ndarray, RandomForestRegressor, List[str]]:
    """Train Random Forest on rolling features and predict last cycle of each test engine."""
    tr = add_rolling_features(train_norm, sensors)
    te = add_rolling_features(test_norm, sensors)
    feats = [c for c in tr.columns if c not in ("engine", "cycle", "RUL")]

    rf = RandomForestRegressor(n_estimators=200, max_depth=20, n_jobs=-1, random_state=42)
    rf.fit(tr[feats], tr["RUL"])
    last = te.groupby("engine").tail(1)
    pred = np.clip(rf.predict(last[feats]), 0, RUL_CAP)
    return pred, rf, feats


def train_lstm(
    train_norm: pd.DataFrame,
    test_norm: pd.DataFrame,
    sensors: List[str],
    epochs: int,
    batch_size: int = 256,
) -> Tuple[np.ndarray, LSTMNet]:
    """Train PyTorch 2-layer LSTM using an engine-level train/val split to prevent overfitting."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  LSTM device: {device}")

    engines = np.array(sorted(train_norm["engine"].unique()))
    rng = np.random.default_rng(42)
    perm_engines = rng.permutation(engines)
    val_count = max(1, int(0.15 * len(engines)))
    val_engines = set(perm_engines[:val_count])

    tr_split = train_norm[~train_norm["engine"].isin(val_engines)]
    va_split = train_norm[train_norm["engine"].isin(val_engines)]

    X_train, y_train = make_windows(tr_split, sensors, WINDOW, with_target=True)
    X_val, y_val = make_windows(va_split, sensors, WINDOW, with_target=True)
    X_test, _ = make_windows(test_norm, sensors, WINDOW, with_target=False)

    torch.manual_seed(42)
    if device == "cuda":
        torch.cuda.manual_seed_all(42)

    net = LSTMNet(n_features=len(sensors)).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    X_t = torch.tensor(X_train, device=device)
    y_t = torch.tensor(y_train / RUL_CAP, device=device)
    X_v = torch.tensor(X_val, device=device)
    y_v = torch.tensor(y_val / RUL_CAP, device=device)
    n_samples = len(X_t)

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = 1

    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(n_samples, device=device)
        total_loss = 0.0
        for i in range(0, n_samples, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_t[idx], y_t[idx]
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(net(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(idx)

        net.eval()
        with torch.no_grad():
            val_loss = nn.functional.mse_loss(net(X_v), y_v).item()
            val_rmse = float(np.sqrt(val_loss) * RUL_CAP)
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
            train_rmse = np.sqrt(total_loss / n_samples) * RUL_CAP
            print(f"    epoch {epoch + 1:2d}/{epochs}  train RMSE={train_rmse:.2f}  val RMSE={val_rmse:.2f}")

    assert best_state is not None
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"  Restored best val checkpoint: epoch {best_epoch} (val RMSE={best_val_rmse:.2f})")

    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(X_test, device=device)).cpu().numpy() * RUL_CAP
    return np.clip(pred, 0, RUL_CAP), net


def save_subset_plots(
    subset: str,
    true_rul: np.ndarray,
    preds: Dict[str, np.ndarray],
    rf: RandomForestRegressor,
    feats: List[str],
) -> None:
    """Save predicted-vs-true scatter plot and RF feature importance chart."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(preds), figsize=(6 * len(preds), 5), squeeze=False)
    for ax, (name, p) in zip(axes[0], preds.items()):
        ax.scatter(true_rul, p, s=14, alpha=0.8)
        ax.plot([0, RUL_CAP], [0, RUL_CAP], "r--")
        ax.set_xlabel("True RUL (cycles)")
        ax.set_ylabel("Predicted RUL")
        ax.set_title(f"{name} - {subset}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"pred_vs_true_{subset}.png", dpi=130)
    plt.close(fig)

    imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False).head(12)
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    imp[::-1].plot.barh(ax=ax2)
    ax2.set_title(f"Top features (Random Forest - {subset})")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"rf_feature_importance_{subset}.png", dpi=130)
    plt.close(fig2)


def save_summary_plot(summary_df: pd.DataFrame) -> None:
    """Save side-by-side MAE and RMSE comparison across subsets."""
    if summary_df.empty:
        return
    subsets = summary_df["subset"].unique()
    models = summary_df["model"].unique()
    x = np.arange(len(subsets))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        for idx, model in enumerate(models):
            vals = [
                summary_df.loc[(summary_df["subset"] == s) & (summary_df["model"] == model), metric].values[0]
                for s in subsets
            ]
            offset = (idx - (len(models) - 1) / 2) * width
            bars = ax.bar(x + offset, vals, width, label=model)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(subsets)
        ax.set_ylabel(f"{metric} (cycles)")
        ax.set_title(f"{metric} across C-MAPSS subsets (lower is better)")
        ax.legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "subset_comparison.png", dpi=130)
    plt.close(fig)


def run_subset(subset: str, epochs: int) -> List[Dict]:
    """Run preprocessing, RF + LSTM training, evaluation, and artifact export for one subset."""
    train_df, test_df, true_rul = load_subset(subset)
    n_regimes = ConditionNormalizer.detect_regimes(train_df)
    sensors = select_active_sensors(train_df, n_regimes=n_regimes)

    print(
        f"\n=== {subset}: {train_df.engine.nunique()} train engines, "
        f"{test_df.engine.nunique()} test engines, {len(sensors)} active sensors, "
        f"{n_regimes} operating regime(s) ==="
    )

    normalizer = ConditionNormalizer(sensors=sensors, n_regimes=n_regimes).fit(train_df)
    train_norm = normalizer.transform(train_df)
    test_norm = normalizer.transform(test_df)

    rf_pred, rf_model, rf_feats = train_random_forest(train_norm, test_norm, sensors)
    rf_metrics = evaluate_predictions(subset, "RandomForest", true_rul, rf_pred)

    lstm_pred, lstm_net = train_lstm(train_norm, test_norm, sensors, epochs=epochs)
    lstm_metrics = evaluate_predictions(subset, "LSTM", true_rul, lstm_pred)

    results = [rf_metrics, lstm_metrics]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(RESULTS_DIR / f"results_{subset}.csv", index=False)

    save_subset_plots(subset, true_rul, {"RandomForest": rf_pred, "LSTM": lstm_pred}, rf_model, rf_feats)

    metadata = {
        "subset": subset,
        "sensors": sensors,
        "n_regimes": n_regimes,
        "window_size": WINDOW,
        "rul_cap": RUL_CAP,
        "epochs": epochs,
        "metrics": {
            "RandomForest": rf_metrics,
            "LSTM": lstm_metrics,
        },
    }
    save_artifacts(ARTIFACTS_DIR / subset, lstm_net.cpu(), normalizer, metadata)
    print(f"  Saved artifacts to {ARTIFACTS_DIR / subset}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RF + PyTorch LSTM RUL models on C-MAPSS.")
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["FD001", "FD002", "FD003", "FD004"],
        choices=["FD001", "FD002", "FD003", "FD004"],
    )
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    all_results: List[Dict] = []
    for subset in args.subsets:
        all_results.extend(run_subset(subset, epochs=args.epochs))

    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv(RESULTS_DIR / "all_subsets_summary.csv", index=False)
    save_summary_plot(summary_df)
    print("\n=== Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
