"""AI anomaly detection: IsolationForest, LocalOutlierFactor, and PyTorch Autoencoder."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

from src.common.config import ValidationConfig
from src.common.schemas import AnomalyModelSummary


def _build_torch_autoencoder(input_dim: int, hidden_dim: int):
    import torch
    import torch.nn as nn

    class TabularAutoencoder(nn.Module):
        """Symmetric MLP Autoencoder for tabular anomaly detection via reconstruction error."""

        def __init__(self, in_dim: int, h_dim: int = 8):
            super().__init__()
            bottleneck = max(2, min(h_dim, max(2, in_dim // 2)))
            mid = max(bottleneck + 1, (in_dim + bottleneck) // 2)
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, mid),
                nn.ReLU(),
                nn.Linear(mid, bottleneck),
                nn.ReLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(bottleneck, mid),
                nn.ReLU(),
                nn.Linear(mid, in_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoder(self.encoder(x))

    return torch, nn, TabularAutoencoder(input_dim, hidden_dim)


class AutoencoderAnomalyDetector:
    """Wrapper around PyTorch TabularAutoencoder (with sklearn MLP fallback on DLL limits)."""

    def __init__(self, hidden_dim: int = 8, epochs: int = 30, threshold_quantile: float = 0.95, random_state: int = 42):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.threshold_quantile = threshold_quantile
        self.random_state = random_state
        self.model: Any = None
        self._torch: Any = None
        self._backend: str = "torch"
        self.threshold_: float = 0.0

    def fit(self, X: np.ndarray) -> "AutoencoderAnomalyDetector":
        n_features = X.shape[1]
        try:
            torch, nn, net = _build_torch_autoencoder(n_features, self.hidden_dim)
            torch.manual_seed(self.random_state)
            self._torch = torch
            self._backend = "torch"
            self.model = net
            optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-2)
            criterion = nn.MSELoss()

            tensor_x = torch.tensor(X, dtype=torch.float32)
            self.model.train()
            for _ in range(self.epochs):
                optimizer.zero_grad()
                recon = self.model(tensor_x)
                loss = criterion(recon, tensor_x)
                loss.backward()
                optimizer.step()
        except (ImportError, OSError):
            bottleneck = max(2, min(self.hidden_dim, max(2, n_features // 2)))
            mid = max(bottleneck + 1, (n_features + bottleneck) // 2)
            self._backend = "sklearn_mlp"
            self.model = MLPRegressor(
                hidden_layer_sizes=(mid, bottleneck, mid),
                activation="relu",
                max_iter=max(100, self.epochs * 5),
                random_state=self.random_state,
            )
            self.model.fit(X, X)

        scores = self.decision_scores(X)
        self.threshold_ = float(np.quantile(scores, self.threshold_quantile))
        return self

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None, "Autoencoder must be fit before scoring."
        if self._backend == "sklearn_mlp":
            recon = self.model.predict(X)
            return np.mean((recon - X) ** 2, axis=1)

        torch = self._torch
        self.model.eval()
        with torch.no_grad():
            tensor_x = torch.tensor(X, dtype=torch.float32)
            recon = self.model(tensor_x)
            mse = ((recon - tensor_x) ** 2).mean(dim=1).numpy()
        return mse

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_scores(X)
        return (scores > self.threshold_).astype(int)


def prepare_anomaly_feature_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Build scaled numeric feature matrix for anomaly detection models."""
    num_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[c].dtype)
    ]
    # Also include frequency-encoded low-cardinality categoricals so categorical anomalies surface
    cat_cols = [
        c
        for c in df.select_dtypes(include=["object", "category", "string"]).columns
        if 1 < df[c].dropna().nunique() <= 20
        and not any(tok in str(c).lower() for tok in ["id", "name", "email", "phone", "date", "postcode"])
    ]

    parts: List[pd.DataFrame] = []
    if num_cols:
        num_df = df[num_cols].copy()
        for c in num_cols:
            med = num_df[c].median()
            num_df[c] = num_df[c].fillna(0.0 if pd.isna(med) else med)
        parts.append(num_df)

    if cat_cols:
        cat_enc = pd.DataFrame(index=df.index)
        for c in cat_cols:
            filled = df[c].fillna("MISSING").astype(str)
            freqs = filled.value_counts(normalize=True)
            cat_enc[f"{c}_freq"] = filled.map(freqs).astype(float)
        parts.append(cat_enc)

    if not parts:
        return np.empty((len(df), 0)), []

    combined = pd.concat(parts, axis=1)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(combined.to_numpy(dtype=float))
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    return X_scaled, list(combined.columns)


def run_anomaly_detection(
    df: pd.DataFrame,
    cfg: ValidationConfig,
    random_state: int = 42,
) -> Tuple[List[AnomalyModelSummary], List[int], Dict[str, Any]]:
    """Run IsolationForest, LOF, and PyTorch Autoencoder; return summaries, consensus indices, and raw scores."""
    X, feature_names = prepare_anomaly_feature_matrix(df)
    n_rows = len(df)
    if n_rows < 10 or X.shape[1] == 0:
        return [], [], {"feature_names": feature_names, "scores": {}, "X": X}

    contamination = min(max(cfg.anomaly_contamination, 0.01), 0.49)

    # 1. Isolation Forest
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    iso_pred = (iso.fit_predict(X) == -1).astype(int)
    iso_scores = -iso.score_samples(X)  # higher = more anomalous

    # 2. Local Outlier Factor
    n_neighbors = max(2, min(cfg.lof_neighbors, n_rows - 1))
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    lof_pred = (lof.fit_predict(X) == -1).astype(int)
    lof_scores = -lof.negative_outlier_factor_  # higher = more anomalous

    # 3. PyTorch Autoencoder
    ae = AutoencoderAnomalyDetector(
        hidden_dim=cfg.autoencoder_hidden_dim,
        epochs=cfg.autoencoder_epochs,
        threshold_quantile=1.0 - contamination,
        random_state=random_state,
    )
    ae.fit(X)
    ae_scores = ae.decision_scores(X)
    ae_pred = (ae_scores > ae.threshold_).astype(int)

    summaries = []
    for model_name, preds, scores, thresh in [
        ("IsolationForest", iso_pred, iso_scores, None),
        ("LocalOutlierFactor", lof_pred, lof_scores, None),
        ("PyTorchAutoencoder", ae_pred, ae_scores, round(ae.threshold_, 6)),
    ]:
        flagged_idx = df.index[preds == 1].tolist()
        # Sort top anomalies by score descending
        ranked_idx = [
            int(df.index[i])
            for i in np.argsort(-scores)
            if preds[i] == 1
        ][:15]
        summaries.append(
            AnomalyModelSummary(
                model_name=model_name,
                flagged_count=len(flagged_idx),
                flagged_pct=round((len(flagged_idx) / n_rows) * 100.0, 3),
                threshold=thresh,
                top_anomaly_indices=ranked_idx,
            )
        )

    vote_counts = iso_pred + lof_pred + ae_pred
    consensus_indices = [int(df.index[i]) for i in range(n_rows) if vote_counts[i] >= 2]

    raw_artifacts = {
        "feature_names": feature_names,
        "X": X,
        "scores": {
            "IsolationForest": iso_scores,
            "LocalOutlierFactor": lof_scores,
            "PyTorchAutoencoder": ae_scores,
        },
        "preds": {
            "IsolationForest": iso_pred,
            "LocalOutlierFactor": lof_pred,
            "PyTorchAutoencoder": ae_pred,
        },
    }
    return summaries, consensus_indices, raw_artifacts
