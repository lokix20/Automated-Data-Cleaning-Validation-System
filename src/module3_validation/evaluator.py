"""Model evaluation: precision, recall, F1, confusion matrix, ROC-AUC, and ROC curve plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import LocalOutlierFactor

from src.common.config import ValidationConfig
from src.common.schemas import ModelEvaluationMetrics
from src.module3_validation.anomaly_detector import AutoencoderAnomalyDetector


def evaluate_anomaly_models(
    X: np.ndarray,
    cfg: ValidationConfig,
    output_dir: Optional[Path] = None,
    generate_plots: bool = True,
    random_state: int = 42,
) -> Tuple[List[ModelEvaluationMetrics], Dict[str, str]]:
    """Evaluate IsolationForest, LOF, Autoencoder, and Ensemble on controlled anomaly injection."""
    if X.shape[0] < 30 or X.shape[1] == 0:
        return [], {}

    rng = np.random.default_rng(random_state)
    n_clean = min(len(X), cfg.evaluation_sample_size)
    idx = rng.choice(len(X), size=n_clean, replace=False)
    X_clean = X[idx]

    # Inject synthetic multivariate & point anomalies (~10% of sample)
    n_anom = max(10, int(0.10 * n_clean))
    base_anom = X_clean[rng.choice(len(X_clean), size=n_anom, replace=True)].copy()
    col_scales = np.maximum(np.std(X_clean, axis=0), 0.5)
    shifts = rng.choice([-1.0, 1.0], size=base_anom.shape) * rng.uniform(3.5, 6.0, size=base_anom.shape) * col_scales
    X_eval = np.vstack([X_clean, base_anom + shifts])
    y_true = np.concatenate([np.zeros(len(X_clean), dtype=int), np.ones(n_anom, dtype=int)])

    contamination = float(n_anom / len(X_eval))

    # Fit & score models
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    iso_pred = (iso.fit_predict(X_eval) == -1).astype(int)
    iso_score = -iso.score_samples(X_eval)

    lof = LocalOutlierFactor(n_neighbors=min(cfg.lof_neighbors, len(X_eval) - 1), contamination=contamination)
    lof_pred = (lof.fit_predict(X_eval) == -1).astype(int)
    lof_score = -lof.negative_outlier_factor_

    ae = AutoencoderAnomalyDetector(
        hidden_dim=cfg.autoencoder_hidden_dim,
        epochs=cfg.autoencoder_epochs,
        threshold_quantile=1.0 - contamination,
        random_state=random_state,
    )
    ae.fit(X_clean)
    ae_score = ae.decision_scores(X_eval)
    ae_pred = (ae_score > ae.threshold_).astype(int)

    # Normalized ensemble score
    def _minmax(arr: np.ndarray) -> np.ndarray:
        span = arr.max() - arr.min()
        return (arr - arr.min()) / span if span > 1e-9 else np.zeros_like(arr)

    ens_score = (_minmax(iso_score) + _minmax(lof_score) + _minmax(ae_score)) / 3.0
    ens_pred = ((iso_pred + lof_pred + ae_pred) >= 2).astype(int)

    model_outputs = [
        ("IsolationForest", iso_pred, iso_score),
        ("LocalOutlierFactor", lof_pred, lof_score),
        ("PyTorchAutoencoder", ae_pred, ae_score),
        ("ConsensusEnsemble", ens_pred, ens_score),
    ]

    metrics_list: List[ModelEvaluationMetrics] = []
    roc_data: List[Tuple[str, np.ndarray, np.ndarray, float]] = []

    for name, y_pred, scores in model_outputs:
        prec = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
        rec = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
        f1 = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
        auc = round(float(roc_auc_score(y_true, scores)), 4)
        cm = confusion_matrix(y_true, y_pred).tolist()
        metrics_list.append(
            ModelEvaluationMetrics(
                model_name=name,
                precision=prec,
                recall=rec,
                f1_score=f1,
                roc_auc=auc,
                confusion_matrix=cm,
            )
        )
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_data.append((name, fpr, tpr, auc))

    viz: Dict[str, str] = {}
    if generate_plots and output_dir is not None:
        plots_dir = Path(output_dir) / "plots" / "validation"
        plots_dir.mkdir(parents=True, exist_ok=True)

        # ROC Curves
        roc_path = plots_dir / "roc_curves.png"
        fig, ax = plt.subplots(figsize=(7, 5))
        for name, fpr, tpr, auc in roc_data:
            ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Anomaly Detection ROC Curves")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(roc_path, dpi=150)
        plt.close(fig)
        viz["roc_curves"] = str(roc_path)

        # Confusion Matrices grid
        cm_path = plots_dir / "confusion_matrices.png"
        fig, axes = plt.subplots(2, 2, figsize=(8, 7))
        for ax, m in zip(axes.flat, metrics_list):
            cm_arr = np.array(m.confusion_matrix)
            im = ax.imshow(cm_arr, cmap="Blues")
            ax.set_title(f"{m.model_name}\nF1={m.f1_score:.2f}, AUC={m.roc_auc:.2f}")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Normal", "Pred Anomaly"], fontsize=8)
            ax.set_yticklabels(["True Normal", "True Anomaly"], fontsize=8)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="black", fontsize=10)
        plt.tight_layout()
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        viz["confusion_matrices"] = str(cm_path)

    return metrics_list, viz
