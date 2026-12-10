"""Backend visualization generator for Module 1 profiling charts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_profiling_visualizations(df: pd.DataFrame, output_dir: str | Path) -> Dict[str, str]:
    """Generate missing heatmap, outlier distribution, and correlation heatmap PNGs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, str] = {}

    if df.empty:
        return generated

    # 1. Missing Value Heatmap
    missing_path = out / "missing_heatmap.png"
    sample_df = df.iloc[: min(len(df), 250)]
    null_matrix = sample_df.isna().astype(int).to_numpy()
    fig, ax = plt.subplots(figsize=(max(8, len(df.columns) * 0.7), 5))
    im = ax.imshow(null_matrix.T, aspect="auto", cmap="YlOrRd", interpolation="nearest", vmin=0, vmax=1)
    ax.set_yticks(range(len(df.columns)))
    ax.set_yticklabels(df.columns, fontsize=8)
    ax.set_xlabel("Sampled Row Index")
    ax.set_title("Missing Value Heatmap (1 = Missing, 0 = Present)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    plt.tight_layout()
    fig.savefig(missing_path, dpi=150)
    plt.close(fig)
    generated["missing_heatmap"] = str(missing_path)

    # 2. Outlier Distribution (standardized boxplots of numeric columns)
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] > 0:
        outlier_path = out / "outlier_distribution.png"
        valid_cols = [c for c in numeric_df.columns if numeric_df[c].dropna().shape[0] > 0]
        if valid_cols:
            fig, ax = plt.subplots(figsize=(max(7, len(valid_cols) * 1.4), 5))
            standardized = []
            labels = []
            for c in valid_cols:
                vals = numeric_df[c].dropna().astype(float)
                std = vals.std()
                z_vals = (vals - vals.mean()) / std if std and std > 0 else vals - vals.mean()
                standardized.append(z_vals.to_numpy())
                labels.append(str(c))
            ax.boxplot(standardized, tick_labels=labels, orientation="vertical", patch_artist=True)
            ax.axhline(3.0, color="red", linestyle="--", linewidth=0.9, label="z = +3")
            ax.axhline(-3.0, color="red", linestyle="--", linewidth=0.9, label="z = -3")
            ax.set_ylabel("Standardized Z-Score")
            ax.set_title("Numeric Feature Outlier Distribution (Z-Score)")
            ax.tick_params(axis="x", rotation=25)
            ax.legend(loc="upper right")
            plt.tight_layout()
            fig.savefig(outlier_path, dpi=150)
            plt.close(fig)
            generated["outlier_distribution"] = str(outlier_path)

    # 3. Correlation Heatmap
    if numeric_df.shape[1] >= 2:
        corr_path = out / "correlation_heatmap.png"
        corr = numeric_df.corr().fillna(0.0)
        fig, ax = plt.subplots(figsize=(max(6, corr.shape[1] * 1.1), max(5, corr.shape[0] * 0.9)))
        im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(corr.columns, fontsize=8)
        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)
        ax.set_title("Numeric Feature Correlation Heatmap")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
        plt.tight_layout()
        fig.savefig(corr_path, dpi=150)
        plt.close(fig)
        generated["correlation_heatmap"] = str(corr_path)

    return generated
