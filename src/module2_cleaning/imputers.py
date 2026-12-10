"""ML and statistical imputation strategies: Statistical, KNN, Regression, Iterative (MICE)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, Ridge

from src.common.config import CleaningConfig


class BaseNumericImputer:
    name: str = "base"

    def fit_transform(self, df_num: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


class StatisticalImputer(BaseNumericImputer):
    """Median imputation for numeric columns."""

    name = "statistical"

    def fit_transform(self, df_num: pd.DataFrame) -> pd.DataFrame:
        if df_num.empty:
            return df_num
        imputer = SimpleImputer(strategy="median")
        arr = imputer.fit_transform(df_num)
        return pd.DataFrame(arr, columns=df_num.columns, index=df_num.index)


class KNNMLImputer(BaseNumericImputer):
    """K-Nearest Neighbors ML imputer for numeric features."""

    name = "knn"

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors

    def fit_transform(self, df_num: pd.DataFrame) -> pd.DataFrame:
        if df_num.empty:
            return df_num
        k = max(1, min(self.n_neighbors, len(df_num) - 1))
        imputer = KNNImputer(n_neighbors=k, weights="distance")
        arr = imputer.fit_transform(df_num)
        return pd.DataFrame(arr, columns=df_num.columns, index=df_num.index)


class RegressionImputer(BaseNumericImputer):
    """Per-column Ridge regression imputer trained on observed numeric features."""

    name = "regression"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit_transform(self, df_num: pd.DataFrame) -> pd.DataFrame:
        if df_num.empty:
            return df_num
        if df_num.shape[1] == 1:
            return StatisticalImputer().fit_transform(df_num)

        result = df_num.copy()
        baseline = StatisticalImputer().fit_transform(df_num)

        for col in df_num.columns:
            missing_mask = df_num[col].isna()
            if not missing_mask.any():
                continue
            obs_mask = ~missing_mask
            if obs_mask.sum() < 5:
                result.loc[missing_mask, col] = baseline.loc[missing_mask, col]
                continue

            other_cols = [c for c in df_num.columns if c != col]
            X_train = baseline.loc[obs_mask, other_cols].to_numpy()
            y_train = df_num.loc[obs_mask, col].to_numpy()
            X_pred = baseline.loc[missing_mask, other_cols].to_numpy()

            model = Ridge(alpha=self.alpha)
            model.fit(X_train, y_train)
            result.loc[missing_mask, col] = model.predict(X_pred)

        return result


class IterativeMLImputer(BaseNumericImputer):
    """Multivariate Iterative Imputer (MICE) using BayesianRidge."""

    name = "iterative"

    def __init__(self, max_iter: int = 10, random_state: int = 42):
        self.max_iter = max_iter
        self.random_state = random_state

    def fit_transform(self, df_num: pd.DataFrame) -> pd.DataFrame:
        if df_num.empty:
            return df_num
        imputer = IterativeImputer(
            estimator=BayesianRidge(),
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        arr = imputer.fit_transform(df_num)
        return pd.DataFrame(arr, columns=df_num.columns, index=df_num.index)


def _get_imputer(strategy: str, cfg: CleaningConfig, random_state: int) -> BaseNumericImputer:
    mapping = {
        "statistical": StatisticalImputer(),
        "knn": KNNMLImputer(n_neighbors=cfg.knn_neighbors),
        "regression": RegressionImputer(),
        "iterative": IterativeMLImputer(max_iter=cfg.iterative_max_iter, random_state=random_state),
    }
    if strategy not in mapping:
        raise ValueError(f"Unknown imputation strategy: {strategy}. Choose from {list(mapping.keys())} or 'auto'.")
    return mapping[strategy]


def benchmark_imputers(
    df_num: pd.DataFrame,
    cfg: CleaningConfig,
    random_state: int = 42,
) -> Tuple[str, Dict[str, Any]]:
    """Mask 10% of known values in numeric columns and benchmark RMSE across imputers."""
    if df_num.empty or df_num.shape[1] == 0:
        return "statistical", {"note": "no numeric columns to benchmark"}

    valid_cols = [c for c in df_num.columns if df_num[c].notna().sum() >= 20]
    if not valid_cols:
        return "statistical", {"note": "insufficient non-null rows for benchmark"}

    rng = np.random.default_rng(random_state)
    work = df_num[valid_cols].copy()
    masked_positions: List[Tuple[int, str, float]] = []

    for col in valid_cols:
        non_null_idx = work.index[work[col].notna()].to_numpy()
        n_mask = max(1, int(len(non_null_idx) * 0.10))
        chosen = rng.choice(non_null_idx, size=min(n_mask, len(non_null_idx)), replace=False)
        for idx in chosen:
            masked_positions.append((idx, col, float(work.loc[idx, col])))
            work.loc[idx, col] = np.nan

    if not masked_positions:
        return "statistical", {"note": "no positions masked"}

    # Scale RMSE per column by std to make multi-scale numeric columns comparable
    col_stds = {c: max(float(df_num[c].std()), 1e-6) for c in valid_cols}
    scores: Dict[str, float] = {}
    for strategy in ["statistical", "knn", "regression", "iterative"]:
        imp = _get_imputer(strategy, cfg, random_state)
        imputed = imp.fit_transform(work)
        sq_errs = []
        for idx, col, true_val in masked_positions:
            pred_val = float(imputed.loc[idx, col])
            norm_err = (pred_val - true_val) / col_stds[col]
            sq_errs.append(norm_err ** 2)
        scores[strategy] = round(float(np.sqrt(np.mean(sq_errs))), 6)

    best_strategy = min(scores, key=scores.get)  # type: ignore[arg-type]
    return best_strategy, {"normalized_rmse_by_strategy": scores, "selected": best_strategy}


def impute_dataframe(
    df: pd.DataFrame,
    cfg: CleaningConfig,
    exclude_numeric_cols: Optional[List[str]] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, str, Dict[str, Any], Dict[str, int]]:
    """Impute missing values across numeric (ML/stat) and categorical/text columns."""
    out = df.copy()
    excluded = set(exclude_numeric_cols or [])
    num_cols = [
        c
        for c in out.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(out[c].dtype) and c not in excluded
    ]
    # Keep only numeric columns that actually have some non-null data
    active_num_cols = [c for c in num_cols if out[c].notna().any()]

    benchmark_info: Dict[str, Any] = {}
    imputed_counts: Dict[str, int] = {}

    strategy = cfg.imputation_strategy.lower()
    if strategy == "auto":
        strategy, benchmark_info = benchmark_imputers(out[active_num_cols], cfg, random_state=random_state)
    else:
        benchmark_info = {"selected": strategy, "mode": "explicit"}

    if active_num_cols and out[active_num_cols].isna().any().any():
        before_nulls = {c: int(out[c].isna().sum()) for c in active_num_cols}
        # Preserve integer-like rounding metadata
        int_like_cols = [c for c in active_num_cols if pd.api.types.is_integer_dtype(df[c].dtype)]
        imp = _get_imputer(strategy, cfg, random_state)
        imputed_num = imp.fit_transform(out[active_num_cols].astype(float))
        for c in active_num_cols:
            if before_nulls[c] > 0:
                vals = imputed_num[c]
                if c in int_like_cols:
                    vals = vals.round()
                else:
                    vals = vals.round(2)
                out[c] = vals
                imputed_counts[c] = before_nulls[c]

    # Categorical / non-numeric imputation (mode for low-cardinality categoricals; leave optional IDs/emails/dates explicit)
    for col in out.columns:
        if col in active_num_cols or col in excluded:
            continue
        null_cnt = int(out[col].isna().sum())
        if null_cnt == 0:
            continue
        col_lower = str(col).lower()
        # Do not fabricate PII / optional termination dates
        if any(tok in col_lower for tok in ["email", "phone", "mobile", "postcode", "zip", "termination", "id"]):
            continue
        non_null = out[col].dropna()
        if non_null.empty:
            continue
        if non_null.nunique() <= max(30, int(0.15 * len(out))):
            mode_val = non_null.mode().iloc[0]
            out[col] = out[col].fillna(mode_val)
            imputed_counts[col] = null_cnt

    return out, strategy, benchmark_info, imputed_counts
